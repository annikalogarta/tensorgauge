"""Run a fixed-input CPU precision sweep and export the numerical results."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import cuda_fda
from .fp4 import decode_e2m1, dot_add, exact_dot_add, quantize_e2m1, separated_dot_add
from .torch_linear import FP4Linear


SEED = 20261129
BATCH_SIZE = 32
INPUT_FEATURES = 13
HIDDEN_FEATURES = 16
OUTPUT_FEATURES = 5
GROUP_SIZE = 4
PRECISIONS = (*range(10), 12, 16, 24, 160)


def _decode_rows(codes: list[list[int]]) -> torch.Tensor:
    decoded = [[decode_e2m1(code) for code in row] for row in codes]
    return torch.tensor(decoded, dtype=torch.float64, device="cpu")


def _metrics(observed: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    error = observed.double() - reference.double()
    return error.square().mean().item(), error.abs().max().item()


@torch.inference_mode()
def sweep(*, compare: bool = False, cuda: bool = False) -> list[dict[str, int | float | str]]:
    if cuda:
        cuda_fda._require_cuda()
        compare = True
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")

    x = normal(BATCH_SIZE, INPUT_FEATURES)
    linear = nn.Linear(INPUT_FEATURES, HIDDEN_FEATURES, dtype=torch.float32, device="cpu")
    head = nn.Linear(HIDDEN_FEATURES, OUTPUT_FEATURES, dtype=torch.float32, device="cpu")
    linear.weight.copy_(0.75 * normal(HIDDEN_FEATURES, INPUT_FEATURES))
    # Quantize the bias to a dyadic grid so FP64 can sum it and the encoded products exactly.
    bias_grid = 2 ** 28
    linear.bias.copy_(torch.round(0.25 * normal(HIDDEN_FEATURES) * bias_grid) / bias_grid)
    head.weight.copy_(0.25 * normal(OUTPUT_FEATURES, HIDDEN_FEATURES))
    head.bias.copy_(0.25 * normal(OUTPUT_FEATURES))
    tail = nn.Sequential(nn.ReLU(), head).eval()

    fp4_linear = FP4Linear(linear, group_size=GROUP_SIZE, frac_bits=PRECISIONS[0]).eval()
    encoded_x = [[quantize_e2m1(value) for value in row] for row in x.tolist()]
    exact_encoded = F.linear(
        _decode_rows(encoded_x), _decode_rows(fp4_linear.encoded_weight.tolist()), linear.bias.double()
    )
    original_high_precision = F.linear(x.double(), linear.weight.double(), linear.bias.double())
    quant_mse, quant_max = _metrics(exact_encoded, original_high_precision)

    ideal_fp4_hidden = exact_encoded.float()
    ideal_fp4_logits = tail(ideal_fp4_hidden)
    original_logits = tail(linear(x))

    variants = {("fda", "cpu"): fp4_linear}
    if compare:
        variants["sda", "cpu"] = FP4Linear(
            linear, group_size=GROUP_SIZE, frac_bits=PRECISIONS[0], architecture="sda"
        ).eval()
    if cuda:
        variants["fda", "cuda"] = FP4Linear(
            linear, group_size=GROUP_SIZE, frac_bits=PRECISIONS[0], backend="cuda"
        ).cuda().eval()
        cuda_x = x.cuda()

    rows = []
    for frac_bits in PRECISIONS:
        for (architecture, backend), layer in variants.items():
            if backend == "cuda" and frac_bits > cuda_fda.MAX_FRAC_BITS:
                continue
            layer.frac_bits = frac_bits
            # Keep the downstream reference operations on the same CPU backend.
            hidden = layer(cuda_x).cpu() if backend == "cuda" else layer(x)
            if (architecture, backend) == ("fda", "cpu"):
                cpu_fda_hidden = hidden
            logits = tail(hidden)
            accum_mse, accum_max = _metrics(hidden, ideal_fp4_hidden)
            total_mse, total_max = _metrics(logits, original_logits)
            logits_accum_mse, logits_accum_max = _metrics(logits, ideal_fp4_logits)
            row = {
                "frac_bits": frac_bits,
                "group_size": GROUP_SIZE,
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "input_features": INPUT_FEATURES,
                "hidden_features": HIDDEN_FEATURES,
                "output_features": OUTPUT_FEATURES,
                "input_quantization_mse": quant_mse,
                "input_quantization_max_abs": quant_max,
                "grouped_accumulation_mse": accum_mse,
                "grouped_accumulation_max_abs": accum_max,
                "logits_vs_fp32_mse": total_mse,
                "logits_vs_fp32_max_abs": total_max,
                "logits_vs_ideal_fp4_mse": logits_accum_mse,
                "logits_vs_ideal_fp4_max_abs": logits_accum_max,
            }
            if compare:
                row["architecture"] = architecture
                row["backend"] = backend
                row["hidden_bit_mismatches_vs_cpu_fda"] = (
                    hidden.view(torch.int32) != cpu_fda_hidden.view(torch.int32)
                ).sum().item()
            rows.append(row)
    return rows


def _plot(rows: list[dict[str, int | float | str]], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    configurations = {}
    for row in rows:
        key = (row.get("architecture", "fda"), row.get("backend", "cpu"))
        configurations.setdefault(key, []).append(row)
    fda_rows = configurations["fda", "cpu"]
    widths = [row["frac_bits"] for row in fda_rows]
    positions = {width: index for index, width in enumerate(widths)}
    colors = {("fda", "cpu"): "#126090", ("sda", "cpu"): "#a23d13", ("fda", "cuda"): "#38743e"}
    operator_series = [(fda_rows, "input_quantization", "Input quantization", "#555555", "--")]
    logits_series = []
    for (architecture, backend), variant_rows in configurations.items():
        color = colors[architecture, backend]
        label = f"{backend.upper()} {architecture.upper()}"
        operator_series.append((variant_rows, "grouped_accumulation", label, color, "-"))
        logits_series.append((variant_rows, "logits_vs_fp32", f"{label} vs FP32", color, "--"))
        logits_series.append((variant_rows, "logits_vs_ideal_fp4", f"{label} vs ideal E2M1", color, "-"))

    for row_index, series in enumerate((operator_series, logits_series)):
        for col_index, (metric, scale) in enumerate((("mse", 1e-15), ("max_abs", 1e-7))):
            axis = axes[row_index, col_index]
            for variant_rows, prefix, label, color, line_style in series:
                x = [positions[row["frac_bits"]] for row in variant_rows]
                y = [row[f"{prefix}_{metric}"] for row in variant_rows]
                axis.plot(x, y, color=color, label=label, linestyle=line_style,
                          marker="o", markersize=3)
            axis.set_yscale("symlog", linthresh=scale)
            axis.grid(True, axis="y", alpha=0.25)
            if col_index == 0:
                axis.legend(loc="lower left", fontsize=8)
            if row_index == 1:
                axis.set_xticks(list(positions.values()), [str(width) for width in widths])
                axis.set_xlabel("FracBits (tested settings)")

    axes[0, 0].set_title("First-layer MSE")
    axes[0, 1].set_title("First-layer maximum absolute error")
    axes[1, 0].set_title("Logit MSE")
    axes[1, 1].set_title("Logit maximum absolute error")
    figure.suptitle(f"FP4 inference precision sweep | group K = {GROUP_SIZE}, reduction k = {INPUT_FEATURES}")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _directed_cases() -> list[dict]:
    cases = (
        ("c_swamps_products", [2, 2], [2, 2], 0x40800000),
        ("c_cancels_product", [3], [2], 0xBFC00000),
        ("products_cancel_with_subnormal_c", [7, 15], [7, 7], 1),
    )
    rows = []
    for name, a, b, c in cases:
        rows.append({
            "case": name, "a_codes": " ".join(map(str, a)), "b_codes": " ".join(map(str, b)),
            "group_size": len(a), "frac_bits": 0, "c_bits": f"0x{c:08x}",
            "fda_bits": f"0x{dot_add(a, b, c, frac_bits=0):08x}",
            "sda_bits": f"0x{separated_dot_add(a, b, c, frac_bits=0):08x}",
            "exact_bits": f"0x{exact_dot_add(a, b, c):08x}",
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="include CPU FDA and SDA")
    parser.add_argument("--cuda", action="store_true", help="also compare the CUDA FDA backend")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    compare = args.compare or args.cuda
    default = "sda-cuda" if args.cuda else ("sda-comparison" if compare else "vertical-slice")
    output_dir = args.output_dir or Path("reports") / default

    torch.set_num_threads(1)
    rows = sweep(compare=compare, cuda=args.cuda)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "precision-sweep.csv"
    plot_path = output_dir / "precision-sweep.png"
    _write_csv(csv_path, rows)
    _plot(rows, plot_path)
    if compare:
        _write_csv(output_dir / "directed-cases.csv", _directed_cases())

    print(f"Seed {SEED} | {BATCH_SIZE} examples | group K={GROUP_SIZE}, reduction k={INPUT_FEATURES}")
    print("Backend/arch   FracBits   Accumulation MSE   Logit MSE vs FP32   Logit MSE vs ideal E2M1")
    for row in rows:
        variant = f'{row.get("backend", "cpu")}/{row.get("architecture", "fda")}'
        print(f'{variant:12s} {row["frac_bits"]:10d}   {row["grouped_accumulation_mse"]:16.8g}   '
              f'{row["logits_vs_fp32_mse"]:17.8g}   {row["logits_vs_ideal_fp4_mse"]:23.8g}')
    print(f"Wrote {csv_path} and {plot_path}")
    if any(row.get("backend") == "cuda" and row["hidden_bit_mismatches_vs_cpu_fda"] for row in rows):
        raise SystemExit("CUDA FDA produced output mismatches")


if __name__ == "__main__":
    main()
