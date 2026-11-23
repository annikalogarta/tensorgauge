"""Run a fixed-input CPU precision sweep and export the numerical results."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .fp4 import decode_e2m1, quantize_e2m1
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
def sweep() -> list[dict[str, int | float]]:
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

    rows = []
    for frac_bits in PRECISIONS:
        fp4_linear.frac_bits = frac_bits
        hidden = fp4_linear(x)
        logits = tail(hidden)
        accum_mse, accum_max = _metrics(hidden, ideal_fp4_hidden)
        total_mse, total_max = _metrics(logits, original_logits)
        logits_accum_mse, logits_accum_max = _metrics(logits, ideal_fp4_logits)
        rows.append({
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
        })
    return rows


def _plot(rows: list[dict[str, int | float]], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    positions = list(range(len(rows)))
    widths = [str(row["frac_bits"]) for row in rows]
    operator_series = (
        ("input_quantization", "Input quantization", "#555555", "--"),
        ("grouped_accumulation", "Grouped accumulation", "#126090", "-"),
    )
    logits_series = (
        ("logits_vs_fp32", "vs. original FP32 model", "#a23d13", "--"),
        ("logits_vs_ideal_fp4", "vs. ideal E2M1 first layer", "#126090", "-"),
    )

    for row_index, series in enumerate((operator_series, logits_series)):
        for col_index, (metric, scale) in enumerate((("mse", 1e-15), ("max_abs", 1e-7))):
            axis = axes[row_index, col_index]
            for prefix, label, color, line_style in series:
                values = [row[f"{prefix}_{metric}"] for row in rows]
                axis.plot(positions, values, color=color, label=label, linestyle=line_style,
                          marker="o", markersize=3)
            axis.set_yscale("symlog", linthresh=scale)
            axis.grid(True, axis="y", alpha=0.25)
            if col_index == 0:
                axis.legend(loc="upper right")
            if row_index == 1:
                axis.set_xticks(positions, widths)
                axis.set_xlabel("FracBits (tested settings)")

    axes[0, 0].set_title("First-layer MSE")
    axes[0, 1].set_title("First-layer maximum absolute error")
    axes[1, 0].set_title("Logit MSE")
    axes[1, 1].set_title("Logit maximum absolute error")
    figure.suptitle(f"FP4 inference precision sweep | group K = {GROUP_SIZE}, reduction k = {INPUT_FEATURES}")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/vertical-slice"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    rows = sweep()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "precision-sweep.csv"
    plot_path = args.output_dir / "precision-sweep.png"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _plot(rows, plot_path)
    print(f"Seed {SEED} | CPU | {BATCH_SIZE} examples | group K={GROUP_SIZE}, reduction k={INPUT_FEATURES}")
    print("FracBits   Grouped-accumulation MSE   Logit MSE vs FP32   Logit MSE vs ideal E2M1")
    for row in rows:
        print(f'{row["frac_bits"]:8d}   {row["grouped_accumulation_mse"]:24.8g}   '
              f'{row["logits_vs_fp32_mse"]:17.8g}   {row["logits_vs_ideal_fp4_mse"]:23.8g}')
    print(f"Wrote {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
