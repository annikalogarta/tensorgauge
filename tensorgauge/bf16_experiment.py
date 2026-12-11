"""Seeded BF16 FDA precision sweep for a CPU PyTorch inference layer."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .bf16 import decode_bf16, quantize_bf16
from .experiment import _metrics, _write_csv
from .fp4 import float_to_bits
from .gemm import bf16_gemm
from .torch_linear import FP4Linear


SEED = 20261215
BATCH_SIZE = 24
REDUCTION = 65
HIDDEN = 12
OUTPUT = 5
GROUP_SIZE = 16
WIDTHS = (0, 1, 3, 7, 10, 12, 15, 16, 20, 24, 28, 32, 160)


def _decode_rows(codes: list[list[int]]) -> torch.Tensor:
    return torch.tensor([[decode_bf16(value) for value in row] for row in codes], dtype=torch.float64)


@torch.inference_mode()
def sweep() -> list[dict[str, int | float]]:
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")

    # Bounded samples on power-of-two grids give an exact binary64 sum for
    # both the original and BF16-quantized operands in this experiment.
    groups = torch.arange(REDUCTION, device="cpu") // GROUP_SIZE
    x_scale = torch.tensor([0.125, 4.0, 1.0, 0.5, 8.0], device="cpu")
    w_scale = torch.tensor([0.5, 0.125, 2.0, 1.0, 0.25], device="cpu")
    x = (normal(BATCH_SIZE, REDUCTION).clamp(-4, 4) * 4096).round() / 4096 * x_scale[groups]
    linear = nn.Linear(REDUCTION, HIDDEN, dtype=torch.float32, device="cpu")
    linear.weight.copy_(
        (normal(HIDDEN, REDUCTION).clamp(-4, 4) * 4096).round() / 4096 * w_scale[groups]
    )
    linear.bias.copy_((normal(HIDDEN) * 64).round() / 256)
    head = nn.Linear(HIDDEN, OUTPUT, dtype=torch.float32, device="cpu")
    head.weight.copy_(normal(OUTPUT, HIDDEN) / 4)
    head.bias.copy_(normal(OUTPUT) / 4)
    tail = nn.Sequential(nn.ReLU(), head).eval()

    layer = FP4Linear(linear, group_size=GROUP_SIZE, frac_bits=WIDTHS[0], operand_format="bf16").eval()
    a = [[quantize_bf16(value) for value in row] for row in x.tolist()]
    weights = layer.encoded_weight.tolist()
    c = [[float_to_bits(value) for value in linear.bias.tolist()]] * BATCH_SIZE
    ideal_bits = bf16_gemm(a, list(zip(*weights)), c, group_size=GROUP_SIZE, frac_bits=None)
    ideal_grouped = torch.tensor(ideal_bits, dtype=torch.uint32, device="cpu").view(torch.float32)
    ideal_logits, original_logits = tail(ideal_grouped), tail(linear(x))

    bias = linear.bias.double()
    source = F.linear(x.double(), linear.weight.double(), bias)
    exact_bf16 = F.linear(_decode_rows(a), _decode_rows(weights), bias)
    quant_mse, quant_max = _metrics(exact_bf16, source)
    group_mse, group_max = _metrics(ideal_grouped, exact_bf16.float())

    rows = []
    for width in WIDTHS:
        layer.frac_bits = width
        hidden = layer(x)
        logits = tail(hidden)
        align_mse, align_max = _metrics(hidden, ideal_grouped)
        logit_align_mse, logit_align_max = _metrics(logits, ideal_logits)
        logit_fp32_mse, logit_fp32_max = _metrics(logits, original_logits)
        rows.append({
            "frac_bits": width, "seed": SEED, "group_size": GROUP_SIZE,
            "group_count": (REDUCTION + GROUP_SIZE - 1) // GROUP_SIZE,
            "batch": BATCH_SIZE, "reduction": REDUCTION, "hidden": HIDDEN, "output": OUTPUT,
            "bf16_quantization_mse": quant_mse, "bf16_quantization_max_abs": quant_max,
            "group_rounding_mse": group_mse, "group_rounding_max_abs": group_max,
            "alignment_mse": align_mse, "alignment_max_abs": align_max,
            "hidden_bit_mismatches": (hidden.view(torch.int32) != ideal_grouped.view(torch.int32)).sum().item(),
            "logits_vs_ideal_bf16_mse": logit_align_mse, "logits_vs_ideal_bf16_max_abs": logit_align_max,
            "logits_vs_fp32_mse": logit_fp32_mse, "logits_vs_fp32_max_abs": logit_fp32_max,
        })
    return rows


def _plot(rows: list[dict[str, int | float]], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    positions = range(len(rows))
    panels = (
        ("First-layer MSE", (
            ("alignment_mse", "FDA alignment", "#146589", "-"),
            ("bf16_quantization_mse", "BF16 input quantization", "#a74615", "--"),
            ("group_rounding_mse", "FP32 group rounding", "#575b61", ":"),
        )),
        ("Logit MSE", (
            ("logits_vs_ideal_bf16_mse", "vs exact grouped BF16", "#146589", "-"),
            ("logits_vs_fp32_mse", "vs original FP32", "#a74615", "--"),
        )),
    )
    for axis, (title, series) in zip(axes, panels):
        for key, label, color, style in series:
            axis.plot(positions, [row[key] for row in rows], style, color=color, marker="o", ms=3, label=label)
        axis.set_title(title)
        axis.set_yscale("symlog", linthresh=1e-15)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="best")
    axes[-1].set_xticks(positions, [str(row["frac_bits"]) for row in rows])
    axes[-1].set_xlabel("FracBits (tested settings)")
    fig.suptitle(f"BF16 FDA | group K = {GROUP_SIZE}, reduction k = {REDUCTION}")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/bf16"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = sweep()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "precision-sweep.csv"
    plot_path = args.output_dir / "precision-sweep.png"
    _write_csv(csv_path, rows)
    _plot(rows, plot_path)
    print("FracBits   Alignment MSE   Max alignment error   Logit MSE vs exact BF16   Hidden mismatches")
    for row in rows:
        print(f'{row["frac_bits"]:8d}   {row["alignment_mse"]:13.6g}   {row["alignment_max_abs"]:19.6g}   '
              f'{row["logits_vs_ideal_bf16_mse"]:23.6g}   {row["hidden_bit_mismatches"]:17d}')
    print(f"Wrote {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
