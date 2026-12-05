"""Seeded MXFP4 FDA GEMM and CPU inference precision study."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import fp4, mxfp4
from .experiment import _metrics, _write_csv
from .gemm import mxfp4_gemm
from .torch_linear import FP4Linear


SEED = 20261215
BATCH_SIZE = 24
REDUCTION = 65
HIDDEN = 12
OUTPUT = 5
WIDTHS = (0, 1, 2, 3, 4, 5, 7, 10, 12, 16, 24, 32, 160)
ACTIVATION_SCALES = (0.125, 4.0, 1.0)
WEIGHT_SCALES = (0.5, 0.125, 2.0)


def _decode_mx(vectors: list[tuple[mxfp4.MXFP4Block, ...]]) -> torch.Tensor:
    rows = [[value for block in vector for value in mxfp4.decode_block(block)][:REDUCTION]
            for vector in vectors]
    return torch.tensor(rows, dtype=torch.float64)


def _decode_e2m1(rows: list[list[float]]) -> torch.Tensor:
    return torch.tensor([[fp4.decode_e2m1(fp4.quantize_e2m1(x)) for x in row] for row in rows],
                        dtype=torch.float64)


@torch.inference_mode()
def sweep() -> list[dict[str, int | float]]:
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")

    indices = torch.arange(REDUCTION) // mxfp4.BLOCK_SIZE
    x = normal(BATCH_SIZE, REDUCTION) * torch.tensor(ACTIVATION_SCALES)[indices]
    linear = nn.Linear(REDUCTION, HIDDEN, dtype=torch.float32, device="cpu")
    linear.weight.copy_(normal(HIDDEN, REDUCTION) * torch.tensor(WEIGHT_SCALES)[indices])
    # This bias grid and the bounded dyadic encoded products make the encoded FP64 sum exact here.
    linear.bias.copy_((normal(HIDDEN) * 64).round() / 256)
    head = nn.Linear(HIDDEN, OUTPUT, dtype=torch.float32, device="cpu")
    head.weight.copy_(normal(OUTPUT, HIDDEN) / 4)
    head.bias.copy_(normal(OUTPUT) / 4)
    tail = nn.Sequential(nn.ReLU(), head).eval()

    x_rows, weight_rows = x.tolist(), linear.weight.tolist()
    a = [mxfp4.quantize_vector(row) for row in x_rows]
    b = [mxfp4.quantize_vector(row) for row in weight_rows]
    c = [[fp4.float_to_bits(value) for value in linear.bias.tolist()]] * BATCH_SIZE
    ideal_bits = mxfp4_gemm(a, b, c, frac_bits=None)
    ideal_grouped = torch.tensor(ideal_bits, dtype=torch.uint32).view(torch.float32)
    ideal_logits = tail(ideal_grouped)
    original_logits = tail(linear(x))

    bias = linear.bias.double()
    source_fp64 = F.linear(x.double(), linear.weight.double(), bias)
    mx_exact = F.linear(_decode_mx(a), _decode_mx(b), bias)
    e2m1_exact = F.linear(_decode_e2m1(x_rows), _decode_e2m1(weight_rows), bias)
    mx_quant_mse, mx_quant_max = _metrics(mx_exact, source_fp64)
    e2m1_quant_mse, _ = _metrics(e2m1_exact, source_fp64)
    group_mse, group_max = _metrics(ideal_grouped, mx_exact.float())

    layer = FP4Linear(linear, group_size=mxfp4.BLOCK_SIZE,
                     frac_bits=WIDTHS[0], operand_format="mxfp4").eval()
    rows = []
    for width in WIDTHS:
        layer.frac_bits = width
        hidden = layer(x)
        logits = tail(hidden)
        accum_mse, accum_max = _metrics(hidden, ideal_grouped)
        logit_accum_mse, logit_accum_max = _metrics(logits, ideal_logits)
        logit_fp32_mse, logit_fp32_max = _metrics(logits, original_logits)
        rows.append({
            "frac_bits": width, "seed": SEED, "group_size": mxfp4.BLOCK_SIZE,
            "batch": BATCH_SIZE, "reduction": REDUCTION, "hidden": HIDDEN, "output": OUTPUT,
            "block_count": len(a[0]),
            "mxfp4_quantization_mse": mx_quant_mse, "mxfp4_quantization_max_abs": mx_quant_max,
            "unscaled_e2m1_quantization_mse": e2m1_quant_mse,
            "group_rounding_mse": group_mse, "group_rounding_max_abs": group_max,
            "alignment_mse": accum_mse, "alignment_max_abs": accum_max,
            "hidden_bit_mismatches": (hidden.view(torch.int32) != ideal_grouped.view(torch.int32)).sum().item(),
            "logits_vs_ideal_mxfp4_mse": logit_accum_mse, "logits_vs_ideal_mxfp4_max_abs": logit_accum_max,
            "logits_vs_fp32_mse": logit_fp32_mse, "logits_vs_fp32_max_abs": logit_fp32_max,
        })
    return rows


def _plot(rows: list[dict[str, int | float]], destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
    positions = range(len(rows))
    panels = (
        (axes[0, 0], "First-layer MSE", 1e-14,
         (("alignment_mse", "FDA alignment"), ("mxfp4_quantization_mse", "MXFP4 quantization"),
          ("unscaled_e2m1_quantization_mse", "Unscaled E2M1 quantization"))),
        (axes[0, 1], "First-layer maximum absolute error", 1e-7,
         (("alignment_max_abs", "FDA alignment"), ("mxfp4_quantization_max_abs", "MXFP4 quantization"))),
        (axes[1, 0], "Logit MSE", 1e-14,
         (("logits_vs_ideal_mxfp4_mse", "vs ideal grouped MXFP4"), ("logits_vs_fp32_mse", "vs FP32"))),
        (axes[1, 1], "Logit maximum absolute error", 1e-7,
         (("logits_vs_ideal_mxfp4_max_abs", "vs ideal grouped MXFP4"), ("logits_vs_fp32_max_abs", "vs FP32"))),
    )
    for axis, title, threshold, series in panels:
        for (key, label), color, style in zip(series, ("#146589", "#a74615", "#575b61"), ("-", "--", ":")):
            axis.plot(positions, [row[key] for row in rows], style, color=color, marker="o", ms=3, label=label)
        axis.set_title(title)
        axis.set_yscale("symlog", linthresh=threshold)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="lower left", fontsize=8)
    for axis in axes[1]:
        axis.set_xticks(positions, [str(row["frac_bits"]) for row in rows])
        axis.set_xlabel("FracBits (tested settings)")
    fig.suptitle(f"MXFP4 FDA | group K = {mxfp4.BLOCK_SIZE}, reduction k = {REDUCTION}")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/mxfp4"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = sweep()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "precision-sweep.csv"
    plot_path = args.output_dir / "precision-sweep.png"
    _write_csv(csv_path, rows)
    _plot(rows, plot_path)
    print("FracBits   Alignment MSE   Max alignment error   Logit MSE vs ideal MXFP4   Hidden mismatches")
    for row in rows:
        print(f'{row["frac_bits"]:8d}   {row["alignment_mse"]:13.6g}   {row["alignment_max_abs"]:19.6g}   '
              f'{row["logits_vs_ideal_mxfp4_mse"]:23.6g}   {row["hidden_bit_mismatches"]:17d}')
    print(f"Wrote {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
