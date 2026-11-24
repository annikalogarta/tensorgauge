"""Check CUDA FDA against Python and time small, fixed GEMMs on the same data."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import torch

from . import cuda_fda
from .fp4 import float_to_bits
from .gemm import gemm


SHAPES = ((8, 8, 13), (16, 32, 33), (32, 48, 65))
SEED = 20261130
GROUP_SIZE = 4
FRAC_BITS = 24


@torch.inference_mode()
def benchmark(repeats: int) -> list[dict]:
    # Build outside the measured interval.
    cuda_fda.load_extension()
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    rows = []
    for m, n, reduction in SHAPES:
        a = torch.randint(16, (m, reduction), generator=generator, dtype=torch.uint8)
        b = torch.randint(16, (reduction, n), generator=generator, dtype=torch.uint8)
        c = torch.randn((m, n), generator=generator, dtype=torch.float32)
        a_codes, b_codes = a.tolist(), b.tolist()
        c_bits = [[float_to_bits(value) for value in row] for row in c.tolist()]

        def cpu():
            return gemm(a_codes, b_codes, c_bits, group_size=GROUP_SIZE, frac_bits=FRAC_BITS)

        torch.cuda.synchronize()
        start = perf_counter()
        a_gpu, b_gpu, c_gpu = a.cuda(), b.cuda(), c.cuda()
        torch.cuda.synchronize()
        transfer_ms = (perf_counter() - start) * 1000

        def gpu():
            return cuda_fda._gemm_encoded(
                a_gpu, b_gpu, c_gpu, group_size=GROUP_SIZE, frac_bits=FRAC_BITS,
            )

        expected = torch.tensor(cpu(), dtype=torch.uint32).view(torch.int32)
        observed = gpu().view(torch.int32).cpu()
        mismatches = (observed != expected).sum().item()
        row = {
            "m": m, "n": n, "reduction": reduction, "group_size": GROUP_SIZE,
            "frac_bits": FRAC_BITS, "seed": SEED, "repeats": repeats,
            "bit_matches": m * n - mismatches, "bit_mismatches": mismatches,
            "python_cpu_ms": "", "cuda_resident_ms": "", "host_to_device_ms": transfer_ms,
        }
        if mismatches == 0:
            start = perf_counter()
            for _ in range(repeats):
                cpu()
            row["python_cpu_ms"] = (perf_counter() - start) * 1000 / repeats

            for _ in range(3):
                gpu()
            torch.cuda.synchronize()
            first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            first.record()
            for _ in range(repeats):
                gpu()
            last.record()
            last.synchronize()
            row["cuda_resident_ms"] = first.elapsed_time(last) / repeats
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("reports/sda-cuda/cuda-benchmark.csv"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    rows = benchmark(args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")
    if any(row["bit_mismatches"] for row in rows):
        raise SystemExit("CUDA FDA produced output mismatches")


if __name__ == "__main__":
    main()
