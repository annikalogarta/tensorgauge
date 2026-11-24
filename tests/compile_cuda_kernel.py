"""Compile the standalone FDA device kernel to PTX without loading a device."""

import argparse
from contextlib import nullcontext
import ctypes
import os
from pathlib import Path


def compile_kernel(library: Path, arch: str) -> bytes:
    dll_search = os.add_dll_directory(str(library.parent)) if os.name == "nt" else nullcontext()
    with dll_search:
        nvrtc = ctypes.CDLL(str(library))
        directory = Path(__file__).resolve().parents[1] / "tensorgauge" / "csrc"
        names = (b"fda_bits.h", b"stdint.h")
        # NVRTC works without a host C++ standard library. Supply the four fixed-width aliases.
        integer_types = (b"using uint8_t = unsigned char; using uint32_t = unsigned int;"
                         b"using uint64_t = unsigned long long; using int64_t = long long;")
        headers = ((directory / "fda_bits.h").read_bytes(), integer_types)
        program = ctypes.c_void_p()
        text = (directory / "fda_kernel.cuh").read_bytes()
        status = nvrtc.nvrtcCreateProgram(
            ctypes.byref(program), text, b"fda_kernel.cu", len(names),
            (ctypes.c_char_p * len(headers))(*headers), (ctypes.c_char_p * len(names))(*names),
        )
        if status:
            raise RuntimeError(f"nvrtcCreateProgram returned {status}")

        try:
            options = (b"--std=c++17", f"--gpu-architecture={arch}".encode("ascii"))
            status = nvrtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
            if status:
                size = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
                log = ctypes.create_string_buffer(size.value)
                nvrtc.nvrtcGetProgramLog(program, log)
                raise RuntimeError(f"nvrtcCompileProgram returned {status}\n{log.value.decode()}")
            size = ctypes.c_size_t()
            status = nvrtc.nvrtcGetPTXSize(program, ctypes.byref(size))
            if status:
                raise RuntimeError(f"nvrtcGetPTXSize returned {status}")
            ptx = ctypes.create_string_buffer(size.value)
            status = nvrtc.nvrtcGetPTX(program, ptx)
            if status:
                raise RuntimeError(f"nvrtcGetPTX returned {status}")
            return ptx.value
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvrtc", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arch", default="compute_75")
    args = parser.parse_args()
    ptx = compile_kernel(args.nvrtc.resolve(), args.arch)
    if b".entry" not in ptx or b"fda_gemm_kernel" not in ptx:
        raise RuntimeError("PTX has no FDA GEMM entry")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(ptx)
    print(f"Compiled FDA kernel for {args.arch} to {args.output} ({len(ptx)} bytes)")


if __name__ == "__main__":
    main()
