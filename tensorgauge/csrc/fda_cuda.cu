#include <algorithm>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include "fda_kernel.cuh"

at::Tensor fda_gemm_cuda(
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& c, int64_t group_size, int64_t frac_bits
) {
    const c10::cuda::CUDAGuard device_guard(a.device());
    auto output = at::empty({a.size(0), b.size(1)}, c.options());
    constexpr int threads = 128;
    const int blocks = static_cast<int>(std::min<int64_t>((output.numel() - 1) / threads + 1, 4096));
    const auto stream = c10::cuda::getCurrentCUDAStream(a.get_device());
    fda_gemm_kernel<<<blocks, threads, 0, stream.stream()>>>(
        a.const_data_ptr<uint8_t>(), b.const_data_ptr<uint8_t>(), c.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(), output.numel(), b.size(1), a.size(1),
        static_cast<int>(group_size), static_cast<int>(frac_bits));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
