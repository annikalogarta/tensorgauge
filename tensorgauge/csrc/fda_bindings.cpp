#include <torch/extension.h>

#include "fda_bits.h"

at::Tensor fda_gemm_cuda(
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& c, int64_t group_size, int64_t frac_bits
);

static at::Tensor fda_gemm(
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& c, int64_t group_size, int64_t frac_bits
) {
    TORCH_CHECK(group_size >= 1 && group_size <= tensorgauge::max_group_size, "group size must be in 1..64");
    TORCH_CHECK(frac_bits >= 0 && frac_bits <= tensorgauge::max_cuda_frac_bits,
                "CUDA frac_bits must be in 0..", tensorgauge::max_cuda_frac_bits);
    TORCH_CHECK(a.is_cuda() && b.device() == a.device() && c.device() == a.device(),
                "A, B and C must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kByte && b.scalar_type() == at::kByte && c.scalar_type() == at::kFloat,
                "CUDA FDA requires uint8 A/B and float32 C");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && c.is_contiguous(),
                "CUDA FDA requires contiguous matrices");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2, "CUDA FDA requires rank-2 matrices");
    TORCH_CHECK(a.size(0) > 0 && a.size(1) > 0 && b.size(1) > 0, "CUDA FDA dimensions must be positive");
    TORCH_CHECK(a.size(1) == b.size(0) && c.size(0) == a.size(0) && c.size(1) == b.size(1),
                "CUDA FDA matrix shapes do not agree");
    return fda_gemm_cuda(a, b, c, group_size, frac_bits);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("gemm", &fda_gemm);
}
