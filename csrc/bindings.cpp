#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "ops.h"

using namespace mini;

namespace {

inline void check_f32_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

inline void check_2d(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.dim() == 2, name, " must be 2D [rows, hidden]");
}

}  // namespace

// ---------------- Fused Add + RMSNorm ----------------
torch::Tensor rmsnorm_naive(torch::Tensor x, torch::Tensor residual,
                            torch::Tensor weight, double eps) {
  check_f32_cuda(x, "x");
  check_f32_cuda(residual, "residual");
  check_f32_cuda(weight, "weight");
  check_2d(x, "x");
  const int rows = (int)x.size(0);
  const int H = (int)x.size(1);
  TORCH_CHECK(weight.numel() == H, "weight.size() must equal hidden size");

  auto y = torch::empty_like(x);
  auto tmp_z = torch::empty_like(x);
  auto tmp_sum = torch::empty({rows}, x.options());
  rmsnorm_naive_launch(x.data_ptr<float>(), residual.data_ptr<float>(),
                       weight.data_ptr<float>(), y.data_ptr<float>(),
                       tmp_z.data_ptr<float>(), tmp_sum.data_ptr<float>(), rows,
                       H, (float)eps, at::cuda::getCurrentCUDAStream());
  return y;
}

torch::Tensor rmsnorm_fused(torch::Tensor x, torch::Tensor residual,
                            torch::Tensor weight, double eps) {
  check_f32_cuda(x, "x");
  check_f32_cuda(residual, "residual");
  check_f32_cuda(weight, "weight");
  check_2d(x, "x");
  const int rows = (int)x.size(0);
  const int H = (int)x.size(1);
  TORCH_CHECK(weight.numel() == H, "weight.size() must equal hidden size");

  auto y = torch::empty_like(x);
  rmsnorm_fused_launch(x.data_ptr<float>(), residual.data_ptr<float>(),
                       weight.data_ptr<float>(), y.data_ptr<float>(),
                       nullptr, rows, H, (float)eps,
                       at::cuda::getCurrentCUDAStream());
  return y;
}

// 真实 LLM 用法：同时输出 y 和更新后的 residual stream
std::tuple<torch::Tensor, torch::Tensor> rmsnorm_fused_residual(
    torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
  check_f32_cuda(x, "x");
  check_f32_cuda(residual, "residual");
  check_f32_cuda(weight, "weight");
  check_2d(x, "x");
  const int rows = (int)x.size(0);
  const int H = (int)x.size(1);
  TORCH_CHECK(weight.numel() == H, "weight.size() must equal hidden size");

  auto y = torch::empty_like(x);
  auto residual_out = torch::empty_like(residual);
  rmsnorm_fused_launch(x.data_ptr<float>(), residual.data_ptr<float>(),
                       weight.data_ptr<float>(), y.data_ptr<float>(),
                       residual_out.data_ptr<float>(), rows, H, (float)eps,
                       at::cuda::getCurrentCUDAStream());
  return {y, residual_out};
}

// ---------------- Softmax ----------------
torch::Tensor softmax_naive(torch::Tensor x) {
  check_f32_cuda(x, "x");
  check_2d(x, "x");
  const int rows = (int)x.size(0);
  const int H = (int)x.size(1);
  auto y = torch::empty_like(x);
  auto tmp_exp = torch::empty_like(x);
  auto tmp_max = torch::empty({rows}, x.options());
  auto tmp_sum = torch::empty({rows}, x.options());
  softmax_naive_launch(x.data_ptr<float>(), tmp_exp.data_ptr<float>(),
                       tmp_max.data_ptr<float>(), tmp_sum.data_ptr<float>(),
                       y.data_ptr<float>(), rows, H,
                       at::cuda::getCurrentCUDAStream());
  return y;
}

torch::Tensor softmax_fused(torch::Tensor x) {
  check_f32_cuda(x, "x");
  check_2d(x, "x");
  const int rows = (int)x.size(0);
  const int H = (int)x.size(1);
  auto y = torch::empty_like(x);
  softmax_fused_launch(x.data_ptr<float>(), y.data_ptr<float>(), rows, H,
                       at::cuda::getCurrentCUDAStream());
  return y;
}

torch::Tensor softmax_online(torch::Tensor x) {
  check_f32_cuda(x, "x");
  check_2d(x, "x");
  const int rows = (int)x.size(0);
  const int H = (int)x.size(1);
  auto y = torch::empty_like(x);
  softmax_online_launch(x.data_ptr<float>(), y.data_ptr<float>(), rows, H,
                        at::cuda::getCurrentCUDAStream());
  return y;
}

// ---------------- SGEMM ----------------
torch::Tensor sgemm_naive(torch::Tensor a, torch::Tensor b) {
  check_f32_cuda(a, "a");
  check_f32_cuda(b, "b");
  check_2d(a, "a");
  check_2d(b, "b");
  const int M = (int)a.size(0), K = (int)a.size(1), N = (int)b.size(1);
  TORCH_CHECK(b.size(0) == K, "b must be [K, N]");
  auto c = torch::empty({M, N}, a.options());
  sgemm_naive_launch(a.data_ptr<float>(), b.data_ptr<float>(),
                     c.data_ptr<float>(), M, N, K,
                     at::cuda::getCurrentCUDAStream());
  return c;
}

torch::Tensor sgemm_tiled(torch::Tensor a, torch::Tensor b) {
  check_f32_cuda(a, "a");
  check_f32_cuda(b, "b");
  check_2d(a, "a");
  check_2d(b, "b");
  const int M = (int)a.size(0), K = (int)a.size(1), N = (int)b.size(1);
  TORCH_CHECK(b.size(0) == K, "b must be [K, N]");
  auto c = torch::empty({M, N}, a.options());
  sgemm_tiled_launch(a.data_ptr<float>(), b.data_ptr<float>(),
                     c.data_ptr<float>(), M, N, K,
                     at::cuda::getCurrentCUDAStream());
  return c;
}

torch::Tensor sgemm_reg(torch::Tensor a, torch::Tensor b) {
  check_f32_cuda(a, "a");
  check_f32_cuda(b, "b");
  check_2d(a, "a");
  check_2d(b, "b");
  const int M = (int)a.size(0), K = (int)a.size(1), N = (int)b.size(1);
  TORCH_CHECK(b.size(0) == K, "b must be [K, N]");
  auto c = torch::empty({M, N}, a.options());
  sgemm_reg_launch(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(),
                   M, N, K, at::cuda::getCurrentCUDAStream());
  return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm_naive", &rmsnorm_naive, "Fused Add+RMSNorm (naive)");
  m.def("rmsnorm_fused", &rmsnorm_fused, "Fused Add+RMSNorm (fused, 12B/elem)");
  m.def("rmsnorm_fused_residual", &rmsnorm_fused_residual,
        "Fused Add+RMSNorm (fused, writes residual back, 16B/elem)");
  m.def("softmax_naive", &softmax_naive, "Softmax (naive)");
  m.def("softmax_fused", &softmax_fused, "Softmax (fused)");
  m.def("softmax_online", &softmax_online, "Softmax (online)");
  m.def("sgemm_naive", &sgemm_naive, "SGEMM (naive)");
  m.def("sgemm_tiled", &sgemm_tiled, "SGEMM (shared tiling)");
  m.def("sgemm_reg", &sgemm_reg, "SGEMM (register tiling)");
}
