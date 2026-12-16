#include "common.cuh"
#include "ops.h"

namespace mini {
namespace {

constexpr int kBlock =256;
// 并行找出二维矩阵x每一行的最大值，并存进一维数组m里
//为防止exp(x - max) 防止指数爆炸做准备
__global__ void row_max_kernel(const float* __restrict__ x, float* __restrict__ m, int H)
{
  //在片上申请一块32个float的内容，给block_max函数使用(一个块最多32个warp)
  __shared__ float scratch[32];
  // x为矩阵首地址。H为每行的元素个数。
  const float* xr = x + (int64_t)blockIdx.x * H;
  float mx = - INFINITY;
  for (int i = threadIdx.x; i < H; i += kBlock) {
    mx = fmax(mx, xr[i]);
  }
  mx = block_max<kBlock>(mx, scratch);
  if(threadIdx.x == 0) {
    m[blockIdx.x] = mx;                     
  }
}
__global__ void row_exp_sum_kernel(const float* __restrict__ x,
                                   const float* __restrict__ m,
                                   float* __restrict__ e, float* __restrict__ s,
                                   int H)
{
  // x原始输入矩阵 每行最大值数组
  // e 存放每个元素指数e^x-m的临时二维矩阵
  // s 存放每个元素指数e^x-m的临时二维矩阵的行和，用于归一化的分母
  // H每一行的元素个数。即列宽
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  const float* xr = x + (int64_t)row * H;
  float* er = e + (int64_t)row * H;
  const float mx = m[row];
  float acc = 0.0f;
  for (int i = threadIdx.x; i < H; i += kBlock) {
    float v = __expf(xr[i] - mx);
    // 调用 CUDA 硬件快速单精度指数指令 __expf(...) 算出分子 v（比标准 C++ 的 expf 吞吐量高得多）。
    er[i] = v;
    acc += v;
  }
  acc = block_sum<kBlock>(acc, scratch);
  if(threadIdx.x == 0) {
    s[row] = acc;
  }
}

__global__ void row_div_kernel(const float* __restrict__ e, 
  const float* __restrict__ s, float* __restrict__ y, int H){
    const int row = blockIdx.x;
    const float* er = e + (int64_t)row * H;
    float* yr = y + (int64_t)row * H;
    const float inv = 1.f / s[row];
    for (int i = threadIdx.x; i < H; i += kBlock) {
      yr[i] = er[i] * inv;
    }
  }
 // fused 
 template <int BLOCK>
__global__ void softmax_fused_kernel(const float* __restrict__ x, float* __restrict__ y, int H){
  //x只读输入二维矩阵[row, H]
  extern __shared__ float smem[];
  // smem[] 存放每个元素指数e^x-m的临时二维矩阵
  __shared__ float scratch[32];
  // scratch[] 存放每个元素指数e^x-m的临时二维矩阵的行和，用于归一化的分母 
  const int row = blockIdx.x;//一个线程包矩阵的1整行，blockIdx.x
  const float* xr = x + (int64_t)row * H;
  float* yr = y + (int64_t)row * H;

float mx = - INFINITY;
for (int i = threadIdx.x; i < H; i += BLOCK) {
  mx = fmax(mx, xr[i]);
}
mx = block_max<BLOCK>(mx, scratch);
float acc = 0.f;
for (int i = threadIdx.x;i<H;i+=BLOCK){
  float v = __expf(xr[i] - mx);
  smem[i] = v;
  acc += v;
}
const float sum = block_sum<BLOCK>(acc, scratch);
const float inv = 1.f / sum;
for (int i = threadIdx.x;i<H;i+=BLOCK){
  yr[i] = smem[i] * inv;
}
//(threadIdx.x == 0) {
  //em[row] = mx;
}

// fused + 向量化：H 是 4 的倍数时走这里
// 与标量版的唯一区别是访存宽度：读写都用 float4，指令数降到 1/4
template <int BLOCK>
__global__ void softmax_fused_vec4_kernel(const float* __restrict__ x,
                                          float* __restrict__ y, int H) {
  extern __shared__ float4 smem4[];  // H/4 个 float4，字节数与标量版相同
  __shared__ float scratch[32];

  const int row = blockIdx.x;
  const int64_t off = (int64_t)row * H;
  const int H4 = H >> 2;  // 每行有多少个 float4

  const float4* x4 = reinterpret_cast<const float4*>(x + off);
  float4* y4 = reinterpret_cast<float4*>(y + off);

  // 第一遍：读一次全局，求行最大值
  float mx = -INFINITY;
  for (int i = threadIdx.x; i < H4; i += BLOCK) {
    float4 v = __ldg(x4 + i);
    mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
  }
  mx = block_max<BLOCK>(mx, scratch);

  // 第二遍：从寄存器里的 v 直接算 exp，存进 smem 供第三遍复用
  float acc = 0.f;
  for (int i = threadIdx.x; i < H4; i += BLOCK) {
    float4 v = __ldg(x4 + i);
    float4 e;
    e.x = __expf(v.x - mx);
    e.y = __expf(v.y - mx);
    e.z = __expf(v.z - mx);
    e.w = __expf(v.w - mx);
    smem4[i] = e;
    acc += e.x + e.y + e.z + e.w;
  }
  const float sum = block_sum<BLOCK>(acc, scratch);
  const float inv = 1.f / sum;

  // 第三遍：归一化并写回
  for (int i = threadIdx.x; i < H4; i += BLOCK) {
    float4 e = smem4[i];
    float4 o;
    o.x = e.x * inv;
    o.y = e.y * inv;
    o.z = e.z * inv;
    o.w = e.w * inv;
    y4[i] = o;
  }
}

template <int BLOCK>
__global__ void softmax_online_kernel(const float* __restrict__ x, 
                                      float* __restrict__ y, int H){
__shared__ float s_m[32];
__shared__ float s_l[32];
__shared__ float s_final[2];

const int row = blockIdx.x;
const float* xr = x + (int64_t)row * H;
float* yr = y + (int64_t)row * H;
//片上内存仅仅申请了固定大小（66个float，进264字节）
// s_m,s_l 用于存放块内最多32个warp各自局部最大值M和局部修正和L
// s_final 用于存放整行最终唯一的全局最大值M_all和全局指数总和L_all。
// s_final[0] 存放M_all，s_final[1] 存放L_all。去掉了extern __shared__ float smem[];
//f
float m = -INFINITY;
float l = 0.f;
for(int i = threadIdx.x; i < H; i += BLOCK) {
  const float v = xr[i];//从全局显存读入当前元素值v到寄存器
  const float m_new = fmax(m, v);
  l = l * __expf(m - m_new) + __expf(v - m_new);
  m = m_new;
}
// 合并所有warp的局部最大值M和局部修正和L
const int lane = threadIdx.x & (kWarpSize - 1);//lane 是线程在Warp内编号0~31；
const int wid = threadIdx.x >> 5;//wid 是Warp编号 0~7，当BLOCK =256时，每个warp有32个线程，共8个warp。
float M = m;
//先求Warp共同最大值M，再通过5轮蝶形洗牌指令__shfl_xor_sync,Warp内32线程的M全部对其到当前Warp的最大值
#pragma unroll
  for (int o = kWarpSize / 2; o > 0; o >>= 1)
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  //同一 Warp 内所有 32 个线程的 M 都变成了本 Warp 的最大值
  // 空 warp（整段线程没有参与扫描）的 m 是 -INFINITY，此时 l 必为 0。
  // 若直接算 l*exp(m-M)，M 也是 -INFINITY 时会产生 -inf - -inf = nan，必须短路。
  float L = (m == -INFINITY) ? 0.f : l * __expf(m - M);
#pragma unroll
  for (int o = kWarpSize / 2; o > 0; o >>= 1)
    L += __shfl_xor_sync(0xffffffffu, L, o);
  //32 个线程再次通过 5 轮蝶形洗牌直接做纯加法，算出本 Warp 32 个人的指数总和 L。
  if (lane == 0) {
    s_m[wid] = M;
    s_l[wid] = L;
  }
  __syncthreads();

  if (wid == 0){
    const float mw = (lane < BLOCK /kWarpSize) ? s_m[lane] : -INFINITY;
    const float lw = (lane < BLOCK /kWarpSize) ? s_l[lane] : 0.f;
    float Mw = mw;
  #pragma unroll
    for (int o = kWarpSize / 2; o > 0; o >>= 1)
      Mw = fmaxf(Mw, __shfl_xor_sync(0xffffffffu, Mw, o));
    float Lw = (mw == -INFINITY) ? 0.f : lw * __expf(mw - Mw);
    #pragma unroll
    for (int o = kWarpSize / 2; o > 0; o >>= 1)
      Lw += __shfl_xor_sync(0xffffffffu, Lw, o);
    if (lane == 0) {
      s_final[0] = Mw;
      s_final[1] = Lw;
    }
  }
  __syncthreads();
  const float M_all = s_final[0];
  const float inv = 1.f / s_final[1];
  for (int i = threadIdx.x; i < H; i += BLOCK){
    yr[i] = __expf(xr[i] - M_all) * inv;
  }
}

                                      }// namespace

void softmax_naive_launch(const float* x, float* tmp_exp, float* tmp_max,
                          float* tmp_sum, float* y, int rows, int H,
                          cudaStream_t stream) {
  row_max_kernel<<<rows, kBlock, 0, stream>>>(x, tmp_max, H);
  row_exp_sum_kernel<<<rows, kBlock, 0, stream>>>(x, tmp_max, tmp_exp, tmp_sum,
                                                  H);
  row_div_kernel<<<rows, kBlock, 0, stream>>>(tmp_exp, tmp_sum, y, H);
}

void softmax_fused_launch(const float* x, float* y, int rows, int H,
                          cudaStream_t stream) {
  const size_t smem = (size_t)H * sizeof(float);
  const bool vec = (H % 4 == 0);
  if (smem > 48 * 1024) {
    // 整行放不下 smem 时退回 online 版本
    softmax_online_kernel<kBlock><<<rows, kBlock, 0, stream>>>(x, y, H);
  } else if (vec) {
    softmax_fused_vec4_kernel<kBlock>
        <<<rows, kBlock, smem, stream>>>(x, y, H);
  } else {
    // H 不是 4 的倍数，只能用标量版
    softmax_fused_kernel<kBlock><<<rows, kBlock, smem, stream>>>(x, y, H);
  }
}

void softmax_online_launch(const float* x, float* y, int rows, int H,
                           cudaStream_t stream) {
  softmax_online_kernel<kBlock><<<rows, kBlock, 0, stream>>>(x, y, H);
}
}