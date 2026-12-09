#include "common.cuh"
#include "ops.h"

namespace mini{
namespace{
constexpr int kBlock = 256;
__global__ void add_kernel(const float* __restrict__ x,
                           const float* __restrict__ residual,
                           float* __restrict__ z, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) z[i] = x[i] + residual[i];
}

__global__ void sumsq_kernel(const float* __restrict__ z,
                            float* __restrict__ ss, int H) {
//ss 平方和的输出数组 H矩阵每一行的元素列宽  
// scratch[32] 片上共享内存中转站 warp间数据流转
__shared__ float scratch[32];
//第 0 号 Block（blockIdx.x == 0）第 1 号 Block（blockIdx.x == 1）...
const float* zr = z + (int64_t)blockIdx.x * H;
float acc = 0.f;
for (int i = threadIdx.x; i < H; i +=kBlock){
    float v = zr[i];
    acc = fmaf(v, v, acc);
}
acc = block_sum<kBlock>(acc, scratch);
if (threadIdx.x == 0) ss[blockIdx.x] = acc;
}
// 
__global__ void normalize_kernel(const float* __restrict__ z,
                                const float* __restrict__ w,
                                const float* __restrict__ ss,
                                float* __restrict__ y, int H, float eps) {
    const int row = blockIdx.x;
    const float* zr = z + (int64_t)row * H;
    float* yr = y + (int64_t)row * H;
    const float inv = rsqrtf(ss[row] / H + eps);
    //标准的block-stride块内跨步循环，假设整行长度是H 块内线程数是kBlock
    for (int i = threadIdx.x; i < H; i +=kBlock){//每个线程执行 i += kBlock（下标加 256），0 ~ 255 号线程接着同时处理第 256 ~ 511 个元素；
        yr[i] = zr[i] * inv * w[i];
    }
  }

//加法----存片上----求平方和-----归一化写出   在一个kernel中用动态共享内存smem存储中间结果z，省掉中间显存往返。
//true or false 自动生成完全独立零多余分支的专属显卡机器码
//比如BLOCK = 256编译器在编译时就知道一共有256个线程 8个warp，于是把block_sum<156>的折半归约步骤平铺展开成固定几条寄存器洗牌指令

template <int BLOCK,bool WRITE_RES>
__global__ void fused_rmsnorm_vec4_kernel(const float* __restrict__ x,
                                          const float* __restrict__ residual,
                                          const float* __restrict__ weight,
                                          float* __restrict__ y,
                                          float* __restrict__ residual_out,
                                          int H,float eps){
extern __shared__ float smem[];//在内部共享内存里，用来把当前运行出来的假发结果z = x + residual也就是H个float暂存在芯片上
//取代之前的把中间结果写回慢速全局显存再回读的操作。
  extern __shared__ float smem[];  // H 个 float，存 z = x + residual
  __shared__ float scratch[32];

  const int row = blockIdx.x; // 0代表第0行 1代表第1行
  const int64_t off = (int64_t)row * H; //算出本行再显存里的起始元素偏移
  //二维矩阵再显存里是按行拉直成一维。每行固定H个位置。跨过row*H个元素
  const int H4 = H >>2 ;//把标量个数折算成float4向量个数
  //物理意义是4个连续的float打包成1个float4 来搬运 例如一行原本有H = 128个float，折算成H4 = 32个float4
  const float4* x4 = reinterpret_cast<const float4*>(x + off);
  const float4* r4 = reinterpret_cast<const float4*>(residual + off);
  float4* s4 = reinterpret_cast<float4*>(smem);
  float4* y4 = reinterpret_cast<float4*>(y + off);
  const float4* w4 = reinterpret_cast<const float4*>(weight);

  float acc = 0.f;//每个线程在自己速度最快的寄存器建一个局部累加器acc，用来统计自己经手的所有数字的平方和
  for(int i = threadIdx.x; i < H4; i += BLOCK){
    float4 a = __ldg(x4 + i);
    float4 b = __ldg(r4 + i);
    float4 c ;
    c.x = a.x + b.x;
    c.y = a.y + b.y;
    c.z = a.z + b.z;
    c.w = a.w + b.w;
    s4[i] = c;//最关键的算子动作，把算出来的加法结果c直接写进片上共享内存smem

    acc = fmaf(c.x, c.x, acc);
    acc = fmaf(c.y, c.y, acc);
    acc = fmaf(c.z, c.z, acc);
    acc = fmaf(c.w, c.w, acc);
  }
  //block_sum<BLOCK>(acc, scratch) 把acc这个float4向量的每个分量都加起来，得到一个float值
  //举例：假设一行共有H= 8个 则打包成2组float4 线程一共有BLOCK = 4个线程来干活
  //0现场算完了第 0 组数（比如 [1, 2, 1, 2]），把它写进了共享内存 s4[0]，自己口袋寄存器 acc = 1² + 2² + 1² + 2² = 10；
//1 号线程算完了第 1 组数（比如 [2, 2, 1, 1]），把它写进了共享内存 s4[1]，自己口袋寄存器 acc = 2² + 2² + 1² + 1² = 10；
//  2 号、3 号线程acc = 0。
//硬件通过寄存器洗牌和 scratch，把 10 + 10 + 0 + 0 加在一起，算出 20；
//发回执（广播）：/block_sum 把算出来的总账 20 塞进每一个线程的 total 变量里——现在 0号、1号、2号、3号线程手里的 total 全都是 20 了
  const float total = block_sum<BLOCK>(acc, scratch);
  const float inv = rsqrtf(total/H + eps);

  // 上面for循环已经完成了加法结果z = x + residual 放在共享内存smem中
  //256个线程各自的寄存器acc中都有 数据的局部平方和
  float4* ro4 = nullptr;
  if constexpr (WRITE_RES) ro4 = reinterpret_cast<float4*>(residual_out + off);
  for (int i = threadIdx.x; i < H4; i += BLOCK) {
    float4 c = s4[i];
    if constexpr (WRITE_RES) ro4[i] = c;
    float4 wv = __ldg(w4 + i);
    float4 o;
    o.x = c.x * inv * wv.x;
    o.y = c.y * inv * wv.y;
    o.z = c.z * inv * wv.z;
    o.w = c.w * inv * wv.w;
    y4[i] = o;
  }
}
// 标量版：H 不是 4 的倍数时走这里（性能不重要，只保证正确性）
template <int BLOCK, bool WRITE_RES>
__global__ void fused_rmsnorm_scalar_kernel(const float* __restrict__ x,
                                            const float* __restrict__ residual,
                                            const float* __restrict__ weight,
                                            float* __restrict__ y,
                                            float* __restrict__ residual_out,
                                            int H, float eps) {
  extern __shared__ float smem[];
  __shared__ float scratch[32];
  const int row = blockIdx.x;
  const float* xr = x + (int64_t)row * H;
  const float* rr = residual + (int64_t)row * H;
  float* yr = y + (int64_t)row * H;
  float* ror = nullptr;
  if constexpr (WRITE_RES) ror = residual_out + (int64_t)row * H;

    float acc = 0.f;
  for (int i = threadIdx.x; i < H; i += BLOCK) {
    float c = xr[i] + rr[i];
    smem[i] = c;
    acc = fmaf(c, c, acc);
  }
  const float total = block_sum<BLOCK>(acc, scratch);
  const float inv = rsqrtf(total / H + eps);
  for (int i = threadIdx.x; i < H; i += BLOCK) {
    if constexpr (WRITE_RES) ror[i] = smem[i];
    yr[i] = smem[i] * inv * weight[i];
  }
}
 }//namespace

 void rmsnorm_naive_launch(const float* x, const float* residual,
                          const float* weight, float* y, float* tmp_z,
                          float* tmp_sum, int rows, int H, float eps,
                          cudaStream_t stream) {
  const int64_t n = (int64_t)rows * H;
  const int grid1d = (int)((n + kBlock - 1) / kBlock);
  add_kernel<<<grid1d, kBlock, 0, stream>>>(x, residual, tmp_z, n);
  sumsq_kernel<<<rows, kBlock, 0, stream>>>(tmp_z, tmp_sum, H);
  normalize_kernel<<<rows, kBlock, 0, stream>>>(tmp_z, weight, tmp_sum, y, H,
                                                eps);
}
void rmsnorm_fused_launch(const float* x, const float* residual,
                          const float* weight, float* y, float* residual_out,
                          int rows, int H, float eps, cudaStream_t stream) {
  const size_t smem = (size_t)H * sizeof(float);
  const bool vec = (H % 4 == 0);
  const bool wr = (residual_out != nullptr);

  if (vec && wr) {
    fused_rmsnorm_vec4_kernel<kBlock, true>
        <<<rows, kBlock, smem, stream>>>(x, residual, weight, y, residual_out,
                                         H, eps);
  } else if (vec) {
    fused_rmsnorm_vec4_kernel<kBlock, false>
        <<<rows, kBlock, smem, stream>>>(x, residual, weight, y, residual_out,
                                         H, eps);
  } else if (wr) {
    fused_rmsnorm_scalar_kernel<kBlock, true>
        <<<rows, kBlock, smem, stream>>>(x, residual, weight, y, residual_out,
                                         H, eps);
  } else {
    fused_rmsnorm_scalar_kernel<kBlock, false>
        <<<rows, kBlock, smem, stream>>>(x, residual, weight, y, residual_out,
                                         H, eps);
  }
}

                                          }//namespace mini


