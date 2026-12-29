#include <cmath>
__global__ void rmsnorm_kernel(
    const float* z,
    const float* weight,
    float* y,
    int hidden,
    float eps )
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // 第一步：线程局部累加平方和
    float sum = 0.0f;
    for (int col = tid; col < hidden; col += blockDim.x)
    {
        int idx = row * hidden + col;
        float val = z[idx];
        sum += val * val;
    }

    // 第二步：共享内存 + block 树形归约
    __shared__ float partial[128];
    partial[tid] = sum;
    __syncthreads(); // 等所有线程都写完共享内存

    // 树形归约，stride 不断减半
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads(); // 全部线程抵达同步点，放在 if 外面！
    }

    // 归约完成后，partial[0] 就是这一整行的平方和

    if (tid == 0)
    {
        float mean_sq = partial[0] / hidden + eps;
        partial[0] = rsqrtf(mean_sq);
    }
    __syncthreads(); // 等待 thread0 写完，其他线程安全读取

    float inv_rms = partial[0];

    // 第四步：跨步循环，计算输出 y
    for (int col = tid; col < hidden; col += blockDim.x)
    {
        int idx = row * hidden + col;
        // weight 是一维 [hidden]，按列下标 col 索引
        y[idx] = z[idx] * inv_rms * weight[col];
    }
}
extern "C" int rmsnorm_fp32(
    const float* z,
    const float* weight,
    float* y,
    int rows,
    int hidden,
    float eps,
    cudaStream_t stream )
{
    // 空指针检查
    if (z == nullptr || weight == nullptr || y == nullptr)
    {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    // 维度合法性检查：行数、特征长度必须 > 0
    if (rows <= 0 || hidden <= 0)
    {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    // eps 必须是正数、有限值
    if (!(eps > 0.0f && isfinite(eps)))
    {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    // 一个 block 处理一行，block 数量 = rows；每个 block 固定 128 线程
    dim3 blockDim(128);
    dim3 gridDim(rows);

    // 在指定流上启动 kernel
    rmsnorm_kernel<<<gridDim, blockDim, 0, stream>>>(z, weight, y, hidden, eps);

    // 获取 kernel 启动阶段错误并返回
    return static_cast<int>(cudaGetLastError());
}

