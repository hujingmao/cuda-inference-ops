#include <cuda_runtime.h>

__global__ void residual_add_kernel(
    const float* x,
    const float* residual,
    float* z,
    int n
) {
    // 计算线程的全局索引
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    // 判断索引是否合法
    if(idx<n){
        z[idx]=x[idx]+residual[idx];
    }
    // 执行逐元素加法
}
extern "C" int residual_add_fp32(
    const float* x,
    const float* residual,
    float* z,
    int n,
    cudaStream_t stream )
{
    if (n <= 0 || !x || !residual || !z) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    int threads = 128;
    // 向上取整计算 block 数量
    int blocks = (n + threads - 1) / threads;

    // 启动 kernel，共享内存 0，使用传入的 stream
    residual_add_kernel<<<blocks, threads, 0, stream>>>(x, residual, z, n);

    return static_cast<int>(cudaGetLastError());
}
