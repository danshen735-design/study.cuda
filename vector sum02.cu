
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <iostream>
#include<vector>

__global__ void vector_sum_partial(
    float* partial,
    const float* a,
    size_t N)
{
    // Block 内线程索引
    size_t idx = threadIdx.x;

    // 全局线程索引
    size_t tid = blockIdx.x * blockDim.x + idx;

    // 整个 Grid 的线程总数
    size_t totalThreads = gridDim.x * blockDim.x;

    // 每个 Block 独立拥有的 Shared Memory
    extern __shared__ float data[];

    // 每个线程计算自己的局部和
    float sum = 0.0f;

    for (size_t i = tid; i < N; i += totalThreads)
    {
        sum += a[i];
    }

    // 写入当前 Block 的 Shared Memory
    data[idx] = sum;

    __syncthreads();

    // Block 内部进行树形归约
    for (int stride = blockDim.x / 2;
        stride > 0;
        stride /= 2)
    {
        if (idx < stride)
        {
            data[idx] += data[idx + stride];
        }

        __syncthreads();
    }

    // 每个 Block 的 0 号线程输出局部结果
    if (idx == 0)
    {
        partial[blockIdx.x] = data[0];
    }
}


// ============================================================
// 第二阶段：将所有 Block 的局部结果进行最终归约
// ============================================================

__global__ void reduce_partial(
    float* result,
    const float* partial,
    size_t numBlocks)
{
    size_t idx = threadIdx.x;

    extern __shared__ float data[];

    float sum = 0.0f;

    // 每个线程读取一个或多个局部结果
    for (size_t i = idx; i < numBlocks; i += blockDim.x)
    {
        sum += partial[i];
    }

    data[idx] = sum;

    __syncthreads();

    // 最终归约
    for (int stride = blockDim.x / 2;
        stride > 0;
        stride /= 2)
    {
        if (idx < stride)
        {
            data[idx] += data[idx + stride];
        }

        __syncthreads();
    }

    // 输出最终结果
    if (idx == 0)
    {
        result[0] = data[0];
    }
}

int main()
{
    int N = 16 * 1024 * 1024;
    size_t totalbyte = sizeof(float) * N;
    std::vector<float>data(N);
    for (int i = 0; i < N; i++)
        data[i] = data[i] + 1.0f;
    float* a = data.data();

    float* d_a;
    cudaMalloc((void**)&d_a, totalbyte);
    cudaMemcpy(d_a, a, totalbyte, cudaMemcpyHostToDevice);
    
    float* d_partial_sum;
    cudaMalloc((void**)&d_partial_sum, sizeof(float)*256);

    float* d_sum;
    cudaMalloc((void**)&d_sum, sizeof(float));



    //预热10次 之后执行50次 计算50次的平均时间     一个block,256个thread
    int warm = 10;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < warm; i++)
    {
        vector_sum_partial << <256, 256, sizeof(float)* 256 >> > (d_partial_sum, d_a, N);
        reduce_partial << <1, 256, sizeof(float) * 256 >> > (d_sum, d_partial_sum, 256);
    }
    cudaEventRecord(start);
    for (int i = 0; i < 50; i++)
    {
        vector_sum_partial << <256, 256, sizeof(float) * 256 >> > (d_partial_sum, d_a, N);
        reduce_partial << <1, 256, sizeof(float) * 256 >> > (d_sum, d_partial_sum, 256);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float alltime = 0;
    cudaEventElapsedTime(&alltime, start, stop);
    std::cout << "256个block,256个thread执行50次需要:" << alltime << "ms" << '\n';          //52ms
   
    cudaFree(d_partial_sum);
    cudaFree(d_sum);
    cudaFree(d_a);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
