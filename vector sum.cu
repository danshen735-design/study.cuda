
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <iostream>
#include<vector>
#ifdef __INTELLISENSE__
void __syncthreads();
#endif

__global__ void vector_sum(float*b,const float*a,int N)
{
    size_t idx = threadIdx.x;
    extern __shared__ float data[];
   
    float sum = 0.0f;
    for (int i = idx; i < N; i+=blockDim.x)
    {
        sum += a[i];
        
    }
    data[idx] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if(idx<stride)
        data[idx] = data[idx] + data[idx+stride];
        __syncthreads();
    };
    if (idx == 0)
    b[0] = data[0];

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
    float* d_sum;
    cudaMalloc((void**)&d_sum, sizeof(float));



    //预热10次 之后执行50次 计算50次的平均时间     一个block,256个thread
    int warm = 10;
    int thread1 = 256;
    int thread2 = 512;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for(int i=0;i<warm;i++)
    vector_sum << <1, thread1, sizeof(float)* thread1 >> > (d_sum, d_a, N);

    cudaEventRecord(start);
    for (int i = 0; i < 50 ;i++)
        vector_sum << <1, thread1,sizeof(float)*thread1 >> > (d_sum, d_a, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float alltime=0;
    cudaEventElapsedTime(&alltime,start,stop);
    std::cout <<"一个block,256个thread执行50次需要:" << alltime << "ms" << '\n';         //940 ms
    cudaFree(d_sum);


    //预热10次 之后执行50次 计算50次的平均时间     一个block,256个thread
    float* d_sum1;
    cudaMalloc((void**)&d_sum1, sizeof(float));
    for (int i = 0; i < warm; i++)
        vector_sum << <1, thread2, sizeof(float)* thread2>> > (d_sum1, d_a, N);

    cudaEventRecord(start);
    for (int i = 0; i < 50; i++)
        vector_sum << <1, thread2, sizeof(float)* thread2>> > (d_sum1, d_a, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float alltime1 = 0;
    cudaEventElapsedTime(&alltime1, start, stop);
    std::cout << "一个block,512个thread执行50次需要:" << alltime1 << "ms" << '\n';    //468 ms


    
    cudaFree(d_sum1);
    cudaFree(d_a);
    //a自己就可以销毁 不需要我们操作
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
