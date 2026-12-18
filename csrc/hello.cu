// Smoke test: adds two vectors on the GPU and checks the answer on the CPU.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 20;
    float *a, *b, *c;
    cudaMallocManaged(&a, n * sizeof(float));
    cudaMallocManaged(&b, n * sizeof(float));
    cudaMallocManaged(&c, n * sizeof(float));
    for (int i = 0; i < n; ++i) { a[i] = i; b[i] = 2.0f * i; }
    add<<<(n + 255) / 256, 256>>>(a, b, c, n);
    cudaError_t err = cudaDeviceSynchronize();
    int bad = 0;
    for (int i = 0; i < n; ++i) bad += c[i] != 3.0f * i;
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("%s, compute %d.%d: %s (%d wrong of %d)\n", p.name, p.major, p.minor,
           err == cudaSuccess && bad == 0 ? "OK" : cudaGetErrorString(err), bad, n);
    cudaFree(a); cudaFree(b); cudaFree(c);
    return bad != 0 || err != cudaSuccess;
}
