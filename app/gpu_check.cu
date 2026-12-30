// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.23: does this Mac's GPU compute right? The service runs this once before the first job on the GPU: whole numbers, fractions that have exact
// answers, a block that shares memory and waits for its threads, and counting together. Exit code 0 means that every answer was right.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void ints(const int* a, int* b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = a[i] * 3 + i; }
__global__ void floats(const float* a, float* b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = a[i] * float(i % 7) + 0.5f; }
__global__ void turn(const int* a, int* b) { __shared__ int s[64]; int t = threadIdx.x, i = blockIdx.x * 64 + t; s[t] = a[i]; __syncthreads(); b[i] = s[63 - t]; }
__global__ void count(const int* a, int* c, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n && (a[i] & 1)) atomicAdd(c, 1); }
int main() {
    const int n = 1 << 16; static int h[n], g[n]; static float x[n], y[n]; int *a, *b, *c; float *p, *q; int bad = 0, odd = 0, got = 0;
    for (int i = 0; i < n; ++i) { h[i] = i ^ 12345; x[i] = float(i % 1024); odd += h[i] & 1; }
    if (cudaMalloc(&a, sizeof h) || cudaMalloc(&b, sizeof h) || cudaMalloc(&c, sizeof(int)) || cudaMalloc(&p, sizeof x) || cudaMalloc(&q, sizeof x)) { printf("check: no memory\n"); return 2; }
    cudaMemcpy(a, h, sizeof h, cudaMemcpyHostToDevice); cudaMemcpy(p, x, sizeof x, cudaMemcpyHostToDevice); cudaMemset(b, 0, sizeof h); cudaMemset(q, 0, sizeof x); cudaMemset(c, 0, sizeof(int));
    ints<<<n / 64, 64>>>(a, b, n); cudaMemcpy(g, b, sizeof h, cudaMemcpyDeviceToHost); for (int i = 0; i < n; ++i) bad += g[i] != h[i] * 3 + i;
    floats<<<n / 64, 64>>>(p, q, n); cudaMemcpy(y, q, sizeof x, cudaMemcpyDeviceToHost); for (int i = 0; i < n; ++i) bad += y[i] != x[i] * float(i % 7) + 0.5f;
    turn<<<n / 64, 64>>>(a, b); cudaMemcpy(g, b, sizeof h, cudaMemcpyDeviceToHost); for (int i = 0; i < n; ++i) bad += g[i] != h[(i / 64) * 64 + 63 - i % 64];
    count<<<n / 64, 64>>>(a, c, n); cudaMemcpy(&got, c, sizeof got, cudaMemcpyDeviceToHost); bad += got != odd;
    const int err = int(cudaGetLastError()); printf("check bad=%d err=%d\n", bad, err); return err ? 3 : bad ? 1 : 0;
}
