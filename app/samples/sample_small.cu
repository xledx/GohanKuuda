// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
#include <cstdio>
#include <cuda_runtime.h>
__global__ void f(const int* a, int* b, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) b[i] = a[i] * 3 + i; }
int main() { const int n = 1 << 20; static int h[n], g[n]; for (int i = 0; i < n; ++i) h[i] = i ^ 12345; int *a, *b;
    if (cudaMalloc(&a, n * sizeof(int)) || cudaMalloc(&b, n * sizeof(int))) { printf("alloc failed\n"); return 1; }
    cudaMemcpy(a, h, n * sizeof(int), cudaMemcpyHostToDevice); f<<<(n + 255) / 256, 256>>>(a, b, n); cudaMemcpy(g, b, n * sizeof(int), cudaMemcpyDeviceToHost);
    int bad = 0; for (int i = 0; i < n; ++i) bad += g[i] != h[i] * 3 + i; printf("small bad=%d err=%d\n", bad, int(cudaGetLastError())); cudaFree(a); cudaFree(b); return bad != 0; }
