// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// 擬似 VRAM 32 GiB の確かめ：512 MiB を 64 個取れること、65 個目は断られること、11 GiB を超えた所も GPU で正しく書けて読めること
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
__global__ void fill(unsigned* a, unsigned base) { unsigned i = blockIdx.x * blockDim.x + threadIdx.x; a[i] = (base + i) * 2654435761u; }
int main() {
    const size_t MB = 1048576, block = 512 * MB, words = 65536, last = block / 4 - words; unsigned* p[66] = {}; int got = 0, bad = 0; double t0 = now();
    for (; got < 65; ++got) if (cudaMalloc(&p[got], block) != cudaSuccess) break;
    cudaGetLastError(); printf("blocks=%d (want 64) = %zu MiB\n", got, got * (block / MB)); if (got != 64) ++bad;
    printf("alloc %.1f s\n", now() - t0); t0 = now();
    unsigned* h = (unsigned*)malloc(words * 4); int test[4] = {0, 23, 40, 63};
    for (int k = 0; k < 4; ++k) { int b = test[k]; if (b >= got) { ++bad; continue; }
        for (int e = 0; e < 2; ++e) { unsigned* q = p[b] + (e ? last : 0); unsigned base = (unsigned)(b * 7919 + e * 104729);
            fill<<<words / 256, 256>>>(q, base); cudaError_t r = cudaMemcpy(h, q, words * 4, cudaMemcpyDeviceToHost); int wrong = r != cudaSuccess;
            for (unsigned i = 0; i < words; ++i) wrong += h[i] != (base + i) * 2654435761u; bad += wrong; printf("block %d end %d wrong=%d\n", b, e, wrong); } }
    printf("ends %.1f s\n", now() - t0); t0 = now();
    // 四つのかたまり（2 GiB）を GPU ですみまで埋め、飛び飛びに読み返す
    if (got == 64) { for (int b = 60; b < 64; ++b) fill<<<int(block / 4 / 256), 256>>>(p[b], b * 7919u); cudaDeviceSynchronize();
        for (int b = 60; b < 64; ++b) for (size_t at = 0; at < block / 4; at += 16777216 + words) { size_t n = block / 4 - at < words ? block / 4 - at : words; int wrong = cudaMemcpy(h, p[b] + at, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess;
            for (size_t i = 0; i < n; ++i) wrong += h[i] != (unsigned)(b * 7919u + at + i) * 2654435761u; bad += wrong; }
        printf("full 2 GiB %.1f s bad=%d\n", now() - t0, bad); }
    int err = (int)cudaGetLastError(); for (int i = 0; i < got; ++i) bad += cudaFree(p[i]) != cudaSuccess;
    printf("vram32 bad=%d err=%d\n", bad, err); return bad || err; }
