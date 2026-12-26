// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// A check of 32 GiB of pseudo VRAM: 64 blocks of 512 MiB can be allocated, the 65th is refused, and data written by the GPU
// in different places of them is read back correctly. It does not write to all of the 32 GiB.
// Run it with a folder on an external disk that has at least 45 GiB free (the last line is "vram32 bad=0 err=0" when it passes):
//   SSD2CUDA_DEVICE=gpu SSD2CUDA_DISK=/Volumes/DISK/FOLDER SSD2CUDA_DISK_CAP=34359738368 ./pseudo_vram_32g
// 擬似VRAM 32 GiB の試験：512 MiB の領域を 64 個確保できること、65 個目を拒否すること、
// 各所に GPU で書き込んだ値を正しく読み戻せることを確認する。32 GiB 全体への書き込みは行わない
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
    // fill four whole blocks (2 GiB) on the GPU and read back parts of them / 四つの領域（2 GiB）全体に GPU で書き込み、一部を読み戻す
    if (got == 64) { for (int b = 60; b < 64; ++b) fill<<<int(block / 4 / 256), 256>>>(p[b], b * 7919u); cudaDeviceSynchronize();
        for (int b = 60; b < 64; ++b) for (size_t at = 0; at < block / 4; at += 16777216 + words) { size_t n = block / 4 - at < words ? block / 4 - at : words; int wrong = cudaMemcpy(h, p[b] + at, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess;
            for (size_t i = 0; i < n; ++i) wrong += h[i] != (unsigned)(b * 7919u + at + i) * 2654435761u; bad += wrong; }
        printf("full 2 GiB %.1f s bad=%d\n", now() - t0, bad); }
    int err = (int)cudaGetLastError(); for (int i = 0; i < got; ++i) bad += cudaFree(p[i]) != cudaSuccess;
    printf("vram32 bad=%d err=%d\n", bad, err); return bad || err; }
