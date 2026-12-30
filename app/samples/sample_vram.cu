// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Uses pseudo VRAM so that it can be seen: four blocks of 256 MiB, one after another. A single allocation of 256 MiB or more goes to pseudo VRAM
// (when it is on). Every number is written, changed and added up by kernels, and the sums and samples are compared with the right answers.
// 擬似VRAM を使うところを見るための計算。256 MiB ずつ、四つの領域を順に確保する
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>
__global__ void fill(unsigned* a, unsigned base) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; a[i] = base + i; }
__global__ void change(unsigned* a) { const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; a[i] = a[i] * 2654435761u + 7u; }
// one thread adds up 16384 neighbours
__global__ void add(const unsigned* a, unsigned* sums) { const unsigned t = blockIdx.x * blockDim.x + threadIdx.x; unsigned s = 0; for (unsigned i = 0; i < 16384u; ++i) s += a[t * 16384u + i]; sums[t] = s; }
int main() {
    const size_t bytes = size_t(256) << 20, n = bytes / 4, parts = n / 16384; unsigned *p[4] = {}, *sums = nullptr; static unsigned h[4096]; int got = 0; long long bad = 0;
    const char *disk = getenv("SSD2CUDA_DISK"), *cap = getenv("GOHANKUUDA_DISK_CAP"); const unsigned long long room = disk && *disk ? (cap ? strtoull(cap, nullptr, 10) : ~0ull) : 0;
    const int want = room >= 4 * bytes ? 4 : int(room / bytes);
    if (!want) { printf("擬似VRAM を使用しない設定なので、この計算は動かしません。メニューの「擬似VRAM」で量を選んでから、もう一度押してください。\nPseudo VRAM is off. Choose an amount in the menu and press the button again.\n"); return 0; }
    auto step = [&](const char* what) { cudaDeviceSynchronize(); printf("%s\n", what); fflush(stdout); std::this_thread::sleep_for(std::chrono::milliseconds(1500)); }; char line[160];
    if (cudaMalloc(&sums, parts * 4) != cudaSuccess) { printf("alloc failed\n"); return 1; }
    for (; got < want; ++got) {
        if (cudaMalloc(&p[got], bytes) != cudaSuccess) { printf("擬似VRAM を確保できませんでした（%d MB まで）。\npseudo VRAM: the next block was refused\n", got * 256); ++bad; break; }
        fill<<<int(n / 256), 256>>>(p[got], got * 1000003u); change<<<int(n / 256), 256>>>(p[got]);
        snprintf(line, sizeof line, "擬似VRAM を %d MB 使用中 / using %d MB", (got + 1) * 256, (got + 1) * 256); step(line);
    }
    for (int b = 0; b < got; ++b) {
        add<<<int(parts / 256), 256>>>(p[b], sums); unsigned s = 0, right = 0;
        for (size_t at = 0; at < parts; at += 4096) { if (cudaMemcpy(h, sums + at, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) ++bad; for (unsigned v : h) s += v; }
        // the sum of (base + i) * k + 7 over i, in 32 bits
        right = unsigned(n) * (b * 1000003u) + unsigned((unsigned long long)n * (n - 1) / 2); right = right * 2654435761u + 7u * unsigned(n); if (s != right) ++bad;
        for (size_t at : {size_t(0), n / 2, n - 4096}) { if (cudaMemcpy(h, p[b] + at, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) ++bad; for (unsigned i = 0; i < 4096; ++i) bad += h[i] != (b * 1000003u + unsigned(at) + i) * 2654435761u + 7u; }
    }
    const int err = int(cudaGetLastError()); if (!bad && !err) printf("%d MB の値が、すべて正しいことを確かめました。\nAll %d MB were checked and are right.\n", got * 256, got * 256);
    for (int b = 0; b < got; ++b) if (cudaFree(p[b]) != cudaSuccess) ++bad;
    cudaFree(sums); step("擬似VRAM を返しました（使用量は 0 に戻ります） / released"); printf("vram bad=%lld err=%d\n", bad, err); return bad || err;
}
