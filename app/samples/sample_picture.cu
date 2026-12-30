// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Draws one picture (a Julia set) and writes it to picture.bmp in the folder it runs in. It needs no arguments.
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#define W 1920
#define H 1080
__device__ unsigned char tone(float v) { return (unsigned char)((v < 0.f ? 0.f : v > 1.f ? 1.f : v) * 255.f + 0.5f); }
// 2 x 2 samples per pixel, at most 220 steps each; blue, green, red as a .bmp file has them
__global__ void julia(uchar4* out, float cx, float cy, float zoom) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float r = 0, g = 0, b = 0;
    for (int s = 0; s < 4; ++s) {
        float zx = (x + 0.25f + 0.5f * (s & 1) - W * 0.5f) * zoom / H, zy = (y + 0.25f + 0.5f * (s >> 1) - H * 0.5f) * zoom / H, d = 0;
        int k = 0;
        for (; k < 220; ++k) { const float t = zx * zx - zy * zy + cx; zy = 2.f * zx * zy + cy; zx = t; d = zx * zx + zy * zy; if (d > 256.f) break; }
        if (k < 220) {
            const float v = sqrtf(fmaxf(k + 1.f - log2f(0.5f * log2f(d)), 0.f) / 60.f);
            r += 0.5f - 0.5f * cosf(6.2832f * (v * 0.9f)); g += 0.45f - 0.45f * cosf(6.2832f * (v * 0.9f - 0.10f)); b += 0.55f - 0.45f * cosf(6.2832f * (v * 0.9f - 0.22f));
        } else { r += 0.02f; g += 0.02f; b += 0.05f; }
    }
    out[y * W + x] = make_uchar4(tone(b * 0.25f), tone(g * 0.25f), tone(r * 0.25f), 255);
}
int main() {
    const size_t n = size_t(W) * H; uchar4* d; std::vector<uchar4> h(n);
    if (cudaMalloc(&d, n * sizeof(uchar4)) != cudaSuccess) { printf("alloc failed\n"); return 1; }
    julia<<<dim3(W / 16, H / 12), dim3(16, 12)>>>(d, -0.5587f, 0.5564f, 2.25f);
    cudaMemcpy(h.data(), d, n * sizeof(uchar4), cudaMemcpyDeviceToHost); cudaFree(d);
    if (const cudaError_t e = cudaGetLastError()) { printf("error %d\n", int(e)); return 1; }
    unsigned char head[54] = {'B', 'M'}; auto put = [&](int at, unsigned v) { for (int i = 0; i < 4; ++i) head[at + i] = (unsigned char)(v >> (8 * i)); };
    put(2, unsigned(54 + n * 4)); put(10, 54); put(14, 40); put(18, W); put(22, H); head[26] = 1; head[28] = 32; put(34, unsigned(n * 4));
    FILE* f = fopen("picture.bmp", "wb"); const bool ok = f && fwrite(head, 1, 54, f) == 54 && fwrite(h.data(), 4, n, f) == n;
    if ((f && fclose(f)) || !ok) { printf("cannot write picture.bmp\n"); return 1; }
    printf("picture.bmp: %d x %d\n", W, H); return 0;
}
