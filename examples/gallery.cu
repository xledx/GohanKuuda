// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Test pictures and a test video, computed frame by frame: a Julia set, a reaction-diffusion pattern, two passing galaxies.
// usage: gallery OUT.rgba STILLS_DIR [frames per scene] [keep]   (OUT gets raw 1920x1080 RGBA frames, 30 per second)
// keep: all frames stay in device memory (3.7 GB for 450 frames) until everything is computed; with pseudo VRAM they can live on a disk
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#define W 1920
#define H 1080
#define GW 480
#define GH 270

__device__ float clamp01(float v) { return v < 0.f ? 0.f : v > 1.f ? 1.f : v; }
__device__ uchar4 color(float r, float g, float b) {
    return make_uchar4((unsigned char)(clamp01(r) * 255.f + 0.5f), (unsigned char)(clamp01(g) * 255.f + 0.5f), (unsigned char)(clamp01(b) * 255.f + 0.5f), 255);
}

// 1. Julia set, 2 x 2 samples per pixel, smooth colors
__global__ void julia(uchar4* out, float cx, float cy, float zoom) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float r = 0, g = 0, b = 0;
    for (int s = 0; s < 4; ++s) {
        float zx = (x + 0.25f + 0.5f * (s & 1) - W * 0.5f) * zoom / H, zy = (y + 0.25f + 0.5f * (s >> 1) - H * 0.5f) * zoom / H;
        int k = 0; float d = 0;
        for (; k < 220; ++k) { const float t = zx * zx - zy * zy + cx; zy = 2.f * zx * zy + cy; zx = t; d = zx * zx + zy * zy; if (d > 256.f) break; }
        if (k < 220) {
            const float v = sqrtf(fmaxf(k + 1.f - log2f(0.5f * log2f(d)), 0.f) / 60.f);
            r += 0.5f - 0.5f * cosf(6.2832f * (v * 0.9f)); g += 0.45f - 0.45f * cosf(6.2832f * (v * 0.9f - 0.10f)); b += 0.55f - 0.45f * cosf(6.2832f * (v * 0.9f - 0.22f));
        } else { r += 0.02f; g += 0.02f; b += 0.05f; }
    }
    out[y * W + x] = color(r * 0.25f, g * 0.25f, b * 0.25f);
}

// 2. Gray-Scott reaction and diffusion
__global__ void grayScott(const float2* a, float2* b) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= GW || y >= GH) return;
    const int l = (x + GW - 1) % GW, r = (x + 1) % GW, u = (y + GH - 1) % GH * GW, d = (y + 1) % GH * GW, m = y * GW;
    const float2 c = a[m + x];
    const float lu = 0.2f * (a[m + l].x + a[m + r].x + a[u + x].x + a[d + x].x) + 0.05f * (a[u + l].x + a[u + r].x + a[d + l].x + a[d + r].x) - c.x;
    const float lv = 0.2f * (a[m + l].y + a[m + r].y + a[u + x].y + a[d + x].y) + 0.05f * (a[u + l].y + a[u + r].y + a[d + l].y + a[d + r].y) - c.y;
    const float w = c.x * c.y * c.y;
    b[m + x] = make_float2(c.x + lu - w + 0.0545f * (1.f - c.x), c.y + 0.5f * lv + w - (0.0545f + 0.062f) * c.y);
}
__device__ float height(const float2* a, float fx, float fy) {
    const int x = int(floorf(fx)), y = int(floorf(fy)); const float tx = fx - x, ty = fy - y;
    const int x0 = (x + GW) % GW, x1 = (x + 1 + GW) % GW, y0 = (y + GH) % GH * GW, y1 = (y + 1 + GH) % GH * GW;
    return (a[y0 + x0].y * (1 - tx) + a[y0 + x1].y * tx) * (1 - ty) + (a[y1 + x0].y * (1 - tx) + a[y1 + x1].y * tx) * ty;
}
__global__ void shade(const float2* a, uchar4* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float fx = x * float(GW) / W, fy = y * float(GH) / H, h = height(a, fx, fy);
    const float nx = (height(a, fx - 1, fy) - height(a, fx + 1, fy)) * 5.f, ny = (height(a, fx, fy - 1) - height(a, fx, fy + 1)) * 5.f, n = 1.f / sqrtf(nx * nx + ny * ny + 1.f);
    const float light = clamp01((-0.5f * nx - 0.6f * ny + 0.62f) * n), shine = powf(clamp01((-0.3f * nx - 0.36f * ny + 0.88f) * n), 40.f), t = clamp01(h * 3.f);
    out[y * W + x] = color((0.03f + 0.95f * t) * (0.35f + light) + 0.35f * shine, (0.10f + 0.42f * t) * (0.35f + light) + 0.35f * shine, (0.20f + 0.12f * t) * (0.35f + light) + 0.35f * shine);
}

// 3. Two galaxies: every star feels both centers, the centers feel each other
struct Star { float px, py, pz, vx, vy, vz; };
__device__ float3 pull(float3 p, float3 c, float mass) {
    const float x = c.x - p.x, y = c.y - p.y, z = c.z - p.z, d = x * x + y * y + z * z + 0.02f, f = mass / (d * sqrtf(d));
    return make_float3(x * f, y * f, z * f);
}
__global__ void born(Star* s, int n, float3 c0, float3 w0, float3 c1, float3 w1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    curandState_t g; curand_init(20261226 + i, 0, 0, &g);
    const bool second = i % 5 >= 3; const float size = second ? 0.75f : 1.05f, mass = second ? 0.7f : 1.f;
    const float r = 0.06f + size * sqrtf(-logf(curand_uniform(&g)) * 0.16f) * (0.3f + 0.7f * curand_uniform(&g)), a = 6.2831853f * curand_uniform(&g), z = 0.02f * curand_normal(&g);
    const float v = sqrtf(mass * r * r / powf(r * r + 0.02f, 1.5f)), ca = cosf(a), sa = sinf(a), tilt = second ? 1.1f : 0.25f, ct = cosf(tilt), st = sinf(tilt);
    const float3 c = second ? c1 : c0, w = second ? w1 : w0;
    s[i].px = c.x + r * ca; s[i].py = c.y + r * sa * ct - z * st; s[i].pz = c.z + r * sa * st + z * ct;
    s[i].vx = w.x - v * sa; s[i].vy = w.y + v * ca * ct; s[i].vz = w.z + v * ca * st;
}
__global__ void drift(Star* s, int n, float3 c0, float3 c1, float dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    Star q = s[i]; const float3 p = make_float3(q.px, q.py, q.pz), a = pull(p, c0, 1.f), b = pull(p, c1, 0.7f);
    q.vx += (a.x + b.x) * dt; q.vy += (a.y + b.y) * dt; q.vz += (a.z + b.z) * dt; q.px += q.vx * dt; q.py += q.vy * dt; q.pz += q.vz * dt; s[i] = q;
}
__global__ void clear(int* sum) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < W * H * 3) sum[i] = 0; }
__global__ void splat(const Star* s, int n, int* sum, float turn) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const float c = cosf(turn), k = sinf(turn), x = s[i].px * c - s[i].pz * k, z = s[i].px * k + s[i].pz * c, y = s[i].py * 0.86f - z * 0.5f, e = 1.f / (4.6f + s[i].py * 0.5f + z * 0.86f);
    if (e <= 0.f || e > 2.f) return;
    const float fx = W * 0.5f + x * e * H * 1.75f, fy = H * 0.5f - y * e * H * 1.75f; const int ix = int(floorf(fx)), iy = int(floorf(fy));
    if (ix < 0 || iy < 0 || ix + 1 >= W || iy + 1 >= H) return;
    const bool second = i % 5 >= 3; const float tx = fx - ix, ty = fy - iy, hot = (i * 7 % 11) * 0.04f;
    const float r = second ? 0.45f + hot : 1.f, g = second ? 0.68f : 0.66f + hot * 0.5f, b = second ? 1.f : 0.36f + hot;
    for (int j = 0; j < 4; ++j) { const float w = ((j & 1) ? tx : 1 - tx) * ((j >> 1) ? ty : 1 - ty) * 256.f; int* o = sum + ((iy + (j >> 1)) * W + ix + (j & 1)) * 3;
        atomicAdd(o, int(w * r)); atomicAdd(o + 1, int(w * g)); atomicAdd(o + 2, int(w * b)); }
}
__global__ void expose(const int* sum, uchar4* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= W * H) return;
    const float k = 1.f / 260.f; out[i] = color(1.f - expf(-powf(sum[i * 3] * k, 0.8f)), 1.f - expf(-powf(sum[i * 3 + 1] * k, 0.8f)), 0.02f + 1.f - expf(-powf(sum[i * 3 + 2] * k, 0.8f)));
}

static FILE* gOut; static std::string gDir; static std::vector<uchar4> gHost(W * H);
static int gBad = 0;
struct Kept { uchar4* at; const char* still; };
static std::vector<uchar4*> gStore; static std::vector<Kept> gKept; static bool gKeep = false; static uchar4* gOne; static int gNext = 0;
static const int kPerBlock = 50;   // frames in one block of memory: 415 MB
static uchar4* place() { if (!gKeep) return gOne; uchar4* p = gStore[gNext / kPerBlock] + size_t(gNext % kPerBlock) * W * H; ++gNext; return p; }
static void write(uchar4* d, const char* still) {
    gBad += cudaMemcpy(gHost.data(), d, W * H * sizeof(uchar4), cudaMemcpyDeviceToHost) != cudaSuccess;
    gBad += fwrite(gHost.data(), 4, W * H, gOut) != size_t(W * H);
    if (!still) return;
    FILE* f = fopen((gDir + "/" + still + ".ppm").c_str(), "wb"); if (!f) { ++gBad; return; }
    fprintf(f, "P6\n%d %d\n255\n", W, H); for (const uchar4& p : gHost) { const unsigned char c[3] = {p.x, p.y, p.z}; fwrite(c, 1, 3, f); } fclose(f);
}
static void frame(uchar4* d, const char* still) { if (gKeep) gKept.push_back({d, still}); else write(d, still); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: gallery OUT.rgba STILLS_DIR [frames per scene]\n"); return 2; }
    gOut = fopen(argv[1], "wb"); gDir = argv[2]; const int n = argc > 3 ? atoi(argv[3]) : 150; if (!gOut || n < 2) return 2;
    const dim3 b(16, 12), g2(W / 16, H / 12), gg((GW + 15) / 16, (GH + 11) / 12); uchar4* img; gKeep = argc > 4;
    if (!gKeep) gBad += cudaMalloc(&gOne, W * H * sizeof(uchar4)) != cudaSuccess;
    else for (int k = 0; k < n * 3; k += kPerBlock) { uchar4* m = nullptr; if (cudaMalloc(&m, size_t(kPerBlock) * W * H * sizeof(uchar4)) != cudaSuccess) { fprintf(stderr, "no memory for frame %d\n", k); return 3; } gStore.push_back(m); }
    fprintf(stderr, "kept frames: %.2f GB\n", gStore.size() * double(kPerBlock) * W * H * sizeof(uchar4) / 1e9); const double t0 = now();
    for (int i = 0; i < n; ++i) { const float t = float(i) / n, a = 2.05f + 0.62f * t; img = place(); julia<<<g2, b>>>(img, 0.7885f * cosf(a), 0.7885f * sinf(a), 2.5f - 0.5f * t); frame(img, i == n / 2 ? "1_julia" : nullptr); }
    cudaDeviceSynchronize(); fprintf(stderr, "scene 1 done %.1f s\n", now() - t0);
    float2 *p, *q; cudaMalloc(&p, GW * GH * sizeof(float2)); cudaMalloc(&q, GW * GH * sizeof(float2)); std::vector<float2> h(GW * GH, make_float2(1, 0)); srand(26);
    for (int k = 0; k < 26; ++k) { const int cx = rand() % GW, cy = rand() % GH; for (int y = -4; y <= 4; ++y) for (int x = -4; x <= 4; ++x) if (x * x + y * y <= 16) h[(cy + y + GH) % GH * GW + (cx + x + GW) % GW] = make_float2(0.5f, 0.25f); }
    cudaMemcpy(p, h.data(), GW * GH * sizeof(float2), cudaMemcpyHostToDevice);
    for (int i = 0; i < n; ++i) { for (int k = 0; k < 6000 / n; ++k) { grayScott<<<gg, b>>>(p, q); std::swap(p, q); } img = place(); shade<<<g2, b>>>(p, img); frame(img, i == n - 1 ? "2_reaction" : nullptr); }
    cudaDeviceSynchronize(); fprintf(stderr, "scene 2 done %.1f s\n", now() - t0);
    const int stars = 320000; Star* s; int* sum; cudaMalloc(&s, stars * sizeof(Star)); cudaMalloc(&sum, W * H * 3 * sizeof(int));
    float3 c0 = make_float3(-0.62f, 0.f, 0.1f), c1 = make_float3(0.95f, 0.55f, -0.3f), w0 = make_float3(0.18f, -0.17f, 0.f), w1 = make_float3(-0.45f, 0.30f, 0.12f);
    w1.x = -0.62f; w1.y = -0.05f; const dim3 gs((stars + 255) / 256), gp((W * H + 255) / 256), gc((W * H * 3 + 255) / 256);
    born<<<gs, 256>>>(s, stars, c0, w0, c1, w1);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < 600 / n; ++k) { const float dt = 0.0075f; const float x = c1.x - c0.x, y = c1.y - c0.y, z = c1.z - c0.z, d = x * x + y * y + z * z + 0.02f, f = dt / (d * sqrtf(d));
            w0.x += 0.7f * x * f; w0.y += 0.7f * y * f; w0.z += 0.7f * z * f; w1.x -= x * f; w1.y -= y * f; w1.z -= z * f;
            c0.x += w0.x * dt; c0.y += w0.y * dt; c0.z += w0.z * dt; c1.x += w1.x * dt; c1.y += w1.y * dt; c1.z += w1.z * dt; drift<<<gs, 256>>>(s, stars, c0, c1, dt); }
        img = place(); clear<<<gc, 256>>>(sum); splat<<<gs, 256>>>(s, stars, sum, 0.5f * i / n); expose<<<gp, 256>>>(sum, img); frame(img, i == n * 3 / 5 ? "3_galaxies" : nullptr);
    }
    cudaDeviceSynchronize(); fprintf(stderr, "computed %.1f s\n", now() - t0); for (const Kept& k : gKept) write(k.at, k.still); fprintf(stderr, "written %.1f s\n", now() - t0);
    for (uchar4* m : gStore) gBad += cudaFree(m) != cudaSuccess;
    fclose(gOut); gBad += cudaGetLastError() != cudaSuccess; fprintf(stderr, "scene 3 done, bad=%d\n", gBad); return gBad != 0;
}
