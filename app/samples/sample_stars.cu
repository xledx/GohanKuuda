// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Two galaxies meet: every star is pulled by every other star, 8,192 x 8,192 pulls for each frame, on the GPU or on the CPU.
// While it runs, the newest frame and the measured speed are in live.raw in the folder it runs in; the last frame is picture.bmp.
// Arguments (all optional): seconds to run, then a number of frames to run without a pause between them (for tests).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>
#define N 8192
#define W 1280
#define H 720
#define SOFT 0.006f
#define STEP 0.01f
// The pull of all n stars on star i. x, y, z: place; w: mass
__global__ void pull(const float4* p, float4* v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; const float4 a = p[i]; float x = 0, y = 0, z = 0;
    for (int j = 0; j < n; ++j) {
        const float4 b = p[j]; const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        const float r = rsqrtf(dx * dx + dy * dy + dz * dz + SOFT), s = b.w * r * r * r;
        x += dx * s; y += dy * s; z += dz * s;
    }
    v[i].x += x * STEP; v[i].y += y * STEP; v[i].z += z * STEP;
}
__global__ void go(float4* p, const float4* v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    p[i].x += v[i].x * STEP; p[i].y += v[i].y * STEP; p[i].z += v[i].z * STEP;
}
// What the window reads: this header (256 bytes), then two pictures (blue, green, red, 255) that are written in turn
struct Live { char magic[8]; unsigned w, h, slot, stars; unsigned long long seq, pulls; double seconds, length, rate, busy; char pad[184]; };
static_assert(sizeof(Live) == 256, "header");
static volatile sig_atomic_t gEnd = 0;
static void onEnd(int) { gEnd = 1; }
static double clockNow() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static unsigned gSeed = 20261228u;
static float rnd() { gSeed = gSeed * 1664525u + 1013904223u; return float(gSeed >> 8) / 16777216.f; }
// A galaxy: a heavy centre, a wide faint cloud (a third of the stars, most of the weight) and a flat disk that turns, tilted by the angles a and b
static const float kCentre = 0.22f, kCloud = 0.55f, kDisk = 0.23f;
static bool faint(int i) { return i % (N / 2) % 3 == 1; }
static void galaxy(float4* p, float4* v, int n, float cx, float cy, float cz, float ux, float uy, float uz, float a, float b, float size) {
    int clouds = 0; for (int i = 0; i < n; ++i) clouds += faint(i);
    for (int i = 0; i < n; ++i) {
        const bool cloud = faint(i); const float t = 6.2831853f * rnd(), r = i ? size * (cloud ? 1.7f * powf(rnd(), 0.8f) : 0.08f + 0.92f * powf(rnd(), 0.62f)) : 0.f;
        const float disk = std::min(r / size, 1.f), wide = std::min(r / (1.7f * size), 1.f), inside = kCentre + kDisk * powf(disk, 1.6f) + kCloud * powf(wide, 1.25f);
        const float s = i ? sqrtf(inside * r * r / powf(r * r + SOFT, 1.5f)) : 0.f, up = 2.f * rnd() - 1.f, flat = sqrtf(1.f - up * up), t2 = 6.2831853f * rnd(), up2 = 2.f * rnd() - 1.f, flat2 = sqrtf(1.f - up2 * up2);
        const float q[2][3] = {{cloud ? r * flat * cosf(t) : r * cosf(t), cloud ? r * flat * sinf(t) : r * sinf(t), cloud ? r * up : i ? (rnd() - 0.5f) * 0.05f * size : 0.f},
                               {cloud ? 0.8f * s * flat2 * cosf(t2) : -s * sinf(t), cloud ? 0.8f * s * flat2 * sinf(t2) : s * cosf(t), cloud ? 0.8f * s * up2 : 0.f}}; float o[2][3];
        for (int k = 0; k < 2; ++k) {
            const float y = q[k][1] * cosf(a) - q[k][2] * sinf(a), z = q[k][1] * sinf(a) + q[k][2] * cosf(a);
            o[k][0] = q[k][0] * cosf(b) + z * sinf(b); o[k][1] = y; o[k][2] = z * cosf(b) - q[k][0] * sinf(b);
        }
        p[i] = make_float4(o[0][0] + cx, o[0][1] + cy, o[0][2] + cz, !i ? kCentre : cloud ? kCloud / clouds : kDisk / (n - 1 - clouds)); v[i] = make_float4(o[1][0] + ux, o[1][1] + uy, o[1][2] + uz, 0.f);
    }
}
static void two(float4* p, float4* v) {   // the two galaxies fall towards each other and pass close by
    gSeed = 20261228u; galaxy(p, v, N / 2, -1.65f, -0.35f, 0.f, 0.44f, -0.17f, 0.f, 0.30f, 0.25f, 1.0f); galaxy(p + N / 2, v + N / 2, N / 2, 1.65f, 0.35f, 0.f, -0.44f, 0.17f, 0.f, -0.70f, 0.50f, 0.85f);
}
struct Picture {
    std::vector<float> light = std::vector<float>(size_t(W) * H * 3); std::vector<unsigned char> out = std::vector<unsigned char>(size_t(W) * H * 4), tone = std::vector<unsigned char>(4096);
    std::vector<float> far;
    Picture() {
        for (int i = 0; i < 4096; ++i) tone[i] = (unsigned char)(255.f * powf(1.f - expf(-i / 512.f), 0.80f) + 0.5f);
        for (int i = 0; i < 700; ++i) { far.push_back(rnd() * (W - 2)); far.push_back(rnd() * (H - 2)); far.push_back(0.03f + 0.20f * powf(rnd(), 4.f)); }
    }
    void dot(float x, float y, int size, float power, const float* c) {
        const int ix = int(floorf(x)), iy = int(floorf(y)); if (ix < size || iy < size || ix >= W - size - 1 || iy >= H - size - 1) return;
        const float most = 1.f / (size * size + 0.5f);
        for (int v = -size; v <= size + 1; ++v) for (int u = -size; u <= size + 1; ++u) {
            const float dx = ix + u - x, dy = iy + v - y, k = 1.f - (dx * dx + dy * dy) * most; if (k <= 0.f) continue;
            const float g = k * k * k * power; float* o = &light[(size_t(iy + v) * W + ix + u) * 3]; o[0] += g * c[0]; o[1] += g * c[1]; o[2] += g * c[2];
        }
    }
    void draw(const float4* p, const float4* v, int frame) {
        for (float& f : light) f *= 0.82f;
        const float white[3] = {0.9f, 0.95f, 1.f}; for (size_t i = 0; i < far.size(); i += 3) dot(far[i], far[i + 1], 1, far[i + 2], white);
        const float turn = 0.35f + frame * 0.0035f, up = 0.62f + 0.18f * sinf(frame * 0.006f), ct = cosf(turn), st = sinf(turn), cu = cosf(up), su = sinf(up), eye = 3.9f + 1.6f / (1.f + frame * frame * 1.2e-5f);
        for (int i = 0; i < N; ++i) {
            const float x = p[i].x * ct - p[i].y * st, t = p[i].x * st + p[i].y * ct, y = t * su - p[i].z * cu, deep = eye + t * cu + p[i].z * su; if (deep < 0.4f) continue;
            const float k = 900.f / deep, sx = W * 0.5f + x * k, sy = H * 0.5f + y * k; const bool first = i < N / 2, core = i == 0 || i == N / 2;
            const float quick = std::min(sqrtf(v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z) * 0.60f, 1.f), near = std::min(eye / deep, 2.5f);
            const float c[3] = {first ? 1.f : 0.26f + 0.60f * quick, first ? 0.50f + 0.38f * quick : 0.54f + 0.34f * quick, first ? 0.16f + 0.62f * quick : 1.f};
            if (core) { dot(sx, sy, 26, 0.35f, c); dot(sx, sy, 9, 1.1f, white); } else dot(sx, sy, near > 1.5f ? 3 : 2, (faint(i) ? 0.05f : 0.27f) * near, c);
        }
        for (size_t i = 0, n = size_t(W) * H; i < n; ++i) for (int k = 0; k < 3; ++k) out[i * 4 + k] = tone[std::min(int(light[i * 3 + 2 - k] * 700.f), 4095)];
    }
};
int main(int argc, char** argv) {
    const double length = argc > 1 ? atof(argv[1]) : 30; const int fixed = argc > 2 ? atoi(argv[2]) : 0;
    std::vector<float4> p(N), v(N); two(p.data(), v.data());
    float4 *dp, *dv; if (cudaMalloc(&dp, N * sizeof(float4)) != cudaSuccess || cudaMalloc(&dv, N * sizeof(float4)) != cudaSuccess) { printf("alloc failed\n"); return 1; }
    cudaMemcpy(dp, p.data(), N * sizeof(float4), cudaMemcpyHostToDevice); cudaMemcpy(dv, v.data(), N * sizeof(float4), cudaMemcpyHostToDevice);
    static Picture picture; for (float& f : picture.light) f = 0; for (size_t i = 3; i < picture.out.size(); i += 4) picture.out[i] = 255;
    const int file = open("live.raw", O_RDWR | O_CREAT | O_TRUNC, 0600); Live live{}; memcpy(live.magic, "GKLIVE01", 8); live.w = W; live.h = H; live.stars = N; live.length = length;
    double start = clockNow(), busy = 0, partBusy = 0; int frame = 0, part = 0, bad = 0;
    for (; !gEnd && (fixed ? frame < fixed : clockNow() - start < length); ++frame) {
        const double t0 = clockNow();
        pull<<<N / 64, 64>>>(dp, dv, N); go<<<N / 64, 64>>>(dp, dv); cudaDeviceSynchronize();
        const double t1 = clockNow(); if (!frame) { start = t1; signal(SIGTERM, onEnd); signal(SIGINT, onEnd); }   // after the first kernel, when the runtime has set its own
        else { busy += t1 - t0; partBusy += t1 - t0; ++part; }   // the first frame also prepares the device
        cudaMemcpy(p.data(), dp, N * sizeof(float4), cudaMemcpyDeviceToHost); cudaMemcpy(v.data(), dv, N * sizeof(float4), cudaMemcpyDeviceToHost);
        if (cudaGetLastError() != cudaSuccess) { ++bad; break; }
        picture.draw(p.data(), v.data(), frame);
        if (part && (partBusy > 0.5 || part >= 15)) { live.rate = double(N) * N * part / partBusy; partBusy = 0; part = 0; }
        live.slot = frame & 1; live.seq = frame + 1; live.pulls = (unsigned long long)N * N * (frame + 1); live.seconds = clockNow() - start; live.busy = busy;
        if (file >= 0 && (pwrite(file, picture.out.data(), picture.out.size(), off_t(sizeof live + live.slot * picture.out.size())) != ssize_t(picture.out.size()) || pwrite(file, &live, sizeof live, 0) != ssize_t(sizeof live))) ++bad;
        const double rest = 1.0 / 30 - (clockNow() - t0); if (!fixed && rest > 0) usleep(useconds_t(rest * 1e6));
    }
    const double all = clockNow() - start; double x = 0, y = 0, z = 0; for (int i = 0; i < N; ++i) { x += double(p[i].w) * v[i].x; y += double(p[i].w) * v[i].y; z += double(p[i].w) * v[i].z; }
    double x0 = 0, y0 = 0, z0 = 0; { std::vector<float4> q(N), u(N); two(q.data(), u.data()); for (int i = 0; i < N; ++i) { x0 += double(q[i].w) * u[i].x; y0 += double(q[i].w) * u[i].y; z0 += double(q[i].w) * u[i].z; } }
    const double drift = std::sqrt((x - x0) * (x - x0) + (y - y0) * (y - y0) + (z - z0) * (z - z0)); cudaFree(dp); cudaFree(dv);   // the pulls between two stars cancel out, so the total must stay the same
    unsigned char head[54] = {'B', 'M'}; auto put = [&](int at, unsigned n) { for (int i = 0; i < 4; ++i) head[at + i] = (unsigned char)(n >> (8 * i)); }; const size_t size = picture.out.size();
    put(2, unsigned(54 + size)); put(10, 54); put(14, 40); put(18, W); put(22, unsigned(-H)); head[26] = 1; head[28] = 32; put(34, unsigned(size));
    FILE* f = fopen("picture.bmp", "wb"); if (!f || fwrite(head, 1, 54, f) != 54 || fwrite(picture.out.data(), 1, size, f) != size) ++bad; if (f && fclose(f)) ++bad;
    if (file >= 0) { close(file); unlink("live.raw"); }
    if (!std::isfinite(drift) || drift > 0.01) ++bad;
    printf("stars=%d\nframes=%d\nseconds=%.1f\npulls=%llu\npulls_per_second=%.0f\ndrift=%.6f\nbad=%d\n", N, frame, all, (unsigned long long)N * N * frame, busy > 0 ? double(N) * N * (frame - 1) / busy : 0, drift, bad);
    return bad ? 1 : 0;
}
