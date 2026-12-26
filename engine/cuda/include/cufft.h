// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim (w16): a small part of cuFFT, written for SSD2CUDA. Plans of 1, 2 or 3 dimensions and
// cufftPlanMany (with or without embedded layouts), C2C, R2C, C2R and their double versions Z2Z, D2Z, Z2D.
// Unnormalized, CUFFT_FORWARD = -1 as cuFFT. Any size: a power of two uses the radix-2 Stockham autosort FFT
// (no bit-reversal pass; Microsoft Research, "High Performance Discrete Fourier Transforms on Graphics
// Processors"), any other size Bluestein's chirp-z on a power-of-two Stockham FFT. The work runs on the host
// (s2c_hostlib.h) in double precision.
// w16b: a float transform whose sizes are all powers of two runs on the GPU instead (below, gpuExecute), in float.
#pragma once
#ifndef _CUFFT_H_
#define _CUFFT_H_
#define CUFFT_H_

#include "s2c_hostlib.h"
#include "library_types.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <mutex>
#include <utility>
#include <vector>

typedef enum cufftResult_t {
    CUFFT_SUCCESS = 0x0,
    CUFFT_INVALID_PLAN = 0x1,
    CUFFT_ALLOC_FAILED = 0x2,
    CUFFT_INVALID_TYPE = 0x3,
    CUFFT_INVALID_VALUE = 0x4,
    CUFFT_INTERNAL_ERROR = 0x5,
    CUFFT_EXEC_FAILED = 0x6,
    CUFFT_SETUP_FAILED = 0x7,
    CUFFT_INVALID_SIZE = 0x8,
    CUFFT_UNALIGNED_DATA = 0x9,
    CUFFT_INCOMPLETE_PARAMETER_LIST = 0xA,
    CUFFT_INVALID_DEVICE = 0xB,
    CUFFT_PARSE_ERROR = 0xC,
    CUFFT_NO_WORKSPACE = 0xD,
    CUFFT_NOT_IMPLEMENTED = 0xE,
    CUFFT_LICENSE_ERROR = 0x0F,
    CUFFT_NOT_SUPPORTED = 0x10,
    CUFFT_MISSING_DEPENDENCY = 0x11,
    CUFFT_NVRTC_FAILURE = 0x12,
    CUFFT_NVJITLINK_FAILURE = 0x13,
    CUFFT_NVSHMEM_FAILURE = 0x14
} cufftResult;
typedef enum cufftType_t {
    CUFFT_R2C = 0x2a, CUFFT_C2R = 0x2c, CUFFT_C2C = 0x29,
    CUFFT_D2Z = 0x6a, CUFFT_Z2D = 0x6c, CUFFT_Z2Z = 0x69
} cufftType;
#define CUFFT_FORWARD -1
#define CUFFT_INVERSE 1
typedef enum cufftCompatibility_t { CUFFT_COMPATIBILITY_FFTW_PADDING = 0x01 } cufftCompatibility;
#define CUFFT_COMPATIBILITY_DEFAULT CUFFT_COMPATIBILITY_FFTW_PADDING
#define CUFFT_VERSION 11300

typedef float cufftReal;
typedef double cufftDoubleReal;
typedef float2 cufftComplex;
typedef double2 cufftDoubleComplex;
typedef int cufftHandle;

namespace s2c_fft {
typedef std::complex<double> cd;

// Twiddles exp(-2 pi i k / n), k < n, kept per size.
inline const std::vector<cd>& roots(size_t n) {
    static std::mutex m;
    static std::map<size_t, std::vector<cd>> cache;
    std::lock_guard<std::mutex> g(m);
    std::vector<cd>& w = cache[n];
    if (w.empty()) {
        w.resize(n);
        for (size_t k = 0; k < n; ++k) {
            const double a = -2.0 * M_PI * double(k) / double(n);
            w[k] = cd(std::cos(a), std::sin(a));
        }
    }
    return w;
}
// Radix-2 Stockham autosort, n a power of two: each pass reads one buffer and writes the other in order.
// sign -1: forward (exp(-i...)), +1: inverse. Unnormalized.
inline void stockham(std::vector<cd>& a, std::vector<cd>& tmp, int sign) {
    const size_t n = a.size();
    if (n <= 1) return;
    const std::vector<cd>& w = roots(n);
    tmp.resize(n);
    cd* x = a.data();
    cd* y = tmp.data();
    for (size_t half = n / 2, s = 1; half >= 1; half /= 2, s *= 2) {   // s: size of the sorted sub-sequences
        for (size_t p = 0; p < half; ++p) {
            const cd wp = sign < 0 ? w[p * s] : std::conj(w[p * s]);
            for (size_t q = 0; q < s; ++q) {
                const cd u = x[q + s * (p + 0)];
                const cd v = x[q + s * (p + half)];
                y[q + s * (2 * p + 0)] = u + v;
                y[q + s * (2 * p + 1)] = (u - v) * wp;
            }
        }
        std::swap(x, y);
        if (half == 1) break;
    }
    if (x != a.data()) for (size_t i = 0; i < n; ++i) a[i] = x[i];
}
inline size_t pow2ceil(size_t n) { size_t m = 1; while (m < n) m <<= 1; return m; }
// Any length: Stockham for powers of two, Bluestein otherwise.
inline void fft(std::vector<cd>& a, int sign) {
    const size_t n = a.size();
    std::vector<cd> tmp;
    if (n <= 1) return;
    if ((n & (n - 1)) == 0) { stockham(a, tmp, sign); return; }
    const size_t m = pow2ceil(2 * n - 1);
    std::vector<cd> chirp(n), A(m, cd(0, 0)), B(m, cd(0, 0));
    for (size_t k = 0; k < n; ++k) {
        const double ang = double(sign) * M_PI * double((k * k) % (2 * n)) / double(n);   // exp(sign i pi k^2 / n)
        chirp[k] = cd(std::cos(ang), std::sin(ang));
    }
    for (size_t k = 0; k < n; ++k) A[k] = a[k] * chirp[k];
    B[0] = std::conj(chirp[0]);
    for (size_t k = 1; k < n; ++k) B[k] = B[m - k] = std::conj(chirp[k]);
    stockham(A, tmp, -1);
    stockham(B, tmp, -1);
    for (size_t i = 0; i < m; ++i) A[i] *= B[i];
    stockham(A, tmp, +1);
    const double inv = 1.0 / double(m);
    for (size_t k = 0; k < n; ++k) a[k] = A[k] * inv * chirp[k];
}

struct Plan {
    std::vector<long> n;                 // sizes, slowest first
    std::vector<long> inembed, onembed;  // empty: the default (packed) layout
    long istride = 1, idist = 0, ostride = 1, odist = 0;
    int batch = 1;
    cufftType type = CUFFT_C2C;
    cudaStream_t stream = 0;
    bool made = false;
    float2* gA = nullptr;   // w16b: GPU work buffers (full complex, ping-pong) and the half spectrum of a C2R
    float2* gB = nullptr;
    float2* gH = nullptr;
    size_t gFull = 0, gHalf = 0;
};
inline std::map<int, Plan>& plans() { static std::map<int, Plan> p; return p; }
inline std::mutex& plansLock() { static std::mutex m; return m; }
inline Plan* find(cufftHandle h) {
    std::lock_guard<std::mutex> g(plansLock());
    auto it = plans().find(h);
    return it == plans().end() || !it->second.made ? nullptr : &it->second;
}
inline long product(const std::vector<long>& v) { long p = 1; for (long x : v) p *= x; return p; }

// Offset of the element number `flat` of a dense array of shape `shape` (slowest first) in a layout whose
// dimensions are `embed` and stride `stride`.
inline long offset(long flat, const std::vector<long>& shape, const std::vector<long>& embed, long stride) {
    long off = 0, mult = 1;
    for (size_t d = shape.size(); d-- > 0;) {
        off += (flat % shape[d]) * mult;
        flat /= shape[d];
        mult *= embed[d];
    }
    return off * stride;
}
// One transform along dimension d of a dense row-major complex array of shape `shape`.
inline void alongDim(std::vector<cd>& data, const std::vector<long>& shape, size_t d, int sign) {
    long inner = 1, outer = 1;
    for (size_t k = d + 1; k < shape.size(); ++k) inner *= shape[k];
    for (size_t k = 0; k < d; ++k) outer *= shape[k];
    const long len = shape[d];
    std::vector<cd> line(static_cast<size_t>(len));
    for (long o = 0; o < outer; ++o)
        for (long i = 0; i < inner; ++i) {
            const long base = o * len * inner + i;
            for (long k = 0; k < len; ++k) line[size_t(k)] = data[size_t(base + k * inner)];
            fft(line, sign);
            for (long k = 0; k < len; ++k) data[size_t(base + k * inner)] = line[size_t(k)];
        }
}
// The transform itself. R = real element type, C = complex element type (float2 or double2).
template <class R, class C> inline void execute(const Plan& p, const void* in, void* out, int dir) {
    const bool r2c = p.type == CUFFT_R2C || p.type == CUFFT_D2Z;
    const bool c2r = p.type == CUFFT_C2R || p.type == CUFFT_Z2D;
    const std::vector<long>& n = p.n;
    std::vector<long> half = n;                    // the complex side of a real transform
    if (r2c || c2r) half.back() = n.back() / 2 + 1;
    const std::vector<long>& inShape = c2r ? half : n;
    const std::vector<long>& outShape = r2c ? half : n;
    // Default layouts: packed, except that an in-place real transform pads the real rows to 2*(n/2+1) values.
    const bool inPlace = in == out;
    std::vector<long> inEmb = p.inembed, outEmb = p.onembed;
    if (inEmb.empty()) { inEmb = inShape; if (inPlace && r2c) inEmb.back() = 2 * half.back(); }
    if (outEmb.empty()) { outEmb = outShape; if (inPlace && c2r) outEmb.back() = 2 * half.back(); }
    const long idist = p.idist ? p.idist : product(inEmb) * (p.inembed.empty() ? 1 : p.istride);
    const long odist = p.odist ? p.odist : product(outEmb) * (p.onembed.empty() ? 1 : p.ostride);
    const long istride = p.inembed.empty() ? 1 : p.istride, ostride = p.onembed.empty() ? 1 : p.ostride;
    const long nIn = product(inShape), nOut = product(outShape);
    // Read every batch first, so an in-place transform never overwrites what it has still to read.
    std::vector<std::vector<cd>> work(size_t(p.batch));
    for (int b = 0; b < p.batch; ++b) {
        std::vector<cd>& w = work[size_t(b)];
        w.assign(size_t(r2c ? nIn : (c2r ? product(half) : nIn)), cd(0, 0));
        for (long f = 0; f < nIn; ++f) {
            const long off = b * idist + offset(f, inShape, inEmb, istride);
            if (r2c) w[size_t(f)] = cd(double(static_cast<const R*>(in)[off]), 0.0);
            else { const C& v = static_cast<const C*>(in)[off]; w[size_t(f)] = cd(double(v.x), double(v.y)); }
        }
    }
    for (int b = 0; b < p.batch; ++b) {
        std::vector<cd>& w = work[size_t(b)];
        if (!r2c && !c2r) {
            for (size_t d = 0; d < n.size(); ++d) alongDim(w, n, d, dir);
        } else if (r2c) {
            for (size_t d = 0; d < n.size(); ++d) alongDim(w, n, d, -1);   // full complex transform of real data
            std::vector<cd> h(size_t(product(half)));
            for (long f = 0; f < product(half); ++f) h[size_t(f)] = w[size_t(offset(f, half, n, 1))];
            w.swap(h);
        } else {   // c2r: rebuild the full Hermitian spectrum, inverse transform, keep the real part
            std::vector<cd> full(size_t(product(n)));
            const size_t rank = n.size();
            long c[3];
            for (long f = 0; f < product(n); ++f) {
                long r = f;
                for (size_t d = rank; d-- > 0;) { c[d] = r % n[d]; r /= n[d]; }
                const bool direct = c[rank - 1] < half.back();
                long g = 0;
                for (size_t d = 0; d < rank; ++d) g = g * half[d] + (direct ? c[d] : (c[d] == 0 ? 0 : n[d] - c[d]));
                full[size_t(f)] = direct ? w[size_t(g)] : std::conj(w[size_t(g)]);
            }
            for (size_t d = 0; d < n.size(); ++d) alongDim(full, n, d, +1);
            w.swap(full);
        }
    }
    for (int b = 0; b < p.batch; ++b) {
        const std::vector<cd>& w = work[size_t(b)];
        for (long f = 0; f < nOut; ++f) {
            const long off = b * odist + offset(f, outShape, outEmb, ostride);
            if (c2r) static_cast<R*>(out)[off] = R(w[size_t(f)].real());
            else { C& v = static_cast<C*>(out)[off]; v.x = decltype(v.x)(w[size_t(f)].real()); v.y = decltype(v.y)(w[size_t(f)].imag()); }
        }
    }
}
inline cufftResult make(cufftHandle h, int rank, const int* n, const int* inembed, int istride, int idist, const int* onembed,
                        int ostride, int odist, cufftType type, int batch) {
    if (rank < 1 || rank > 3 || !n || batch < 1) return CUFFT_INVALID_SIZE;
    if (type != CUFFT_C2C && type != CUFFT_R2C && type != CUFFT_C2R && type != CUFFT_Z2Z && type != CUFFT_D2Z && type != CUFFT_Z2D)
        return CUFFT_INVALID_TYPE;
    std::lock_guard<std::mutex> g(plansLock());
    auto it = plans().find(h);
    if (it == plans().end()) return CUFFT_INVALID_PLAN;
    Plan& p = it->second;
    p.n.assign(n, n + rank);
    for (long x : p.n) if (x < 1) return CUFFT_INVALID_SIZE;
    p.inembed.clear(); p.onembed.clear();
    if (inembed && onembed) {   // cuFFT ignores both unless both are given
        p.inembed.assign(inembed, inembed + rank);
        p.onembed.assign(onembed, onembed + rank);
        p.istride = istride; p.idist = idist; p.ostride = ostride; p.odist = odist;
    } else {
        p.istride = p.ostride = 1; p.idist = p.odist = 0;
    }
    p.type = type;
    p.batch = batch;
    p.made = true;
    return CUFFT_SUCCESS;
}
inline cufftHandle newHandle() {
    std::lock_guard<std::mutex> g(plansLock());
    static int next = 1;
    const int h = next++;
    plans()[h] = Plan();
    return h;
}

// ---- w16b: the GPU version (float, every size a power of two) ----
// The Metal kernels below are registered as one more translated unit (s2c::Program) and launched with s2c::Launch on the
// plan's stream, so they queue after the work before them and are recorded while the stream is captured. One kernel launch
// is one radix-2 Stockham pass along one dimension (Microsoft Research, "High Performance Discrete Fourier Transforms on
// Graphics Processors"); gather and scatter kernels read and write the user's layout, and a C2R first rebuilds the full
// Hermitian spectrum. SSD2CUDA_CUFFT=host keeps every transform on the host.
inline const char* gpuSource() {
    return R"MSL(
#include <metal_stdlib>
using namespace metal;
// in -> work (dense, shape s0 x s1 x s2 per batch). The input element (b, c0, c1, c2) is at
// b*dist + ((c0*e1 + c1)*e2 + c2)*stride, counted in reals (isReal) or in complex values.
kernel void s2c_fft_gather(device const float* in [[buffer(0)]], device float2* work [[buffer(1)]],
                           constant uint& total [[buffer(2)]], constant uint& s1 [[buffer(3)]], constant uint& s2 [[buffer(4)]],
                           constant uint& e1 [[buffer(5)]], constant uint& e2 [[buffer(6)]], constant uint& stride [[buffer(7)]],
                           constant uint& dist [[buffer(8)]], constant uint& per [[buffer(9)]], constant uint& isReal [[buffer(10)]],
                           uint3 tid [[thread_position_in_threadgroup]], uint3 bid [[threadgroup_position_in_grid]],
                           uint3 bdim [[threads_per_threadgroup]]) {
    const uint f = bid.x * bdim.x + tid.x;
    if (f >= total) return;
    const uint b = f / per, r = f % per;
    const uint c2 = r % s2, c1 = (r / s2) % s1, c0 = r / (s2 * s1);
    const uint off = b * dist + ((c0 * e1 + c1) * e2 + c2) * stride;
    work[f] = isReal ? float2(in[off], 0.0f) : float2(in[2 * off], in[2 * off + 1]);
}
// work (dense, last dimension w2 per row) -> out: the element (b, c0, c1, c2) of the shape s0 x s1 x s2.
kernel void s2c_fft_scatter(device const float2* work [[buffer(0)]], device float* out [[buffer(1)]],
                            constant uint& total [[buffer(2)]], constant uint& s1 [[buffer(3)]], constant uint& s2 [[buffer(4)]],
                            constant uint& e1 [[buffer(5)]], constant uint& e2 [[buffer(6)]], constant uint& stride [[buffer(7)]],
                            constant uint& dist [[buffer(8)]], constant uint& per [[buffer(9)]], constant uint& isReal [[buffer(10)]],
                            constant uint& w2 [[buffer(11)]], constant uint& wper [[buffer(12)]],
                            uint3 tid [[thread_position_in_threadgroup]], uint3 bid [[threadgroup_position_in_grid]],
                            uint3 bdim [[threads_per_threadgroup]]) {
    const uint f = bid.x * bdim.x + tid.x;
    if (f >= total) return;
    const uint b = f / per, r = f % per;
    const uint c2 = r % s2, c1 = (r / s2) % s1, c0 = r / (s2 * s1);
    const float2 v = work[b * wper + (c0 * s1 + c1) * w2 + c2];
    const uint off = b * dist + ((c0 * e1 + c1) * e2 + c2) * stride;
    if (isReal) out[off] = v.x;
    else { out[2 * off] = v.x; out[2 * off + 1] = v.y; }
}
// half (s0 x s1 x h2 per batch) -> full (s0 x s1 x n2): X[c] = H[c] for c2 < h2, else conj(H[-c mod n]).
kernel void s2c_fft_hermitian(device const float2* half_ [[buffer(0)]], device float2* full [[buffer(1)]],
                              constant uint& total [[buffer(2)]], constant uint& s0 [[buffer(3)]], constant uint& s1 [[buffer(4)]],
                              constant uint& n2 [[buffer(5)]], constant uint& h2 [[buffer(6)]],
                              uint3 tid [[thread_position_in_threadgroup]], uint3 bid [[threadgroup_position_in_grid]],
                              uint3 bdim [[threads_per_threadgroup]]) {
    const uint f = bid.x * bdim.x + tid.x;
    if (f >= total) return;
    const uint per = s0 * s1 * n2, hper = s0 * s1 * h2;
    const uint b = f / per, r = f % per;
    const uint c2 = r % n2, c1 = (r / n2) % s1, c0 = r / (n2 * s1);
    if (c2 < h2) { full[f] = half_[b * hper + (c0 * s1 + c1) * h2 + c2]; return; }
    const uint d0 = c0 == 0 ? 0 : s0 - c0, d1 = c1 == 0 ? 0 : s1 - c1, d2 = n2 - c2;
    const float2 v = half_[b * hper + (d0 * s1 + d1) * h2 + d2];
    full[f] = float2(v.x, -v.y);
}
// One radix-2 Stockham pass along a dimension of length n whose elements are `inner` apart. s: the length of the
// sub-sequences already transformed. One thread per butterfly; total = number of lines * n / 2.
kernel void s2c_fft_pass(device const float2* x [[buffer(0)]], device float2* y [[buffer(1)]],
                         constant uint& total [[buffer(2)]], constant uint& n [[buffer(3)]], constant uint& s [[buffer(4)]],
                         constant uint& inner [[buffer(5)]], constant uint& inverse [[buffer(6)]],
                         uint3 tid [[thread_position_in_threadgroup]], uint3 bid [[threadgroup_position_in_grid]],
                         uint3 bdim [[threads_per_threadgroup]]) {
    const uint t = bid.x * bdim.x + tid.x;
    if (t >= total) return;
    const uint halfN = n / 2, line = t / halfN, j = t % halfN;
    const uint hs = halfN / s, p = j / s, q = j % s;   // hs: not `half`, a Metal type
    const uint base = (line / inner) * n * inner + (line % inner);
    const float2 u = x[base + (q + s * p) * inner];
    const float2 v = x[base + (q + s * (p + hs)) * inner];
    const float ang = (inverse ? 6.283185307179586f : -6.283185307179586f) * (float(p * s) / float(n));
    float c;
    const float sn = precise::sincos(ang, c);
    const float2 d = u - v;
    y[base + (q + s * (2 * p)) * inner] = u + v;
    y[base + (q + s * (2 * p + 1)) * inner] = float2(d.x * c - d.y * sn, d.x * sn + d.y * c);
}
)MSL";
}
// Registered during static initialization, like the program's own units: the runtime compiles every unit the first time
// it sets up Metal, which comes before the first transform.
inline s2c::Program gpuProgram(gpuSource(), "s2c_cufft_w16b.metal");
inline bool pow2(long n) { return n > 0 && (n & (n - 1)) == 0; }
inline bool gpuWanted() {
    const char* e = std::getenv("SSD2CUDA_CUFFT");
    if (e && std::string(e) == "host") return false;
    return !s2c::cpu::active();
}
// Launches one kernel over `total` threads: the pointers first, then the 32-bit values. False if this GPU could not
// build it (nothing was queued; the caller then does the whole transform on the host).
inline bool launch(const char* name, const char* sig, cudaStream_t st, unsigned total, std::initializer_list<const void*> ptrs,
                   std::initializer_list<unsigned> vals) {
    if (total == 0) return true;
    s2c::config(dim3((total + 255) / 256), dim3(256), 0, st);
    s2c::Launch l(name, sig, nullptr, nullptr);
    for (const void* q : ptrs) l.ptr(q);
    for (const unsigned& v : vals) l.val(&v, sizeof v);
    const bool clean = cudaPeekAtLastError() == cudaSuccess;
    l.cpuFallback();
    l.run();
    if (l.fallBackToCpu()) return false;
    if (clean && cudaPeekAtLastError() != cudaSuccess) {   // the launch failed (it said why): the host does the transform
        cudaGetLastError();
        return false;
    }
    return true;
}
static const char* const kSigGather = "device const float*, device float2*, constant uint&, constant uint&, constant uint&, constant uint&, "
                                      "constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3, uint3, uint3";
static const char* const kSigScatter = "device const float2*, device float*, constant uint&, constant uint&, constant uint&, constant uint&, "
                                       "constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3, uint3, uint3";
static const char* const kSigHermitian = "device const float2*, device float2*, constant uint&, constant uint&, constant uint&, "
                                         "constant uint&, constant uint&, uint3, uint3, uint3";
static const char* const kSigPass = "device const float2*, device float2*, constant uint&, constant uint&, constant uint&, constant uint&, "
                                    "constant uint&, uint3, uint3, uint3";

// The float transform on the GPU, or false when it is not for the GPU (then nothing was queued).
inline bool gpuExecute(Plan& p, const void* in, void* out, int dir) {
    const bool r2c = p.type == CUFFT_R2C, c2r = p.type == CUFFT_C2R;
    if (p.type != CUFFT_C2C && !r2c && !c2r) return false;
    for (long x : p.n) if (!pow2(x)) return false;
    const std::vector<long>& n = p.n;
    std::vector<long> half = n;
    if (r2c || c2r) half.back() = n.back() / 2 + 1;
    const std::vector<long>& inShape = c2r ? half : n;
    const std::vector<long>& outShape = r2c ? half : n;
    const bool inPlace = in == out;
    std::vector<long> inEmb = p.inembed, outEmb = p.onembed;
    if (inEmb.empty()) { inEmb = inShape; if (inPlace && r2c) inEmb.back() = 2 * half.back(); }
    if (outEmb.empty()) { outEmb = outShape; if (inPlace && c2r) outEmb.back() = 2 * half.back(); }
    const long idist = p.idist ? p.idist : product(inEmb) * (p.inembed.empty() ? 1 : p.istride);
    const long odist = p.odist ? p.odist : product(outEmb) * (p.onembed.empty() ? 1 : p.ostride);
    const long istride = p.inembed.empty() ? 1 : p.istride, ostride = p.onembed.empty() ? 1 : p.ostride;
    const long full = product(n) * p.batch, halfAll = product(half) * p.batch;
    if (full > 0x7fffffffL || idist * p.batch > 0x7fffffffL || odist * p.batch > 0x7fffffffL) return false;
    if (size_t(full) > p.gFull) {
        if (p.gA) cudaFree(p.gA);
        if (p.gB) cudaFree(p.gB);
        p.gA = p.gB = nullptr; p.gFull = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&p.gA), size_t(full) * sizeof(float2)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&p.gB), size_t(full) * sizeof(float2)) != cudaSuccess) return false;
        p.gFull = size_t(full);
    }
    if (c2r && size_t(halfAll) > p.gHalf) {
        if (p.gH) cudaFree(p.gH);
        p.gH = nullptr; p.gHalf = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&p.gH), size_t(halfAll) * sizeof(float2)) != cudaSuccess) return false;
        p.gHalf = size_t(halfAll);
    }
    // Three dimensions with leading 1s.
    auto pad = [](const std::vector<long>& v) { std::vector<unsigned> r(3, 1u); for (size_t k = 0; k < v.size(); ++k) r[3 - v.size() + k] = unsigned(v[k]); return r; };
    const std::vector<unsigned> N = pad(n), H = pad(half), IS = pad(inShape), OS = pad(outShape), IE = pad(inEmb), OE = pad(outEmb);
    const cudaStream_t st = p.stream;
    float2* cur = p.gA;
    float2* other = p.gB;
    // 1. the input into the dense work buffer (a C2R: into the half buffer, then the full Hermitian spectrum)
    const unsigned inPer = IS[0] * IS[1] * IS[2];
    if (!launch("s2c_fft_gather", kSigGather, st, unsigned(inPer * p.batch), {in, c2r ? p.gH : cur},
                {unsigned(inPer * p.batch), IS[1], IS[2], IE[1], IE[2], unsigned(istride), unsigned(idist), inPer, r2c ? 1u : 0u}))
        return false;
    if (c2r && !launch("s2c_fft_hermitian", kSigHermitian, st, unsigned(full), {p.gH, cur}, {unsigned(full), N[0], N[1], N[2], H[2]}))
        return false;
    // 2. the passes, dimension by dimension
    const unsigned inverse = (c2r || (!r2c && dir == CUFFT_INVERSE)) ? 1u : 0u;
    for (size_t d = 0; d < 3; ++d) {
        const unsigned len = N[d];
        if (len < 2) continue;
        unsigned inner = 1;
        for (size_t k = d + 1; k < 3; ++k) inner *= N[k];
        const unsigned butterflies = unsigned(full / 2);
        for (unsigned s = 1; s < len; s *= 2) {
            if (!launch("s2c_fft_pass", kSigPass, st, butterflies, {cur, other}, {butterflies, len, s, inner, inverse})) return false;
            std::swap(cur, other);
        }
    }
    // 3. the result into the user's layout (an R2C keeps the first n/2+1 values of each last-dimension row)
    const unsigned outPer = OS[0] * OS[1] * OS[2];
    if (!launch("s2c_fft_scatter", kSigScatter, st, unsigned(outPer * p.batch), {cur, out},
                {unsigned(outPer * p.batch), OS[1], OS[2], OE[1], OE[2], unsigned(ostride), unsigned(odist), outPer, c2r ? 1u : 0u,
                 N[2], N[0] * N[1] * N[2]}))
        return false;
    return true;
}
template <class R, class C> inline cufftResult exec(cufftHandle h, const void* in, void* out, int dir, bool real, bool dbl, int want) {
    Plan* p = find(h);
    if (!p) return CUFFT_INVALID_PLAN;
    if (int(p->type) != want) return CUFFT_INVALID_TYPE;
    if (!in || !out) return CUFFT_INVALID_VALUE;
    if (!real && dir != CUFFT_FORWARD && dir != CUFFT_INVERSE) return CUFFT_INVALID_VALUE;
    static const bool trace = std::getenv("SSD2CUDA_CUFFT_TRACE") != nullptr;   // w16b: say where each transform ran
    if (!dbl && gpuWanted() && gpuExecute(*p, in, out, dir)) {   // w16b
        if (trace) std::fprintf(stderr, "s2c cufft: plan %d on the GPU\n", h);
        return CUFFT_SUCCESS;
    }
    if (trace) std::fprintf(stderr, "s2c cufft: plan %d on the host\n", h);
    const Plan copy = *p;
    s2c_hostlib::run(copy.stream, [=] { execute<R, C>(copy, in, out, dir); });
    return CUFFT_SUCCESS;
}
}  // namespace s2c_fft

inline cufftResult cufftCreate(cufftHandle* plan) {
    if (!plan) return CUFFT_INVALID_VALUE;
    *plan = s2c_fft::newHandle();
    return CUFFT_SUCCESS;
}
inline cufftResult cufftDestroy(cufftHandle plan) {
    cudaDeviceSynchronize();
    std::lock_guard<std::mutex> g(s2c_fft::plansLock());
    auto it = s2c_fft::plans().find(plan);
    if (it == s2c_fft::plans().end()) return CUFFT_INVALID_PLAN;
    if (it->second.gA) cudaFree(it->second.gA);
    if (it->second.gB) cudaFree(it->second.gB);
    if (it->second.gH) cudaFree(it->second.gH);
    s2c_fft::plans().erase(it);
    return CUFFT_SUCCESS;
}
inline cufftResult cufftMakePlanMany(cufftHandle plan, int rank, int* n, int* inembed, int istride, int idist, int* onembed,
                                     int ostride, int odist, cufftType type, int batch, size_t* workSize) {
    if (workSize) *workSize = 0;
    return s2c_fft::make(plan, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch);
}
inline cufftResult cufftMakePlan1d(cufftHandle plan, int nx, cufftType type, int batch, size_t* workSize) {
    return cufftMakePlanMany(plan, 1, &nx, nullptr, 1, 0, nullptr, 1, 0, type, batch, workSize);
}
inline cufftResult cufftMakePlan2d(cufftHandle plan, int nx, int ny, cufftType type, size_t* workSize) {
    int n[2] = {nx, ny};
    return cufftMakePlanMany(plan, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}
inline cufftResult cufftMakePlan3d(cufftHandle plan, int nx, int ny, int nz, cufftType type, size_t* workSize) {
    int n[3] = {nx, ny, nz};
    return cufftMakePlanMany(plan, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}
inline cufftResult cufftPlanMany(cufftHandle* plan, int rank, int* n, int* inembed, int istride, int idist, int* onembed,
                                 int ostride, int odist, cufftType type, int batch) {
    if (!plan) return CUFFT_INVALID_VALUE;
    *plan = s2c_fft::newHandle();
    cufftResult r = cufftMakePlanMany(*plan, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch, nullptr);
    if (r != CUFFT_SUCCESS) cufftDestroy(*plan);
    return r;
}
inline cufftResult cufftPlan1d(cufftHandle* plan, int nx, cufftType type, int batch) {
    return cufftPlanMany(plan, 1, &nx, nullptr, 1, 0, nullptr, 1, 0, type, batch);
}
inline cufftResult cufftPlan2d(cufftHandle* plan, int nx, int ny, cufftType type) {
    int n[2] = {nx, ny};
    return cufftPlanMany(plan, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1);
}
inline cufftResult cufftPlan3d(cufftHandle* plan, int nx, int ny, int nz, cufftType type) {
    int n[3] = {nx, ny, nz};
    return cufftPlanMany(plan, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1);
}
inline cufftResult cufftEstimate1d(int, cufftType, int, size_t* ws) { if (ws) *ws = 0; return CUFFT_SUCCESS; }
inline cufftResult cufftEstimate2d(int, int, cufftType, size_t* ws) { if (ws) *ws = 0; return CUFFT_SUCCESS; }
inline cufftResult cufftEstimate3d(int, int, int, cufftType, size_t* ws) { if (ws) *ws = 0; return CUFFT_SUCCESS; }
inline cufftResult cufftGetSize(cufftHandle, size_t* ws) { if (ws) *ws = 0; return CUFFT_SUCCESS; }
inline cufftResult cufftSetAutoAllocation(cufftHandle, int) { return CUFFT_SUCCESS; }
inline cufftResult cufftSetWorkArea(cufftHandle, void*) { return CUFFT_SUCCESS; }
inline cufftResult cufftSetCompatibilityMode(cufftHandle, cufftCompatibility) { return CUFFT_SUCCESS; }
inline cufftResult cufftGetVersion(int* v) { if (v) *v = CUFFT_VERSION; return CUFFT_SUCCESS; }
inline cufftResult cufftGetProperty(libraryPropertyType t, int* v) {
    if (!v) return CUFFT_INVALID_VALUE;
    *v = t == MAJOR_VERSION ? 11 : t == MINOR_VERSION ? 3 : 0;
    return CUFFT_SUCCESS;
}
inline cufftResult cufftSetStream(cufftHandle plan, cudaStream_t s) {
    std::lock_guard<std::mutex> g(s2c_fft::plansLock());
    auto it = s2c_fft::plans().find(plan);
    if (it == s2c_fft::plans().end()) return CUFFT_INVALID_PLAN;
    it->second.stream = s;
    return CUFFT_SUCCESS;
}
inline cufftResult cufftExecC2C(cufftHandle plan, cufftComplex* in, cufftComplex* out, int dir) {
    return s2c_fft::exec<float, float2>(plan, in, out, dir, false, false, CUFFT_C2C);
}
inline cufftResult cufftExecR2C(cufftHandle plan, cufftReal* in, cufftComplex* out) {
    return s2c_fft::exec<float, float2>(plan, in, out, CUFFT_FORWARD, true, false, CUFFT_R2C);
}
inline cufftResult cufftExecC2R(cufftHandle plan, cufftComplex* in, cufftReal* out) {
    return s2c_fft::exec<float, float2>(plan, in, out, CUFFT_INVERSE, true, false, CUFFT_C2R);
}
inline cufftResult cufftExecZ2Z(cufftHandle plan, cufftDoubleComplex* in, cufftDoubleComplex* out, int dir) {
    return s2c_fft::exec<double, double2>(plan, in, out, dir, false, true, CUFFT_Z2Z);
}
inline cufftResult cufftExecD2Z(cufftHandle plan, cufftDoubleReal* in, cufftDoubleComplex* out) {
    return s2c_fft::exec<double, double2>(plan, in, out, CUFFT_FORWARD, true, true, CUFFT_D2Z);
}
inline cufftResult cufftExecZ2D(cufftHandle plan, cufftDoubleComplex* in, cufftDoubleReal* out) {
    return s2c_fft::exec<double, double2>(plan, in, out, CUFFT_INVERSE, true, true, CUFFT_Z2D);
}
#endif  // _CUFFT_H_
