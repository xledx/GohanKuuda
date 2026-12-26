// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim (w16): a small part of cuBLAS (v2 API), written for SSD2CUDA. Column-major, as cuBLAS.
// Level 1: axpy, dot, scal, copy, swap, nrm2, asum, amax/amin (S, D). Level 2: gemv (S, D).
// Level 3: gemm (S, D). Set/GetVector, Set/GetMatrix. The work runs on the host (s2c_hostlib.h): results are
// computed in double and are close to, but not bit-identical with, NVIDIA's cuBLAS.
// w16c: in GPU mode the single-precision calls run as Metal kernels instead (s2c_blas below), in float.
#pragma once
#ifndef CUBLAS_API_H_
#define CUBLAS_API_H_
#define CUBLAS_V2_H_

#include "s2c_hostlib.h"
#include "library_types.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

typedef enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_MAPPING_ERROR = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15,
    CUBLAS_STATUS_LICENSE_ERROR = 16
} cublasStatus_t;
typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 } cublasOperation_t;
typedef enum { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 } cublasPointerMode_t;
typedef enum { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1, CUBLAS_FILL_MODE_FULL = 2 } cublasFillMode_t;
typedef enum { CUBLAS_DIAG_NON_UNIT = 0, CUBLAS_DIAG_UNIT = 1 } cublasDiagType_t;
typedef enum { CUBLAS_SIDE_LEFT = 0, CUBLAS_SIDE_RIGHT = 1 } cublasSideMode_t;
typedef enum { CUBLAS_ATOMICS_NOT_ALLOWED = 0, CUBLAS_ATOMICS_ALLOWED = 1 } cublasAtomicsMode_t;
typedef enum { CUBLAS_DEFAULT_MATH = 0, CUBLAS_TENSOR_OP_MATH = 1, CUBLAS_PEDANTIC_MATH = 2,
               CUBLAS_TF32_TENSOR_OP_MATH = 3 } cublasMath_t;

struct cublasContext {
    cudaStream_t stream = 0;
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
    cublasMath_t math = CUBLAS_DEFAULT_MATH;
    float* scratch = nullptr;   // w16c: GPU scratch: [0, 256) partial sums, [256, 1280) results for host pointers
    unsigned slot = 0;
};
typedef struct cublasContext* cublasHandle_t;

inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
    if (!h) return CUBLAS_STATUS_INVALID_VALUE;
    *h = new cublasContext();
    return CUBLAS_STATUS_SUCCESS;
}
#define cublasCreate_v2 cublasCreate
inline cublasStatus_t cublasDestroy(cublasHandle_t h) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    cudaDeviceSynchronize();
    if (h->scratch) cudaFree(h->scratch);
    delete h;
    return CUBLAS_STATUS_SUCCESS;
}
#define cublasDestroy_v2 cublasDestroy
inline cublasStatus_t cublasGetVersion(cublasHandle_t, int* v) { if (v) *v = 120800; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGetProperty(libraryPropertyType t, int* v) {
    if (!v) return CUBLAS_STATUS_INVALID_VALUE;
    *v = t == MAJOR_VERSION ? 12 : t == MINOR_VERSION ? 8 : 0;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t s) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    h->stream = s;
    return CUBLAS_STATUS_SUCCESS;
}
#define cublasSetStream_v2 cublasSetStream
inline cublasStatus_t cublasGetStream(cublasHandle_t h, cudaStream_t* s) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (s) *s = h->stream;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t m) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    h->mode = m;
    return CUBLAS_STATUS_SUCCESS;
}
#define cublasSetPointerMode_v2 cublasSetPointerMode
inline cublasStatus_t cublasGetPointerMode(cublasHandle_t h, cublasPointerMode_t* m) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (m) *m = h->mode;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetMathMode(cublasHandle_t h, cublasMath_t m) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    h->math = m;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetMathMode(cublasHandle_t h, cublasMath_t* m) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (m) *m = h->math;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetAtomicsMode(cublasHandle_t h, cublasAtomicsMode_t) {
    return h ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_INITIALIZED;
}
inline const char* cublasGetStatusName(cublasStatus_t s) {
    switch (s) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        default: return "CUBLAS_STATUS_INTERNAL_ERROR";
    }
}
inline const char* cublasGetStatusString(cublasStatus_t s) { return cublasGetStatusName(s); }

namespace s2c_blas {
// A scalar argument: a host pointer is read now (cuBLAS reads it before the call returns), a device pointer
// when the work runs.
template <class T> struct Scalar {
    T value;
    const T* ptr;
    T get() const { return ptr ? *ptr : value; }
};
template <class T> inline Scalar<T> scalar(cublasHandle_t h, const T* p) {
    if (h->mode == CUBLAS_POINTER_MODE_HOST) return Scalar<T>{*p, nullptr};
    return Scalar<T>{T(0), p};
}
// Element i of a vector with increment inc (a negative increment walks it backwards, as BLAS does).
inline long idx(long i, long n, long inc) { return inc >= 0 ? i * inc : (n - 1 - i) * (-inc); }
template <class T> inline void put(cublasHandle_t h, T* result, T v) {
    *result = v;   // a host pointer (host mode) or a device pointer (device mode): both are host-visible here
    (void)h;
}
}  // namespace s2c_blas


// ---- w16c: the GPU versions of the single-precision calls ----
// Metal kernels registered as one more unit and launched on the handle's stream (s2c_hostlib.h). A scalar comes as a
// value (host pointer mode, read at the call) or through a pointer read by the kernel (device pointer mode). Sums (dot,
// nrm2, asum) are reduced in two steps, per threadgroup then over the groups, in float. Double precision stays on the
// host (these GPUs have no double). SSD2CUDA_CUBLAS=host keeps everything on the host.
namespace s2c_blas {
inline const char* gpuSource() {
    return R"MSL(
#include <metal_stdlib>
using namespace metal;
inline long s2c_bidx(uint i, uint n, int inc) { return inc >= 0 ? long(i) * long(inc) : long(n - 1 - i) * long(-inc); }
#define S2C_GID (bid.x * bdim.x + tid.x)
#define S2C_IDS uint3 tid [[thread_position_in_threadgroup]], uint3 bid [[threadgroup_position_in_grid]], \
                uint3 bdim [[threads_per_threadgroup]], uint3 gdim [[threadgroups_per_grid]]
kernel void s2c_blas_axpy(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const float* aP [[buffer(2)]],
                          constant float& aV [[buffer(3)]], constant uint& useP [[buffer(4)]], constant uint& n [[buffer(5)]],
                          constant int& incx [[buffer(6)]], constant int& incy [[buffer(7)]], S2C_IDS) {
    const uint i = S2C_GID;
    if (i >= n) return;
    const float a = useP ? aP[0] : aV;
    y[s2c_bidx(i, n, incy)] += a * x[s2c_bidx(i, n, incx)];
}
kernel void s2c_blas_scal(device float* x [[buffer(0)]], device const float* aP [[buffer(1)]], constant float& aV [[buffer(2)]],
                          constant uint& useP [[buffer(3)]], constant uint& n [[buffer(4)]], constant int& incx [[buffer(5)]], S2C_IDS) {
    const uint i = S2C_GID;
    if (i >= n) return;
    const float a = useP ? aP[0] : aV;
    x[long(i) * long(incx)] *= a;
}
kernel void s2c_blas_copy(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                          constant int& incx [[buffer(3)]], constant int& incy [[buffer(4)]], S2C_IDS) {
    const uint i = S2C_GID;
    if (i >= n) return;
    y[s2c_bidx(i, n, incy)] = x[s2c_bidx(i, n, incx)];
}
// mode 0: sum x*y, 1: sum x*x, 2: sum |x|. One partial sum per threadgroup (256 threads).
kernel void s2c_blas_reduce_part(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]], device float* part [[buffer(2)]],
                                 constant uint& n [[buffer(3)]], constant int& incx [[buffer(4)]], constant int& incy [[buffer(5)]],
                                 constant uint& mode [[buffer(6)]], S2C_IDS) {
    threadgroup float sh[256];
    float s = 0.0f;
    for (uint i = S2C_GID; i < n; i += bdim.x * gdim.x) {
        const float a = x[s2c_bidx(i, n, incx)];
        s += mode == 0 ? a * y[s2c_bidx(i, n, incy)] : (mode == 1 ? a * a : fabs(a));
    }
    sh[tid.x] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = bdim.x / 2; w > 0; w /= 2) {
        if (tid.x < w) sh[tid.x] += sh[tid.x + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid.x == 0) part[bid.x] = sh[0];
}
kernel void s2c_blas_reduce_final(device const float* part [[buffer(0)]], device float* out [[buffer(1)]], constant uint& groups [[buffer(2)]],
                                  constant uint& root [[buffer(3)]], S2C_IDS) {
    threadgroup float sh[256];
    float s = 0.0f;
    for (uint i = tid.x; i < groups; i += bdim.x) s += part[i];
    sh[tid.x] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint w = bdim.x / 2; w > 0; w /= 2) {
        if (tid.x < w) sh[tid.x] += sh[tid.x + w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid.x == 0) out[0] = root ? sqrt(sh[0]) : sh[0];
}
// y = alpha * op(A) * x + beta * y, column-major A (lda), one thread per element of y.
kernel void s2c_blas_gemv(device const float* A [[buffer(0)]], device const float* x [[buffer(1)]], device float* y [[buffer(2)]],
                          device const float* aP [[buffer(3)]], device const float* bP [[buffer(4)]], constant float& aV [[buffer(5)]],
                          constant float& bV [[buffer(6)]], constant uint& useP [[buffer(7)]], constant uint& trans [[buffer(8)]],
                          constant uint& m [[buffer(9)]], constant uint& n [[buffer(10)]], constant uint& lda [[buffer(11)]],
                          constant int& incx [[buffer(12)]], constant int& incy [[buffer(13)]], S2C_IDS) {
    const uint i = S2C_GID;
    const uint ylen = trans ? n : m, xlen = trans ? m : n;
    if (i >= ylen) return;
    const float a = useP ? aP[0] : aV, b = useP ? bP[0] : bV;
    float s = 0.0f;
    for (uint j = 0; j < xlen; ++j)
        s += (trans ? A[j + ulong(i) * lda] : A[i + ulong(j) * lda]) * x[s2c_bidx(j, xlen, incx)];
    device float& yi = y[s2c_bidx(i, ylen, incy)];
    yi = a * s + (b == 0.0f ? 0.0f : b * yi);
}
// C = alpha * op(A) * op(B) + beta * C, column-major, one thread per element of C.
kernel void s2c_blas_gemm(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]],
                          device const float* aP [[buffer(3)]], device const float* bP [[buffer(4)]], constant float& aV [[buffer(5)]],
                          constant float& bV [[buffer(6)]], constant uint& useP [[buffer(7)]], constant uint& ta [[buffer(8)]],
                          constant uint& tb [[buffer(9)]], constant uint& m [[buffer(10)]], constant uint& n [[buffer(11)]],
                          constant uint& k [[buffer(12)]], constant uint& lda [[buffer(13)]], constant uint& ldb [[buffer(14)]],
                          constant uint& ldc [[buffer(15)]], S2C_IDS) {
    const uint f = S2C_GID;
    if (f >= m * n) return;
    const uint i = f % m, j = f / m;
    const float a = useP ? aP[0] : aV, b = useP ? bP[0] : bV;
    float s = 0.0f;
    for (uint p = 0; p < k; ++p)
        s += (ta ? A[p + ulong(i) * lda] : A[i + ulong(p) * lda]) * (tb ? B[j + ulong(p) * ldb] : B[p + ulong(j) * ldb]);
    device float& c = C[i + ulong(j) * ldc];
    c = a * s + (b == 0.0f ? 0.0f : b * c);
}
)MSL";
}
inline s2c::Program gpuProgram(gpuSource(), "s2c_cublas_w16c.metal");
static const char* const kSig = "(see cublas_v2.h)";   // only template kernels use the signature
inline bool gpu(cublasHandle_t h) {
    if (!s2c_hostlib::gpuOn("SSD2CUDA_CUBLAS")) return false;
    if (!h->scratch && cudaMalloc(reinterpret_cast<void**>(&h->scratch), 1280 * sizeof(float)) != cudaSuccess) {
        h->scratch = nullptr;
        return false;
    }
    return true;
}
// A float scalar for a kernel: (pointer, value, use the pointer).
struct GS { const void* p; float v; unsigned useP; };
inline GS gs(cublasHandle_t h, const float* x) {
    if (h->mode == CUBLAS_POINTER_MODE_HOST) return GS{h->scratch, *x, 0u};
    return GS{x, 0.0f, 1u};
}
inline bool trace() { static const bool t = std::getenv("SSD2CUDA_CUBLAS_TRACE") != nullptr; return t; }
inline void said(const char* what, bool onGpu) { if (trace()) std::fprintf(stderr, "s2c cublas: %s on the %s\n", what, onGpu ? "GPU" : "host"); }
// A sum (mode 0 dot, 1 squares, 2 magnitudes) into `result`: written by the kernel (device pointer mode) or copied to the
// host pointer once the stream gets there.
inline bool reduce(cublasHandle_t h, int n, const float* x, int incx, const float* y, int incy, unsigned mode, bool root, float* result) {
    using s2c_hostlib::launch; using s2c_hostlib::word;
    if (n < 0) n = 0;
    const unsigned groups = unsigned(n) == 0 ? 1u : (unsigned(n) + 255u) / 256u < 64u ? (unsigned(n) + 255u) / 256u : 64u;
    float* part = h->scratch;
    const bool hostOut = h->mode == CUBLAS_POINTER_MODE_HOST;
    float* out = hostOut ? h->scratch + 256 + (h->slot++ % 1024u) : result;
    if (!launch("s2c_blas_reduce_part", kSig, h->stream, groups * 256u, {x, y, part}, {word(unsigned(n)), word(incx), word(incy), word(mode)}))
        return false;
    if (!launch("s2c_blas_reduce_final", kSig, h->stream, 256u, {part, out}, {word(groups), word(root ? 1u : 0u)})) return false;
    if (hostOut) s2c_hostlib::after(h->stream, [=] { *result = *out; });
    return true;
}
}  // namespace s2c_blas

#define S2C_BLAS_CHECK(h, n) \
    if (!(h)) return CUBLAS_STATUS_NOT_INITIALIZED; \
    if ((n) < 0) return CUBLAS_STATUS_INVALID_VALUE;

// ---- Level 1 ----
template <class T> inline cublasStatus_t __s2c_axpy(cublasHandle_t h, int n, const T* alpha, const T* x, int incx, T* y, int incy) {
    S2C_BLAS_CHECK(h, n);
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    auto a = s2c_blas::scalar(h, alpha);
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (s2c_blas::gpu(h)) {
            const s2c_blas::GS g = s2c_blas::gs(h, alpha);
            if (s2c_hostlib::launch("s2c_blas_axpy", s2c_blas::kSig, h->stream, unsigned(n), {x, y, g.p},
                                    {s2c_hostlib::word(g.v), g.useP, unsigned(n), s2c_hostlib::word(incx), s2c_hostlib::word(incy)})) {
                s2c_blas::said("axpy", true);
                return CUBLAS_STATUS_SUCCESS;
            }
        }
        s2c_blas::said("axpy", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        const T av = a.get();
        for (long i = 0; i < n; ++i) y[s2c_blas::idx(i, n, incy)] += av * x[s2c_blas::idx(i, n, incx)];
    });
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> inline cublasStatus_t __s2c_dot(cublasHandle_t h, int n, const T* x, int incx, const T* y, int incy, T* result) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (s2c_blas::gpu(h) && s2c_blas::reduce(h, n, x, incx, y, incy, 0u, false, result)) { s2c_blas::said("dot", true); return CUBLAS_STATUS_SUCCESS; }
        s2c_blas::said("dot", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        double s = 0;
        for (long i = 0; i < n; ++i) s += double(x[s2c_blas::idx(i, n, incx)]) * double(y[s2c_blas::idx(i, n, incy)]);
        s2c_blas::put(h, result, T(n > 0 ? s : 0));
    });
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> inline cublasStatus_t __s2c_scal(cublasHandle_t h, int n, const T* alpha, T* x, int incx) {
    S2C_BLAS_CHECK(h, n);
    if (n == 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
    auto a = s2c_blas::scalar(h, alpha);
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (s2c_blas::gpu(h)) {
            const s2c_blas::GS g = s2c_blas::gs(h, alpha);
            if (s2c_hostlib::launch("s2c_blas_scal", s2c_blas::kSig, h->stream, unsigned(n), {x, g.p},
                                    {s2c_hostlib::word(g.v), g.useP, unsigned(n), s2c_hostlib::word(incx)})) {
                s2c_blas::said("scal", true);
                return CUBLAS_STATUS_SUCCESS;
            }
        }
        s2c_blas::said("scal", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        const T av = a.get();
        for (long i = 0; i < n; ++i) x[i * incx] *= av;
    });
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> inline cublasStatus_t __s2c_copy(cublasHandle_t h, int n, const T* x, int incx, T* y, int incy) {
    S2C_BLAS_CHECK(h, n);
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (s2c_blas::gpu(h) && s2c_hostlib::launch("s2c_blas_copy", s2c_blas::kSig, h->stream, unsigned(n), {x, y},
                                                    {unsigned(n), s2c_hostlib::word(incx), s2c_hostlib::word(incy)})) {
            s2c_blas::said("copy", true);
            return CUBLAS_STATUS_SUCCESS;
        }
        s2c_blas::said("copy", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        for (long i = 0; i < n; ++i) y[s2c_blas::idx(i, n, incy)] = x[s2c_blas::idx(i, n, incx)];
    });
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> inline cublasStatus_t __s2c_swap(cublasHandle_t h, int n, T* x, int incx, T* y, int incy) {
    S2C_BLAS_CHECK(h, n);
    if (n == 0) return CUBLAS_STATUS_SUCCESS;
    s2c_hostlib::run(h->stream, [=] {
        for (long i = 0; i < n; ++i) {
            T& a = x[s2c_blas::idx(i, n, incx)];
            T& b = y[s2c_blas::idx(i, n, incy)];
            T t = a; a = b; b = t;
        }
    });
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> inline cublasStatus_t __s2c_nrm2(cublasHandle_t h, int n, const T* x, int incx, T* result) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (incx > 0 && s2c_blas::gpu(h) && s2c_blas::reduce(h, n, x, incx, x, incx, 1u, true, result)) { s2c_blas::said("nrm2", true); return CUBLAS_STATUS_SUCCESS; }
        s2c_blas::said("nrm2", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        double s = 0;
        if (incx > 0) for (long i = 0; i < n; ++i) { double v = x[i * incx]; s += v * v; }
        s2c_blas::put(h, result, T(std::sqrt(s)));
    });
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> inline cublasStatus_t __s2c_asum(cublasHandle_t h, int n, const T* x, int incx, T* result) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (incx > 0 && s2c_blas::gpu(h) && s2c_blas::reduce(h, n, x, incx, x, incx, 2u, false, result)) { s2c_blas::said("asum", true); return CUBLAS_STATUS_SUCCESS; }
        s2c_blas::said("asum", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        double s = 0;
        if (incx > 0) for (long i = 0; i < n; ++i) s += std::fabs(double(x[i * incx]));
        s2c_blas::put(h, result, T(s));
    });
    return CUBLAS_STATUS_SUCCESS;
}
// The 1-based index of the first element of largest (max) or smallest (!max) magnitude; 0 when n <= 0.
template <class T> inline cublasStatus_t __s2c_iamx(cublasHandle_t h, int n, const T* x, int incx, int* result, bool max) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!result) return CUBLAS_STATUS_INVALID_VALUE;
    s2c_hostlib::run(h->stream, [=] {
        int best = 0;
        if (n > 0 && incx > 0) {
            double bv = std::fabs(double(x[0]));
            best = 1;
            for (long i = 1; i < n; ++i) {
                double v = std::fabs(double(x[i * incx]));
                if (max ? v > bv : v < bv) { bv = v; best = int(i + 1); }
            }
        }
        *result = best;
    });
    return CUBLAS_STATUS_SUCCESS;
}

// ---- Level 2 and 3 (column-major) ----
template <class T> inline cublasStatus_t __s2c_gemv(cublasHandle_t h, cublasOperation_t trans, int m, int n, const T* alpha,
                                                    const T* A, int lda, const T* x, int incx, const T* beta, T* y, int incy) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || lda < (m > 1 ? m : 1) || incx == 0 || incy == 0) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    auto a = s2c_blas::scalar(h, alpha);
    auto b = s2c_blas::scalar(h, beta);
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (s2c_blas::gpu(h)) {
            const s2c_blas::GS ga = s2c_blas::gs(h, alpha), gb = s2c_blas::gs(h, beta);
            const unsigned ylen = unsigned(trans != CUBLAS_OP_N ? n : m);
            if (s2c_hostlib::launch("s2c_blas_gemv", s2c_blas::kSig, h->stream, ylen, {A, x, y, ga.p, gb.p},
                                    {s2c_hostlib::word(ga.v), s2c_hostlib::word(gb.v), ga.useP, trans != CUBLAS_OP_N ? 1u : 0u,
                                     unsigned(m), unsigned(n), unsigned(lda), s2c_hostlib::word(incx), s2c_hostlib::word(incy)})) {
                s2c_blas::said("gemv", true);
                return CUBLAS_STATUS_SUCCESS;
            }
        }
        s2c_blas::said("gemv", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        const T av = a.get(), bv = b.get();
        const bool t = trans != CUBLAS_OP_N;
        const long ylen = t ? n : m, xlen = t ? m : n;
        for (long i = 0; i < ylen; ++i) {
            double s = 0;
            for (long j = 0; j < xlen; ++j) {
                const double aij = t ? A[j + i * long(lda)] : A[i + j * long(lda)];
                s += aij * double(x[s2c_blas::idx(j, xlen, incx)]);
            }
            T& yi = y[s2c_blas::idx(i, ylen, incy)];
            yi = T(double(av) * s + (bv == T(0) ? 0.0 : double(bv) * double(yi)));
        }
    });
    return CUBLAS_STATUS_SUCCESS;
}
template <class T> inline cublasStatus_t __s2c_gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                                                    const T* alpha, const T* A, int lda, const T* B, int ldb, const T* beta, T* C, int ldc) {
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (m < 0 || n < 0 || k < 0 || ldc < (m > 1 ? m : 1)) return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
    auto a = s2c_blas::scalar(h, alpha);
    auto b = s2c_blas::scalar(h, beta);
    if constexpr (std::is_same<T, float>::value) {   // w16c
        if (s2c_blas::gpu(h) && (unsigned long long)m * (unsigned long long)n < 0xffffffffull) {
            const s2c_blas::GS ga = s2c_blas::gs(h, alpha), gb = s2c_blas::gs(h, beta);
            if (s2c_hostlib::launch("s2c_blas_gemm", s2c_blas::kSig, h->stream, unsigned(m) * unsigned(n), {A, B, C, ga.p, gb.p},
                                    {s2c_hostlib::word(ga.v), s2c_hostlib::word(gb.v), ga.useP, ta != CUBLAS_OP_N ? 1u : 0u,
                                     tb != CUBLAS_OP_N ? 1u : 0u, unsigned(m), unsigned(n), unsigned(k), unsigned(lda), unsigned(ldb),
                                     unsigned(ldc)})) {
                s2c_blas::said("gemm", true);
                return CUBLAS_STATUS_SUCCESS;
            }
        }
        s2c_blas::said("gemm", false);
    }
    s2c_hostlib::run(h->stream, [=] {
        const T av = a.get(), bv = b.get();
        const bool tA = ta != CUBLAS_OP_N, tB = tb != CUBLAS_OP_N;
        for (long j = 0; j < n; ++j)
            for (long i = 0; i < m; ++i) {
                double s = 0;
                for (long p = 0; p < k; ++p) {
                    const double aip = tA ? A[p + i * long(lda)] : A[i + p * long(lda)];
                    const double bpj = tB ? B[j + p * long(ldb)] : B[p + j * long(ldb)];
                    s += aip * bpj;
                }
                T& c = C[i + j * long(ldc)];
                c = T(double(av) * s + (bv == T(0) ? 0.0 : double(bv) * double(c)));
            }
    });
    return CUBLAS_STATUS_SUCCESS;
}

#define S2C_BLAS_PAIR(P, T) \
inline cublasStatus_t cublas##P##axpy(cublasHandle_t h, int n, const T* a, const T* x, int ix, T* y, int iy) { return __s2c_axpy<T>(h, n, a, x, ix, y, iy); } \
inline cublasStatus_t cublas##P##dot(cublasHandle_t h, int n, const T* x, int ix, const T* y, int iy, T* r) { return __s2c_dot<T>(h, n, x, ix, y, iy, r); } \
inline cublasStatus_t cublas##P##scal(cublasHandle_t h, int n, const T* a, T* x, int ix) { return __s2c_scal<T>(h, n, a, x, ix); } \
inline cublasStatus_t cublas##P##copy(cublasHandle_t h, int n, const T* x, int ix, T* y, int iy) { return __s2c_copy<T>(h, n, x, ix, y, iy); } \
inline cublasStatus_t cublas##P##swap(cublasHandle_t h, int n, T* x, int ix, T* y, int iy) { return __s2c_swap<T>(h, n, x, ix, y, iy); } \
inline cublasStatus_t cublas##P##nrm2(cublasHandle_t h, int n, const T* x, int ix, T* r) { return __s2c_nrm2<T>(h, n, x, ix, r); } \
inline cublasStatus_t cublas##P##asum(cublasHandle_t h, int n, const T* x, int ix, T* r) { return __s2c_asum<T>(h, n, x, ix, r); } \
inline cublasStatus_t cublasI##P##amax(cublasHandle_t h, int n, const T* x, int ix, int* r) { return __s2c_iamx<T>(h, n, x, ix, r, true); } \
inline cublasStatus_t cublasI##P##amin(cublasHandle_t h, int n, const T* x, int ix, int* r) { return __s2c_iamx<T>(h, n, x, ix, r, false); } \
inline cublasStatus_t cublas##P##gemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const T* a, const T* A, int lda, const T* x, int ix, \
                                      const T* b, T* y, int iy) { return __s2c_gemv<T>(h, t, m, n, a, A, lda, x, ix, b, y, iy); } \
inline cublasStatus_t cublas##P##gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const T* a, \
                                      const T* A, int lda, const T* B, int ldb, const T* b, T* C, int ldc) { \
    return __s2c_gemm<T>(h, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc); }
S2C_BLAS_PAIR(S, float)
S2C_BLAS_PAIR(D, double)
#undef S2C_BLAS_PAIR
#define cublasSaxpy_v2 cublasSaxpy
#define cublasDaxpy_v2 cublasDaxpy
#define cublasSdot_v2 cublasSdot
#define cublasDdot_v2 cublasDdot
#define cublasSscal_v2 cublasSscal
#define cublasDscal_v2 cublasDscal
#define cublasScopy_v2 cublasScopy
#define cublasDcopy_v2 cublasDcopy
#define cublasSnrm2_v2 cublasSnrm2
#define cublasDnrm2_v2 cublasDnrm2
#define cublasSgemv_v2 cublasSgemv
#define cublasDgemv_v2 cublasDgemv
#define cublasSgemm_v2 cublasSgemm
#define cublasDgemm_v2 cublasDgemm

// ---- moving data (all memory is visible to both sides here) ----
inline cublasStatus_t cublasSetVector(int n, int elemSize, const void* x, int incx, void* y, int incy) {
    if (n < 0 || elemSize <= 0 || incx <= 0 || incy <= 0) return CUBLAS_STATUS_INVALID_VALUE;
    cudaDeviceSynchronize();
    for (long i = 0; i < n; ++i)
        std::memcpy(static_cast<char*>(y) + i * incy * long(elemSize), static_cast<const char*>(x) + i * incx * long(elemSize), elemSize);
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetVector(int n, int elemSize, const void* x, int incx, void* y, int incy) {
    return cublasSetVector(n, elemSize, x, incx, y, incy);
}
inline cublasStatus_t cublasSetMatrix(int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb) {
    if (rows < 0 || cols < 0 || elemSize <= 0 || lda < rows || ldb < rows) return CUBLAS_STATUS_INVALID_VALUE;
    cudaDeviceSynchronize();
    for (long j = 0; j < cols; ++j)
        std::memcpy(static_cast<char*>(B) + j * ldb * long(elemSize), static_cast<const char*>(A) + j * lda * long(elemSize),
                    size_t(rows) * elemSize);
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetMatrix(int rows, int cols, int elemSize, const void* A, int lda, void* B, int ldb) {
    return cublasSetMatrix(rows, cols, elemSize, A, lda, B, ldb);
}
inline cublasStatus_t cublasSetVectorAsync(int n, int e, const void* x, int ix, void* y, int iy, cudaStream_t) {
    return cublasSetVector(n, e, x, ix, y, iy);
}
inline cublasStatus_t cublasGetVectorAsync(int n, int e, const void* x, int ix, void* y, int iy, cudaStream_t) {
    return cublasGetVector(n, e, x, ix, y, iy);
}
inline cublasStatus_t cublasSetMatrixAsync(int r, int c, int e, const void* A, int lda, void* B, int ldb, cudaStream_t) {
    return cublasSetMatrix(r, c, e, A, lda, B, ldb);
}
inline cublasStatus_t cublasGetMatrixAsync(int r, int c, int e, const void* A, int lda, void* B, int ldb, cudaStream_t) {
    return cublasGetMatrix(r, c, e, A, lda, B, ldb);
}
#undef S2C_BLAS_CHECK
#endif  // CUBLAS_API_H_
