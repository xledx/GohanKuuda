// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA CPU mode: kernels compiled as ordinary C++ and run on the CPU's cores (s2c_cpu.cpp), for
// computers without a Metal GPU or with SSD2CUDA_DEVICE=cpu. s2cc puts each kernel's body, unchanged
// apart from __shared__, into a lambda that the launcher calls once per CUDA thread. This header gives
// that code what nvcc would: CUDA's device functions (atomics, intrinsics) on the CPU. The built-in
// variables (threadIdx, ...) are macros from s2c_cpu_begin.h, defined only around device code.

#pragma once

#include "s2c_runtime.h"
#include "s2c_mathfn.h"   // w31fn

#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <ctime>
#include <thread>
#include <type_traits>

// MinGW (Windows) leaves these out in strict C++ mode (-std=c++17) unless _USE_MATH_DEFINES is set.
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440
#endif

namespace s2c {
namespace cpu {

constexpr size_t kFiberStack = 256 * 1024;  // reserved stack per fiber-backed CUDA thread

/// The CUDA thread that the current OS thread is running.
struct Thread {
    uint3 threadIdx, blockIdx;
    dim3 blockDim, gridDim;
};
extern thread_local Thread* t;
/// the last error of the CUDA thread running now (device-side cudaGetLastError and friends; in CUDA
/// each thread has its own), or null outside a kernel. One slot per thread of the block, whatever the mode (fibers,
/// plain loops, or a split body looping over the lanes), found from t->threadIdx.
int* deviceLastError();

bool active();      // run kernels on the CPU (s2c_runtime.cpp decides)
int workerCount();  // OS threads that run blocks (SSD2CUDA_CPU_THREADS, default: all cores)

/// How the CUDA threads of a block run.
enum Mode {
    Plain = 0,      // the kernel never waits: its threads simply run one after another
    Fibers = 1,     // it calls __syncthreads() (or a warp function): each thread gets its own stack (a fiber)
    PerBlock = 2,   // s2cc split it at its __syncthreads() (設計_CPUバリア分割.md): `body` runs once per
                    // block and loops over the block's threads between barriers itself
};

/// Runs `body(arg)` once per CUDA thread (once per block for PerBlock) of the launch configured by
/// s2c::config(). Like CUDA, it returns at once (launches run in order on another thread) and frees
/// `arg` with `destroy` afterwards; synchronizing (cudaDeviceSynchronize, cudaMemcpy, ...) waits for them.
void run(const char* kernel, int mode, void (*body)(void*), void* arg, void (*destroy)(void*), bool mayUseDeviceHeap);
/// Whether kernels that s2cc split at their barriers run that way (SSD2CUDA_CPU_SPLIT=0 runs them on
/// fibers instead, to compare the two).
bool splitEnabled();
/// A launch of a kernel that has no CPU version (s2cc -cpu-only): reports cudaErrorNotSupported.
void unavailable(const char* kernel);
/// A GPU-mode launch of a kernel that uses something this GPU cannot do (s2cc left it out of the Metal code
/// and says why): reports cudaErrorNotSupported. With SSD2CUDA_DEVICE=cpu the kernel runs on the CPU instead.
void unavailableOnGpu(const char* kernel, const char* reason);
/// w15j: GPU mode: run the CPU version of a kernel the GPU cannot run instead (s2c_runtime.cpp); false keeps the error.
bool runOnCpuInstead(const char* kernel, const char* reason);
/// a launch of a kernel that neither this GPU nor the CPU versions can run (s2cc says why):
/// reports cudaErrorNotSupported in both modes and does not point to SSD2CUDA_DEVICE=cpu.
void unavailableAnywhere(const char* kernel, const char* reason);
/// Reject a nested launch before capture/enqueue can acquire a lock held by the waiting host.
void rejectDeviceLaunch(const char* kernel);
/// Queues host work behind the launches (cudaMemcpyAsync and cudaMemsetAsync while kernels are queued).
void runInQueue(const char* what, void (*fn)(void*), void* arg, void (*destroy)(void*), int device = 0);   // device: w31gy, whose queue

/// Every CUDA thread gets its own copy of the kernel's arguments (the lambda's captures), as in CUDA.
/// A launch into a capturing stream is recorded in its graph instead (s2c_graph.h).
template <class F> void launch(const char* kernel, int mode, F f, bool mayUseDeviceHeap) {
    // A launch from device code (t is set) is the parent grid's child: run() keeps it until the parent is done.
    if (!t && ::s2c::captureLaunch(kernel, [kernel, mode, f, mayUseDeviceHeap]() { launch(kernel, mode, f, mayUseDeviceHeap); })) return;
    run(kernel, mode, [](void* p) {
        F copy = *static_cast<F*>(p);
        copy();
    }, new F(f), [](void* p) { delete static_cast<F*>(p); }, mayUseDeviceHeap);
}
/// A kernel that s2cc split at its barriers: `split` runs once per block, `fibers` (the unchanged body)
/// once per thread. Each block gets its own copy of the arguments; s2cc splits only kernels that never
/// change them.
template <class F, class G> void launchSplit(const char* kernel, F split, G fibers, bool mayUseDeviceHeap) {
    if (splitEnabled()) launch(kernel, PerBlock, split, mayUseDeviceHeap);
    else launch(kernel, Fibers, fibers, mayUseDeviceHeap);
}

void syncthreads();
int syncthreads(int predicate, int op);   // 0 count, 1 and, 2 or
/// Lets the block's other threads run before this one goes on: for spin waits on another thread of the
/// block (cuda::barrier, cuda::pipeline). The caller checks its condition again afterwards.
void yield();
/// grid.sync(): waits until every thread of the grid comes here. The grid's blocks must all be running,
/// so it needs at most workerCount() blocks (cudaLaunchCooperativeKernel checks this).
void gridSync();

/// A warp-level meeting point: waits until the lanes of this thread's warp that are still running have
/// all come here or are waiting elsewhere, and returns the mask of the lanes that came (the "active"
/// lanes). Each brings `size` bytes of `value`; afterwards values[l] points at lane l's (valid until the
/// warp's next meeting but one).
unsigned warpExchange(const void* value, size_t size, const void** values);
void syncWarp(unsigned mask);
unsigned maskedWarpExchange(unsigned mask, const void* value, size_t size, const void** values);

inline unsigned laneId() {
    return ((t->threadIdx.z * t->blockDim.y + t->threadIdx.y) * t->blockDim.x + t->threadIdx.x) % 32;
}

/// The value of lane `src`: the caller's own if `src` is outside its `width`-lane segment (as in CUDA), and
/// T() if that lane did not come (undefined in CUDA; SSD2CUDA chooses 0 here and in GPU mode, because the
/// cuda-samples reduction kernels need it).
template <class T> T shuffle(T v, int src, int width, bool inSegment, unsigned participation = 0, bool masked = false) {
    static_assert(sizeof(T) <= 64, "SSD2CUDA CPU mode: warp shuffles carry at most 64 bytes");
    const void* values[32];
    unsigned mask = masked ? maskedWarpExchange(participation, &v, sizeof v, values) : warpExchange(&v, sizeof v, values);
    if (!inSegment || src < 0 || src > 31) return v;
    if (!((mask >> src) & 1u)) return T();
    T r;
    std::memcpy(&r, values[src], sizeof r);
    return r;
}
inline unsigned ballot(bool p, unsigned* active = nullptr, unsigned participation = 0, bool masked = false) {
    const void* values[32];
    unsigned char mine = p;
    unsigned mask = masked ? maskedWarpExchange(participation, &mine, 1, values) : warpExchange(&mine, 1, values);
    unsigned r = 0;
    if (active) *active = mask;
    for (int l = 0; l < 32; ++l)
        if (((mask >> l) & 1u) && *static_cast<const unsigned char*>(values[l])) r |= 1u << l;
    return r;
}
void* dynamicShared();   // the block's extern __shared__ memory
/// Kernels split at their barriers (PerBlock) name the running thread for the device functions they call.
inline void setThreadIdx(Thread* th, uint3 i) { th->threadIdx = i; }
void assertFail(const char* expression, const char* file, int line);

// Used by s2c_cpu.cpp, implemented in s2c_runtime.cpp.
bool takeConfig(dim3* grid, dim3* block, size_t* sharedMem);
bool takeCooperative();   // the pending configuration came from cudaLaunchCooperativeKernel (read before takeConfig)
void error(cudaError_t e, const char* message);
void setSticky(cudaError_t e);
bool noteLaunch(const char* kernel, bool mayUseDeviceHeap);
void markDeviceHeapUseAtLaunch();
int takeDevice();   // w31gy: the device of the pending configuration, or -1 when its stream belongs to another one (read before takeConfig)
void* enqueued(const char* kernel, int device);   // a launch was queued: returns its record, for finished()
void finished(void* record);          // ...and has run

}  // namespace cpu
}  // namespace s2c

// MARK: - CUDA device functions on the CPU

inline void __syncthreads() { s2c::cpu::syncthreads(); }
inline int __syncthreads_count(int p) { return s2c::cpu::syncthreads(p, 0); }
inline int __syncthreads_and(int p) { return s2c::cpu::syncthreads(p, 1); }
inline int __syncthreads_or(int p) { return s2c::cpu::syncthreads(p, 2); }
inline void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline void __threadfence_block() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline void __threadfence_system() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
[[noreturn]] inline void __trap() { std::abort(); }
// w14: clock() and clock64() in device code tick at the clockRate the CPU device reports (1 GHz): one tick a nanosecond.
namespace s2c { namespace cpu {
inline long long deviceClock() {
    return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} }
inline long long clock64() { return ::s2c::cpu::deviceClock(); }
inline void __nanosleep(unsigned ns) { std::this_thread::sleep_for(std::chrono::nanoseconds(ns)); }

// Masked intrinsics wait for named, non-exited lanes at the same exchange.
// Deprecated unmasked intrinsics keep the active-lane meeting behavior.
template <class T> inline T __shfl_sync(unsigned mask, T v, int src, int width = 32) {
    int lane = int(s2c::cpu::laneId()), base = lane & ~(width - 1);
    return s2c::cpu::shuffle(v, base + (src & (width - 1)), width, true, mask, true);
}
template <class T> inline T __shfl_up_sync(unsigned mask, T v, unsigned d, int width = 32) {
    int lane = int(s2c::cpu::laneId());
    return s2c::cpu::shuffle(v, lane - int(d), width, (lane & (width - 1)) >= int(d), mask, true);
}
template <class T> inline T __shfl_down_sync(unsigned mask, T v, unsigned d, int width = 32) {
    int lane = int(s2c::cpu::laneId());
    return s2c::cpu::shuffle(v, lane + int(d), width, (lane & (width - 1)) + int(d) < width, mask, true);
}
template <class T> inline T __shfl_xor_sync(unsigned mask, T v, int m, int width = 32) {
    int lane = int(s2c::cpu::laneId()), src = lane ^ m;
    return s2c::cpu::shuffle(v, src, width, (src & ~(width - 1)) == (lane & ~(width - 1)), mask, true);
}
template <class T> inline T __shfl(T v, int src, int width = 32) {
    int lane = int(s2c::cpu::laneId()), base = lane & ~(width - 1);
    return s2c::cpu::shuffle(v, base + (src & (width - 1)), width, true);
}
template <class T> inline T __shfl_up(T v, unsigned d, int width = 32) {
    int lane = int(s2c::cpu::laneId());
    return s2c::cpu::shuffle(v, lane - int(d), width, (lane & (width - 1)) >= int(d));
}
template <class T> inline T __shfl_down(T v, unsigned d, int width = 32) {
    int lane = int(s2c::cpu::laneId());
    return s2c::cpu::shuffle(v, lane + int(d), width, (lane & (width - 1)) + int(d) < width);
}
template <class T> inline T __shfl_xor(T v, int m, int width = 32) {
    int lane = int(s2c::cpu::laneId()), src = lane ^ m;
    return s2c::cpu::shuffle(v, src, width, (src & ~(width - 1)) == (lane & ~(width - 1)));
}
inline unsigned __ballot_sync(unsigned mask, int p) { return s2c::cpu::ballot(p != 0, nullptr, mask, true) & mask; }
inline unsigned __ballot(int p) { return s2c::cpu::ballot(p != 0); }
inline int __any_sync(unsigned mask, int p) { return (s2c::cpu::ballot(p != 0, nullptr, mask, true) & mask) != 0; }
inline int __all_sync(unsigned mask, int p) {
    unsigned active;
    const unsigned yes = s2c::cpu::ballot(p != 0, &active, mask, true);
    return (yes & mask) == (active & mask);
}
inline int __any(int p) { return s2c::cpu::ballot(p != 0) != 0; }
inline int __all(int p) {
    unsigned active;
    unsigned yes = s2c::cpu::ballot(p != 0, &active);
    return yes == active;
}
inline unsigned __activemask() {
    const void* values[32];
    return s2c::cpu::warpExchange(nullptr, 0, values);
}
inline void __syncwarp(unsigned mask = 0xffffffffu) { s2c::cpu::syncWarp(mask); }

// Warp match and reduction collectives are available in CPU mode. The common
// exchange waits for every named live lane and gives each caller a stable copy.
template <class T> inline unsigned __match_any_sync(unsigned mask, T value) {
    static_assert(std::is_same_v<T, int> || std::is_same_v<T, unsigned> ||
                  std::is_same_v<T, long> || std::is_same_v<T, unsigned long> ||
                  std::is_same_v<T, long long> || std::is_same_v<T, unsigned long long> ||
                  std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "SSD2CUDA CPU mode: unsupported warp match value type");
    const void* values[32];
    const unsigned active = s2c::cpu::maskedWarpExchange(mask, &value, sizeof value, values);
    unsigned matches = 0;
    for (unsigned lane = 0; lane < 32; ++lane)
        if ((active & (1u << lane)) && std::memcmp(values[lane], &value, sizeof value) == 0)
            matches |= 1u << lane;
    return matches;
}
template <class T> inline unsigned __match_all_sync(unsigned mask, T value, int* pred) {
    static_assert(std::is_same_v<T, int> || std::is_same_v<T, unsigned> ||
                  std::is_same_v<T, long> || std::is_same_v<T, unsigned long> ||
                  std::is_same_v<T, long long> || std::is_same_v<T, unsigned long long> ||
                  std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "SSD2CUDA CPU mode: unsupported warp match value type");
    const void* values[32];
    const unsigned active = s2c::cpu::maskedWarpExchange(mask, &value, sizeof value, values);
    bool same = active != 0;
    for (unsigned lane = 0; lane < 32; ++lane)
        if ((active & (1u << lane)) && std::memcmp(values[lane], &value, sizeof value) != 0)
            same = false;
    if (pred) *pred = same ? 1 : 0;
    return same ? mask : 0u;
}

template <class T, class Op> inline T __s2c_reduce_sync(unsigned mask, T value, Op op) {
    static_assert(std::is_same_v<T, int> || std::is_same_v<T, unsigned>,
                  "SSD2CUDA CPU mode: warp reduce accepts int or unsigned");
    const void* values[32];
    const unsigned active = s2c::cpu::maskedWarpExchange(mask, &value, sizeof value, values);
    T result = value;
    bool first = true;
    for (unsigned lane = 0; lane < 32; ++lane) {
        if (!(active & (1u << lane))) continue;
        T v;
        std::memcpy(&v, values[lane], sizeof v);
        result = first ? v : op(result, v);
        first = false;
    }
    return result;
}
template <class T> inline T __reduce_add_sync(unsigned mask, T value) {
    return __s2c_reduce_sync(mask, value, [](T a, T b) {
        return T(unsigned(a) + unsigned(b));
    });
}
template <class T> inline T __reduce_min_sync(unsigned mask, T value) {
    return __s2c_reduce_sync(mask, value, [](T a, T b) { return a < b ? a : b; });
}
template <class T> inline T __reduce_max_sync(unsigned mask, T value) {
    return __s2c_reduce_sync(mask, value, [](T a, T b) { return a > b ? a : b; });
}
inline unsigned __reduce_and_sync(unsigned mask, unsigned value) {
    return __s2c_reduce_sync(mask, value, [](unsigned a, unsigned b) { return a & b; });
}
inline unsigned __reduce_or_sync(unsigned mask, unsigned value) {
    return __s2c_reduce_sync(mask, value, [](unsigned a, unsigned b) { return a | b; });
}
inline unsigned __reduce_xor_sync(unsigned mask, unsigned value) {
    return __s2c_reduce_sync(mask, value, [](unsigned a, unsigned b) { return a ^ b; });
}

// Atomics: blocks run in parallel on several cores, so these are real atomic operations.
#define S2C_CPU_ATOMIC_INT(T)                                                                                  \
    inline T atomicAdd(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }                       \
    inline T atomicSub(T* p, T v) { return __atomic_fetch_sub(p, v, __ATOMIC_SEQ_CST); }                       \
    inline T atomicExch(T* p, T v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }                     \
    inline T atomicAnd(T* p, T v) { return __atomic_fetch_and(p, v, __ATOMIC_SEQ_CST); }                       \
    inline T atomicOr(T* p, T v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }                         \
    inline T atomicXor(T* p, T v) { return __atomic_fetch_xor(p, v, __ATOMIC_SEQ_CST); }                       \
    inline T atomicCAS(T* p, T expected, T desired) {                                                          \
        __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);         \
        return expected;                                                                                       \
    }                                                                                                          \
    inline T atomicMin(T* p, T v) {                                                                            \
        T old = __atomic_load_n(p, __ATOMIC_SEQ_CST);                                                          \
        while (v < old && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {} \
        return old;                                                                                            \
    }                                                                                                          \
    inline T atomicMax(T* p, T v) {                                                                            \
        T old = __atomic_load_n(p, __ATOMIC_SEQ_CST);                                                          \
        while (v > old && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {} \
        return old;                                                                                            \
    }
S2C_CPU_ATOMIC_INT(int)
S2C_CPU_ATOMIC_INT(unsigned int)
S2C_CPU_ATOMIC_INT(unsigned long long)
S2C_CPU_ATOMIC_INT(long long)
#undef S2C_CPU_ATOMIC_INT

inline unsigned short atomicCAS(unsigned short* p, unsigned short expected, unsigned short desired) {
    __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return expected;
}
inline unsigned int atomicInc(unsigned int* p, unsigned int limit) {
    unsigned int old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (!__atomic_compare_exchange_n(p, &old, old >= limit ? 0u : old + 1, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
    return old;
}
inline unsigned int atomicDec(unsigned int* p, unsigned int limit) {
    unsigned int old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (!__atomic_compare_exchange_n(p, &old, (old == 0 || old > limit) ? limit : old - 1, true, __ATOMIC_SEQ_CST,
                                        __ATOMIC_SEQ_CST)) {}
    return old;
}

template <class F, class U> inline F s2cAtomicFloat(F* p, F v, int op) {   // 0 add, 1 exch, 2 min, 3 max
    U* q = reinterpret_cast<U*>(p);
    U old = __atomic_load_n(q, __ATOMIC_SEQ_CST), next;
    for (;;) {
        F o, n;
        std::memcpy(&o, &old, sizeof o);
        n = op == 0 ? o + v : op == 1 ? v : op == 2 ? (v < o ? v : o) : (v > o ? v : o);
        std::memcpy(&next, &n, sizeof n);
        if (__atomic_compare_exchange_n(q, &old, next, true, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) return o;
    }
}
inline float atomicAdd(float* p, float v) { return s2cAtomicFloat<float, uint32_t>(p, v, 0); }
inline double atomicAdd(double* p, double v) { return s2cAtomicFloat<double, uint64_t>(p, v, 0); }
inline float atomicExch(float* p, float v) { return s2cAtomicFloat<float, uint32_t>(p, v, 1); }
inline float atomicMin(float* p, float v) { return s2cAtomicFloat<float, uint32_t>(p, v, 2); }
inline float atomicMax(float* p, float v) { return s2cAtomicFloat<float, uint32_t>(p, v, 3); }
// The _system / _block scopes are the same on one computer.
#define S2C_CPU_SCOPED(name)                                                              \
    template <class T, class V> inline T name##_system(T* p, V v) { return name(p, T(v)); } \
    template <class T, class V> inline T name##_block(T* p, V v) { return name(p, T(v)); }
S2C_CPU_SCOPED(atomicAdd)
S2C_CPU_SCOPED(atomicSub)
S2C_CPU_SCOPED(atomicExch)
S2C_CPU_SCOPED(atomicMin)
S2C_CPU_SCOPED(atomicMax)
S2C_CPU_SCOPED(atomicAnd)
S2C_CPU_SCOPED(atomicOr)
S2C_CPU_SCOPED(atomicXor)
S2C_CPU_SCOPED(atomicInc)
S2C_CPU_SCOPED(atomicDec)
#undef S2C_CPU_SCOPED
template <class T, class E, class D> inline T atomicCAS_system(T* p, E e, D d) { return atomicCAS(p, T(e), T(d)); }
template <class T, class E, class D> inline T atomicCAS_block(T* p, E e, D d) { return atomicCAS(p, T(e), T(d)); }

// Loads through the read-only cache are plain loads.
template <class T> inline T __ldg(const T* p) { return *p; }
template <class T> inline T __ldcg(const T* p) { return *p; }
template <class T> inline T __ldca(const T* p) { return *p; }
template <class T> inline T __ldcs(const T* p) { return *p; }

// Integer intrinsics.
inline int __popc(unsigned int x) { return __builtin_popcount(x); }
inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
inline int __clz(int x) { return x ? __builtin_clz(unsigned(x)) : 32; }
inline int __clzll(long long x) { return x ? __builtin_clzll((unsigned long long)x) : 64; }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __ffsll(long long x) { return __builtin_ffsll(x); }
inline unsigned int __brev(unsigned int x) {
#if defined(__has_builtin) && __has_builtin(__builtin_bitreverse32)
    return __builtin_bitreverse32(x);
#else
    unsigned int r = 0;
    for (int i = 0; i < 32; ++i, x >>= 1) r = (r << 1) | (x & 1u);
    return r;
#endif
}
inline unsigned long long __brevll(unsigned long long x) {
    return (unsigned long long)__brev(unsigned(x)) << 32 | __brev(unsigned(x >> 32));
}
inline int __mul24(int a, int b) { return int((long long)((a << 8) >> 8) * ((b << 8) >> 8)); }
inline unsigned int __umul24(unsigned int a, unsigned int b) { return (a & 0xffffffu) * (b & 0xffffffu); }
inline int __mulhi(int a, int b) { return int(((long long)a * b) >> 32); }
inline unsigned int __umulhi(unsigned int a, unsigned int b) { return unsigned(((unsigned long long)a * b) >> 32); }
inline long long __mul64hi(long long a, long long b) { return (long long)(((__int128)a * b) >> 64); }
inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
    return (unsigned long long)(((unsigned __int128)a * b) >> 64);
}
inline unsigned int __sad(int a, int b, unsigned int c) { return (a > b ? unsigned(a - b) : unsigned(b - a)) + c; }
inline unsigned int __usad(unsigned int a, unsigned int b, unsigned int c) { return (a > b ? a - b : b - a) + c; }
// byte permute, funnel shifts and integer halving adds (missing before: the CPU version did not compile).
inline unsigned int __byte_perm(unsigned int x, unsigned int y, unsigned int s) {
    unsigned int r = 0;
    for (unsigned int i = 0; i < 4; ++i) { unsigned int sel = (s >> (4 * i)) & 7u; unsigned int src = sel < 4 ? (x >> (8 * sel)) : (y >> (8 * (sel - 4))); r |= (src & 0xffu) << (8 * i); }
    return r;
}
inline unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int s) { unsigned long long v = ((unsigned long long)hi << 32) | lo; return unsigned((v << (s & 31u)) >> 32); }
inline unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int s) { unsigned long long v = ((unsigned long long)hi << 32) | lo; return unsigned(v >> (s & 31u)); }
inline unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi, unsigned int s) { unsigned long long v = ((unsigned long long)hi << 32) | lo; return s >= 32 ? lo : unsigned((v << s) >> 32); }
inline unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi, unsigned int s) { unsigned long long v = ((unsigned long long)hi << 32) | lo; return s >= 32 ? hi : unsigned(v >> s); }
inline int __hadd(int a, int b) { return int(((long long)a + b) >> 1); }
inline int __rhadd(int a, int b) { return int(((long long)a + b + 1) >> 1); }
inline unsigned int __uhadd(unsigned int a, unsigned int b) { return unsigned(((unsigned long long)a + b) >> 1); }
inline unsigned int __urhadd(unsigned int a, unsigned int b) { return unsigned(((unsigned long long)a + b + 1) >> 1); }

// Bit casts and conversions.
inline int __float_as_int(float x) { int i; std::memcpy(&i, &x, 4); return i; }
inline unsigned int __float_as_uint(float x) { unsigned int i; std::memcpy(&i, &x, 4); return i; }
inline float __int_as_float(int i) { float x; std::memcpy(&x, &i, 4); return x; }
inline float __uint_as_float(unsigned int i) { float x; std::memcpy(&x, &i, 4); return x; }
inline long long __double_as_longlong(double x) { long long i; std::memcpy(&i, &x, 8); return i; }
inline double __longlong_as_double(long long i) { double x; std::memcpy(&x, &i, 8); return x; }
inline float __int2float_rn(int x) { return float(x); }
inline float __uint2float_rn(unsigned int x) { return float(x); }
inline float __double2float_rn(double x) { return float(x); }

// Fast-math and rounding-mode float intrinsics (on the CPU: the ordinary operations).
inline float __expf(float x) { return std::exp(x); }
inline float __exp10f(float x) { return std::pow(10.0f, x); }
inline float __logf(float x) { return std::log(x); }
inline float __log2f(float x) { return std::log2(x); }
inline float __log10f(float x) { return std::log10(x); }
inline float __sinf(float x) { return std::sin(x); }
inline float __cosf(float x) { return std::cos(x); }
inline float __tanf(float x) { return std::tan(x); }
inline float __powf(float x, float y) { return std::pow(x, y); }
template <class = void> inline void __sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline float fdividef(float a, float b) { return a / b; }
inline float __frcp_rn(float x) { return 1.0f / x; }
inline float __fsqrt_rn(float x) { return std::sqrt(x); }
inline float __saturatef(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline double __dadd_rn(double a, double b) { return a + b; }
inline double __dsub_rn(double a, double b) { return a - b; }
inline double __dmul_rn(double a, double b) { return a * b; }
inline double __ddiv_rn(double a, double b) { return a / b; }
inline double __dsqrt_rn(double x) { return std::sqrt(x); }
inline double __fma_rn(double a, double b, double c) { return std::fma(a, b, c); }

// Directed rounding (_rd down, _ru up, _rz toward zero), exact without changing the CPU's rounding mode:
// take the result rounded to nearest, find on which side of it the exact result lies, and step to the
// neighbouring number when it was rounded the wrong way. Float operations are done in double, where
// the exact error is always representable; double ones use TwoSum for + and fma for *, / and sqrt,
// scaled by a power of two when the result is so small that the error term would be lost.
namespace s2c {
namespace cpu {
enum Round { Down, Up, TowardZero };
/// `r` is the result rounded to nearest; `side` has the sign of (exact - r) (0: r is exact);
/// `overflowed`: r is infinite only because the exact result was too large.
template <class T> inline T roundDirected(T r, double side, Round mode, bool overflowed) {
    if (std::isnan(r)) return r;
    if (std::isinf(r)) {
        if (!overflowed) return r;   // an exact infinity (x/0, inf + 1, ...)
        bool toMax = (mode == Down && r > 0) || (mode == Up && r < 0) || mode == TowardZero;
        return toMax ? std::copysign(std::numeric_limits<T>::max(), r) : r;
    }
    if (side == 0) return r;
    if (mode == TowardZero) mode = r > 0 || (r == 0 && side > 0) ? Down : Up;
    const T inf = std::numeric_limits<T>::infinity();
    if (mode == Down && side < 0) return std::nextafter(r, -inf);
    if (mode == Up && side > 0) return std::nextafter(r, inf);
    return r;
}
/// The exact result is d + e (doubles, |e| at most half an ulp of d); rounds it to T in direction m.
template <class T> inline T fromDouble(double d, double e, Round m, bool finiteInputs) {
    T r = T(d);
    if (std::isinf(r)) return roundDirected(r, 0, m, finiteInputs);   // from finite inputs: an overflow
    double gap = d - double(r);   // exact: r is d rounded to fewer bits
    return roundDirected(r, gap != 0 ? gap : e, m, false);
}
inline double twoSumErr(double a, double b, double s) { double bb = s - a; return (a - (s - bb)) + (b - bb); }
inline bool finite2(double a, double b) { return std::isfinite(a) && std::isfinite(b); }

inline float addDirected(float a, float b, Round m) {
    if (m == Down && a + b == 0) return std::signbit(a) || std::signbit(b) ? -0.0f : 0.0f;   // w15w: an exact zero
    double s = double(a) + double(b);
    return fromDouble<float>(s, std::isfinite(s) ? twoSumErr(a, b, s) : 0, m, finite2(a, b));
}
inline float mulDirected(float a, float b, Round m) {
    double p = double(a) * double(b);   // exact: 24 + 24 bits
    return fromDouble<float>(p, 0, m, finite2(a, b));
}
inline float divDirected(float a, float b, Round m) {
    double q = double(a) / double(b);
    double e = std::isfinite(q) && b != 0 ? std::fma(-q, double(b), double(a)) * std::copysign(1.0, b) : 0;
    return fromDouble<float>(q, e, m, finite2(a, b) && b != 0);
}
inline float sqrtDirected(float x, Round m) {
    double r = std::sqrt(double(x));
    return fromDouble<float>(r, std::isfinite(r) ? std::fma(-r, r, double(x)) : 0, m, false);
}

inline double addDirected(double a, double b, Round m) {
    if (m == Down && a + b == 0) return std::signbit(a) || std::signbit(b) ? -0.0 : 0.0;   // w15w: an exact zero
    double s = a + b;
    return roundDirected(s, std::isfinite(s) ? twoSumErr(a, b, s) : 0, m, finite2(a, b));
}
/// w15w: p (near 1) is the scaled result rounded to nearest and e the sign of its error; returns p * 2^k rounded in
/// direction m (it may overflow, or round again when the result is subnormal).
inline double scaled(double p, double e, int k, Round m) {
    double r = std::ldexp(p, k);
    if (std::isinf(r)) return roundDirected(r, 0, m, true);
    if (r == 0) return roundDirected(r, p, m, false);
    double gap = p - std::ldexp(r, -k);   // exact
    return roundDirected(r, gap != 0 ? gap : e, m, false);
}
inline double mulDirected(double a, double b, Round m) {
    double p = a * b;
    if (!std::isfinite(p) || !finite2(a, b)) return roundDirected(p, 0, m, finite2(a, b));
    if (p != 0 && std::fabs(p) >= 0x1p-960) return roundDirected(p, std::fma(a, b, -p), m, false);
    if (a == 0 || b == 0) return p;
    // Tiny result: multiply the fractions, whose product and its error are normal numbers.
    int i, j; double a2 = std::frexp(a, &i), b2 = std::frexp(b, &j), p2 = a2 * b2;
    return scaled(p2, std::fma(a2, b2, -p2), i + j, m);
}
inline double divDirected(double a, double b, Round m) {
    double q = a / b;
    if (!std::isfinite(q) || !finite2(a, b) || b == 0) return roundDirected(q, 0, m, finite2(a, b) && b != 0);
    if (a == 0) return q;
    if (std::fabs(q) >= 0x1p-960 && std::fabs(a) >= 0x1p-960) return roundDirected(q, std::fma(-q, b, a) * std::copysign(1.0, b), m, false);
    // Tiny quotient or dividend (the remainder would be lost): divide the fractions and scale the quotient back.
    int i, j; double a2 = std::frexp(a, &i), b2 = std::frexp(b, &j), q2 = a2 / b2;
    return scaled(q2, std::fma(-q2, b2, a2) * std::copysign(1.0, b2), i - j, m);
}
inline double sqrtDirected(double x, Round m) {
    if (!(x > 0) || !std::isfinite(x)) return std::sqrt(x);
    if (x >= 0x1p-960) { double r = std::sqrt(x); return roundDirected(r, std::fma(-r, r, x), m, false); }
    double x2 = std::ldexp(x, 1000), r2 = std::sqrt(x2);   // sqrt(x) = sqrt(x2) * 2^-500, exactly scaled
    return std::ldexp(roundDirected(r2, std::fma(-r2, r2, x2), m, false), -500);
}
}  // namespace cpu
}  // namespace s2c
#define S2C_DIRECTED(sfx, mode)                                                                                \
    inline float __fadd_##sfx(float a, float b) { return s2c::cpu::addDirected(a, b, s2c::cpu::mode); }       \
    inline float __fsub_##sfx(float a, float b) { return s2c::cpu::addDirected(a, -b, s2c::cpu::mode); }      \
    inline float __fmul_##sfx(float a, float b) { return s2c::cpu::mulDirected(a, b, s2c::cpu::mode); }       \
    inline float __fdiv_##sfx(float a, float b) { return s2c::cpu::divDirected(a, b, s2c::cpu::mode); }       \
    inline float __fsqrt_##sfx(float x) { return s2c::cpu::sqrtDirected(x, s2c::cpu::mode); }                 \
    inline float __frcp_##sfx(float x) { return s2c::cpu::divDirected(1.0f, x, s2c::cpu::mode); }             \
    inline double __dadd_##sfx(double a, double b) { return s2c::cpu::addDirected(a, b, s2c::cpu::mode); }    \
    inline double __dsub_##sfx(double a, double b) { return s2c::cpu::addDirected(a, -b, s2c::cpu::mode); }   \
    inline double __dmul_##sfx(double a, double b) { return s2c::cpu::mulDirected(a, b, s2c::cpu::mode); }    \
    inline double __ddiv_##sfx(double a, double b) { return s2c::cpu::divDirected(a, b, s2c::cpu::mode); }    \
    inline double __dsqrt_##sfx(double x) { return s2c::cpu::sqrtDirected(x, s2c::cpu::mode); }               \
    inline double __drcp_##sfx(double x) { return s2c::cpu::divDirected(1.0, x, s2c::cpu::mode); }
S2C_DIRECTED(rd, Down)
S2C_DIRECTED(ru, Up)
S2C_DIRECTED(rz, TowardZero)
#undef S2C_DIRECTED

// --- rounding and conversion intrinsics that s2c_cpu.h lacked ---
namespace s2c {
namespace cpu {
/// A float or double that already is a whole number (or infinite, or NaN) as an integer: clamped to the type's range,
/// as CUDA's conversions do; a NaN gives 0 from float to 32 bits, otherwise the top bit alone (PTX ISA, cvt).
template <class I, class F> inline I wholeToInt(F r) {
    const F top = F(std::numeric_limits<I>::max() / 2 + 1) * F(2);   // 2^31, 2^32, 2^63 or 2^64
    if (r != r) return sizeof(F) == 8 || sizeof(I) == 8 ? I(1ull << (8 * sizeof(I) - 1)) : I(0);
    if (r >= top) return std::numeric_limits<I>::max();
    if (std::numeric_limits<I>::is_signed ? r <= -top : r <= F(0)) return std::numeric_limits<I>::min();
    return I(r);
}
template <class F, class I> inline F intDirected(I x, Round m) {
    F r = F(x); __int128 d = __int128(x) - __int128(r);
    return roundDirected(r, d > 0 ? 1.0 : d < 0 ? -1.0 : 0.0, m, false);
}
inline float fmaDirected(float a, float b, float c, Round m) {
    if (!finite2(a, b) || !std::isfinite(c)) return std::fma(a, b, c);
    double p = double(a) * double(b), s = p + double(c);   // p is exact
    if (s == 0) return m == Down && (std::signbit(p) || std::signbit(c)) ? -0.0f : float(s);
    return fromDouble<float>(s, twoSumErr(p, c, s), m, true);
}
inline double fmaDirected(double a, double b, double c, Round m) {
    if (!finite2(a, b) || !std::isfinite(c)) return std::fma(a, b, c);
    if (a == 0 || b == 0) return addDirected(a * b, c, m);
    if (c == 0) return mulDirected(a, b, m);
    typedef unsigned __int128 U;   // a * b = X * 2^ex exactly, c = Y * 2^ey, both with their top bit at 124 or 125
    int ea, eb, ec;
    U X = U(std::fabs(std::frexp(a, &ea)) * 0x1p53) * U(std::fabs(std::frexp(b, &eb)) * 0x1p53) << 20, Y = U(std::fabs(std::frexp(c, &ec)) * 0x1p53) << 73;
    int ex = ea + eb - 126, ey = ec - 126, d = ex > ey ? ex - ey : ey - ex, e = ex > ey ? ex : ey;
    U& low = ex >= ey ? Y : X;
    bool lost = d >= 128 || (low & ((U(1) << d) - 1)) != 0, negP = std::signbit(a) != std::signbit(b), neg = negP;
    low = d >= 128 ? 0 : low >> d;
    U Z;
    if (negP == std::signbit(c)) Z = X + Y;
    else if (X >= Y) Z = X - Y - (lost ? 1 : 0);
    else { Z = Y - X - (lost ? 1 : 0); neg = !negP; }
    if (Z == 0 && !lost) return m == Down ? -0.0 : 0.0;
    int msb = 127 - ((Z >> 64) != 0 ? __builtin_clzll((unsigned long long)(Z >> 64)) : 64 + __builtin_clzll((unsigned long long)Z));
    int E = e + msb, bits = E >= -1022 ? 53 : 53 + 1022 + E, drop = msb + 1 - bits;
    bool away = m != TowardZero && (m == Up) != neg;
    if (E > 1023) return std::copysign(away ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::max(), neg ? -1.0 : 1.0);
    U q = drop >= 128 ? 0 : drop > 0 ? Z >> drop : Z << -drop;
    bool more = lost || (drop >= 128 ? Z != 0 : drop > 0 && (q << drop) != Z);
    if (more && away) q += 1;
    return std::copysign(std::ldexp(double((unsigned long long)q), e + drop), neg ? -1.0 : 1.0);
}
}  // namespace cpu
}  // namespace s2c
#define S2C_CVT(sfx, WHOLE)                                                                                                \
    inline int __float2int_##sfx(float x) { return s2c::cpu::wholeToInt<int>(WHOLE(x)); }                                  \
    inline unsigned int __float2uint_##sfx(float x) { return s2c::cpu::wholeToInt<unsigned int>(WHOLE(x)); }               \
    inline long long __float2ll_##sfx(float x) { return s2c::cpu::wholeToInt<long long>(WHOLE(x)); }                       \
    inline unsigned long long __float2ull_##sfx(float x) { return s2c::cpu::wholeToInt<unsigned long long>(WHOLE(x)); }    \
    inline int __double2int_##sfx(double x) { return s2c::cpu::wholeToInt<int>(WHOLE(x)); }                                \
    inline unsigned int __double2uint_##sfx(double x) { return s2c::cpu::wholeToInt<unsigned int>(WHOLE(x)); }             \
    inline long long __double2ll_##sfx(double x) { return s2c::cpu::wholeToInt<long long>(WHOLE(x)); }                     \
    inline unsigned long long __double2ull_##sfx(double x) { return s2c::cpu::wholeToInt<unsigned long long>(WHOLE(x)); }
S2C_CVT(rn, std::nearbyint) S2C_CVT(rz, std::trunc) S2C_CVT(ru, std::ceil) S2C_CVT(rd, std::floor)
#undef S2C_CVT
#define S2C_DIRECTED2(sfx, mode)                                                                                           \
    inline float __fmaf_##sfx(float a, float b, float c) { return s2c::cpu::fmaDirected(a, b, c, s2c::cpu::mode); }        \
    inline float __fmaf_ieee_##sfx(float a, float b, float c) { return s2c::cpu::fmaDirected(a, b, c, s2c::cpu::mode); }   \
    inline double __fma_##sfx(double a, double b, double c) { return s2c::cpu::fmaDirected(a, b, c, s2c::cpu::mode); }     \
    inline float __double2float_##sfx(double x) { return s2c::cpu::fromDouble<float>(x, 0, s2c::cpu::mode, std::isfinite(x)); } \
    inline float __int2float_##sfx(int x) { return s2c::cpu::intDirected<float>(x, s2c::cpu::mode); }                      \
    inline float __uint2float_##sfx(unsigned int x) { return s2c::cpu::intDirected<float>(x, s2c::cpu::mode); }            \
    inline float __ll2float_##sfx(long long x) { return s2c::cpu::intDirected<float>(x, s2c::cpu::mode); }                 \
    inline float __ull2float_##sfx(unsigned long long x) { return s2c::cpu::intDirected<float>(x, s2c::cpu::mode); }       \
    inline double __ll2double_##sfx(long long x) { return s2c::cpu::intDirected<double>(x, s2c::cpu::mode); }              \
    inline double __ull2double_##sfx(unsigned long long x) { return s2c::cpu::intDirected<double>(x, s2c::cpu::mode); }
S2C_DIRECTED2(rd, Down)
S2C_DIRECTED2(ru, Up)
S2C_DIRECTED2(rz, TowardZero)
#undef S2C_DIRECTED2
inline float __fmaf_ieee_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline float __frsqrt_rn(float x) { return float(1.0 / std::sqrt(double(x))); }
inline double __drcp_rn(double x) { return 1.0 / x; }
inline float __ll2float_rn(long long x) { return float(x); }
inline float __ull2float_rn(unsigned long long x) { return float(x); }
inline double __int2double_rn(int x) { return x; }
inline double __uint2double_rn(unsigned int x) { return x; }
inline double __ll2double_rn(long long x) { return double(x); }
inline double __ull2double_rn(unsigned long long x) { return double(x); }
inline int __double2hiint(double x) { return int(__double_as_longlong(x) >> 32); }
inline int __double2loint(double x) { return int(__double_as_longlong(x)); }
inline double __hiloint2double(int hi, int lo) { return __longlong_as_double((long long)((unsigned long long)(unsigned int)hi << 32 | (unsigned int)lo)); }

#define S2C_LL long long
#define S2C_ULL unsigned long long
// --- integer min/max by name, __fns, dot products and the SIMD instructions (two 16-bit or four 8-bit lanes in 32 bits).
// Semantics: CUDA Math API (Integer, Integer Intrinsics, SIMD Intrinsics) and, where that is silent, the PTX ISA
// (vavrg2/4: a negative sum is halved without the added 1; fns). The same text serves the CPU and Metal. ---
template <class = void> inline S2C_LL llmin(S2C_LL a, S2C_LL b) { return a < b ? a : b; }
template <class = void> inline S2C_LL llmax(S2C_LL a, S2C_LL b) { return a > b ? a : b; }
template <class = void> inline S2C_ULL ullmin(S2C_ULL a, S2C_ULL b) { return a < b ? a : b; }
template <class = void> inline S2C_ULL ullmax(S2C_ULL a, S2C_ULL b) { return a > b ? a : b; }
template <class = void> inline unsigned int umin(unsigned int a, unsigned int b) { return a < b ? a : b; }
template <class = void> inline unsigned int umax(unsigned int a, unsigned int b) { return a > b ? a : b; }
inline unsigned int __fns(unsigned int mask, unsigned int base, int offset) {   // position of the n-th set bit from base
    int pos = int(base), inc = offset > 0 ? 1 : -1, count = offset > 0 ? offset - 1 : -offset - 1;
    if (offset == 0) return ((mask >> (base & 31u)) & 1u) != 0u ? base : 0xffffffffu;
    for (; pos >= 0 && pos < 32; pos += inc)
        if (((mask >> (unsigned int)(pos)) & 1u) != 0u) { if (count == 0) return (unsigned int)(pos); count -= 1; }
    return 0xffffffffu;
}
#define S2C_SX(a, w, i) (int((unsigned int)(a) << (32 - (w) * ((i) + 1))) >> (32 - (w)))
#define S2C_ZX(a, w, i) int(((unsigned int)(a) >> ((w) * (i))) & ((1u << (w)) - 1u))
#define S2C_S16(v) (int((unsigned int)(v) << 16) >> 16)
#define S2C_WADD(a, b) int((unsigned int)(a) + (unsigned int)(b))
inline int __dp2a_lo(int a, int b, int c) { return S2C_WADD(c, S2C_SX(a, 16, 0) * S2C_SX(b, 8, 0) + S2C_SX(a, 16, 1) * S2C_SX(b, 8, 1)); }
inline int __dp2a_hi(int a, int b, int c) { return S2C_WADD(c, S2C_SX(a, 16, 0) * S2C_SX(b, 8, 2) + S2C_SX(a, 16, 1) * S2C_SX(b, 8, 3)); }
inline unsigned int __dp2a_lo(unsigned int a, unsigned int b, unsigned int c) { return c + (unsigned int)(S2C_ZX(a, 16, 0) * S2C_ZX(b, 8, 0) + S2C_ZX(a, 16, 1) * S2C_ZX(b, 8, 1)); }
inline unsigned int __dp2a_hi(unsigned int a, unsigned int b, unsigned int c) { return c + (unsigned int)(S2C_ZX(a, 16, 0) * S2C_ZX(b, 8, 2) + S2C_ZX(a, 16, 1) * S2C_ZX(b, 8, 3)); }
inline int __dp2a_lo(short2 a, char4 b, int c) { return S2C_WADD(c, int(a.x) * int(b.x) + int(a.y) * int(b.y)); }
inline int __dp2a_hi(short2 a, char4 b, int c) { return S2C_WADD(c, int(a.x) * int(b.z) + int(a.y) * int(b.w)); }
inline unsigned int __dp2a_lo(ushort2 a, uchar4 b, unsigned int c) { return c + (unsigned int)(int(a.x) * int(b.x) + int(a.y) * int(b.y)); }
inline unsigned int __dp2a_hi(ushort2 a, uchar4 b, unsigned int c) { return c + (unsigned int)(int(a.x) * int(b.z) + int(a.y) * int(b.w)); }
inline int __dp4a(char4 a, char4 b, int c) { return S2C_WADD(c, int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w)); }
inline unsigned int __dp4a(uchar4 a, uchar4 b, unsigned int c) { return c + (unsigned int)(int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w)); }
inline int __dp4a(int a, int b, int c) {
    int s = 0; for (int i = 0; i < 4; ++i) s += S2C_SX(a, 8, i) * S2C_SX(b, 8, i);
    return S2C_WADD(c, s);
}
inline unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
    int s = 0; for (int i = 0; i < 4; ++i) s += S2C_ZX(a, 8, i) * S2C_ZX(b, 8, i);
    return c + (unsigned int)(s);
}
// EXPR on each pair of lanes x and y; N lanes of W bits; S2C_TOP and S2C_LOW: the largest and smallest signed lane
#define S2C_MASK(W) ((1u << (W)) - 1u)
#define S2C_TOP(W) ((1 << ((W) - 1)) - 1)
#define S2C_LOW(W) (-S2C_TOP(W) - 1)
#define S2C_VU(NAME, W, EXPR)                                                                     \
    inline unsigned int NAME(unsigned int a) {                                                    \
        unsigned int r = 0u;                                                                      \
        for (int i = 0; i < 32 / W; ++i) { int x = S2C_SX(a, W, i); r |= ((unsigned int)(EXPR) & S2C_MASK(W)) << (W * i); } \
        return r;                                                                                 \
    }
#define S2C_VB(NAME, W, EXT, EXPR)                                                                \
    inline unsigned int NAME(unsigned int a, unsigned int b) {                                    \
        unsigned int r = 0u;                                                                      \
        for (int i = 0; i < 32 / W; ++i) { int x = EXT(a, W, i), y = EXT(b, W, i); r |= ((unsigned int)(EXPR) & S2C_MASK(W)) << (W * i); } \
        return r;                                                                                 \
    }
#define S2C_VSAD(NAME, W, EXT)                                                                    \
    inline unsigned int NAME(unsigned int a, unsigned int b) {                                    \
        int r = 0;                                                                                \
        for (int i = 0; i < 32 / W; ++i) { int x = EXT(a, W, i), y = EXT(b, W, i); r += x > y ? x - y : y - x; } \
        return (unsigned int)(r);                                                                 \
    }
#define S2C_VCMP(OPN, SGN, W, N, EXT, OP)                                                         \
    S2C_VB(__vcmp##OPN##SGN##N, W, EXT, x OP y ? -1 : 0) S2C_VB(__vset##OPN##SGN##N, W, EXT, x OP y ? 1 : 0)
#define S2C_VALL(N, W)                                                                            \
    S2C_VU(__vabs##N, W, x < 0 ? -x : x) S2C_VU(__vabsss##N, W, x == S2C_LOW(W) ? S2C_TOP(W) : x < 0 ? -x : x) \
    S2C_VU(__vneg##N, W, -x) S2C_VU(__vnegss##N, W, x == S2C_LOW(W) ? S2C_TOP(W) : -x)            \
    S2C_VB(__vadd##N, W, S2C_SX, x + y) S2C_VB(__vsub##N, W, S2C_SX, x - y)                       \
    S2C_VB(__vaddss##N, W, S2C_SX, x + y > S2C_TOP(W) ? S2C_TOP(W) : x + y < S2C_LOW(W) ? S2C_LOW(W) : x + y) \
    S2C_VB(__vsubss##N, W, S2C_SX, x - y > S2C_TOP(W) ? S2C_TOP(W) : x - y < S2C_LOW(W) ? S2C_LOW(W) : x - y) \
    S2C_VB(__vaddus##N, W, S2C_ZX, x + y > int(S2C_MASK(W)) ? int(S2C_MASK(W)) : x + y) S2C_VB(__vsubus##N, W, S2C_ZX, x > y ? x - y : 0) \
    S2C_VB(__vabsdiffs##N, W, S2C_SX, x > y ? x - y : y - x) S2C_VB(__vabsdiffu##N, W, S2C_ZX, x > y ? x - y : y - x) \
    S2C_VB(__vavgs##N, W, S2C_SX, (x + y + (x + y >= 0 ? 1 : 0)) >> 1) S2C_VB(__vavgu##N, W, S2C_ZX, (x + y + 1) >> 1) S2C_VB(__vhaddu##N, W, S2C_ZX, (x + y) >> 1) \
    S2C_VB(__vmaxs##N, W, S2C_SX, x > y ? x : y) S2C_VB(__vmins##N, W, S2C_SX, x < y ? x : y)     \
    S2C_VB(__vmaxu##N, W, S2C_ZX, x > y ? x : y) S2C_VB(__vminu##N, W, S2C_ZX, x < y ? x : y)     \
    S2C_VSAD(__vsads##N, W, S2C_SX) S2C_VSAD(__vsadu##N, W, S2C_ZX)                               \
    S2C_VCMP(eq, , W, N, S2C_ZX, ==) S2C_VCMP(ne, , W, N, S2C_ZX, !=)                             \
    S2C_VCMP(ge, s, W, N, S2C_SX, >=) S2C_VCMP(gt, s, W, N, S2C_SX, >) S2C_VCMP(le, s, W, N, S2C_SX, <=) S2C_VCMP(lt, s, W, N, S2C_SX, <) \
    S2C_VCMP(ge, u, W, N, S2C_ZX, >=) S2C_VCMP(gt, u, W, N, S2C_ZX, >) S2C_VCMP(le, u, W, N, S2C_ZX, <=) S2C_VCMP(lt, u, W, N, S2C_ZX, <)
S2C_VALL(2, 16)
S2C_VALL(4, 8)
// __viaddmax/min, __vimax3/min3 and the relu forms: M is the choice (> for max, < for min)
#define S2C_PICK(M, p, q) ((p) M (q) ? (p) : (q))
#define S2C_RELU(v) ((v) > 0 ? (v) : 0)
#define S2C_VT16(NAME, EXT, EXPR)                                                                 \
    inline unsigned int NAME(unsigned int a, unsigned int b, unsigned int c) {                    \
        unsigned int r = 0u;                                                                      \
        for (int i = 0; i < 2; ++i) { int x = EXT(a, 16, i), y = EXT(b, 16, i), z = EXT(c, 16, i), t = EXPR; r |= ((unsigned int)(t) & 0xffffu) << (16 * i); } \
        return r;                                                                                 \
    }
#define S2C_VIALL(MM, M)                                                                          \
    S2C_VT16(__viadd##MM##_s16x2, S2C_SX, S2C_PICK(M, S2C_S16(x + y), z)) S2C_VT16(__viadd##MM##_s16x2_relu, S2C_SX, S2C_RELU(S2C_PICK(M, S2C_S16(x + y), z))) \
    S2C_VT16(__viadd##MM##_u16x2, S2C_ZX, S2C_PICK(M, ((x + y) & 0xffff), z))                     \
    S2C_VT16(__vi##MM##3_s16x2, S2C_SX, S2C_PICK(M, S2C_PICK(M, x, y), z)) S2C_VT16(__vi##MM##3_s16x2_relu, S2C_SX, S2C_RELU(S2C_PICK(M, S2C_PICK(M, x, y), z))) \
    S2C_VT16(__vi##MM##3_u16x2, S2C_ZX, S2C_PICK(M, S2C_PICK(M, x, y), z))                        \
    inline int __viadd##MM##_s32(int a, int b, int c) { int s = S2C_WADD(a, b); return S2C_PICK(M, s, c); } \
    inline int __viadd##MM##_s32_relu(int a, int b, int c) { int s = S2C_WADD(a, b); s = S2C_PICK(M, s, c); return S2C_RELU(s); } \
    inline unsigned int __viadd##MM##_u32(unsigned int a, unsigned int b, unsigned int c) { unsigned int s = a + b; return S2C_PICK(M, s, c); } \
    inline int __vi##MM##3_s32(int a, int b, int c) { int s = S2C_PICK(M, a, b); return S2C_PICK(M, s, c); } \
    inline int __vi##MM##3_s32_relu(int a, int b, int c) { int s = S2C_PICK(M, a, b); s = S2C_PICK(M, s, c); return S2C_RELU(s); } \
    inline unsigned int __vi##MM##3_u32(unsigned int a, unsigned int b, unsigned int c) { unsigned int s = S2C_PICK(M, a, b); return S2C_PICK(M, s, c); } \
    S2C_VB(__vi##MM##_s16x2_relu, 16, S2C_SX, S2C_RELU(S2C_PICK(M, x, y)))                        \
    inline int __vi##MM##_s32_relu(int a, int b) { int s = S2C_PICK(M, a, b); return S2C_RELU(s); } \
    template <typename P> inline int __vib##MM##_s32(int a, int b, P pred) { *pred = a M##= b; return S2C_PICK(M, a, b); } \
    template <typename P> inline unsigned int __vib##MM##_u32(unsigned int a, unsigned int b, P pred) { *pred = a M##= b; return S2C_PICK(M, a, b); } \
    template <typename P, typename Q> inline unsigned int __vib##MM##_s16x2(unsigned int a, unsigned int b, P hi, Q lo) { \
        int ah = S2C_SX(a, 16, 1), al = S2C_SX(a, 16, 0), bh = S2C_SX(b, 16, 1), bl = S2C_SX(b, 16, 0); \
        *hi = ah M##= bh; *lo = al M##= bl;                                                       \
        return ((unsigned int)(S2C_PICK(M, ah, bh)) << 16) | ((unsigned int)(S2C_PICK(M, al, bl)) & 0xffffu); \
    }                                                                                             \
    template <typename P, typename Q> inline unsigned int __vib##MM##_u16x2(unsigned int a, unsigned int b, P hi, Q lo) { \
        int ah = S2C_ZX(a, 16, 1), al = S2C_ZX(a, 16, 0), bh = S2C_ZX(b, 16, 1), bl = S2C_ZX(b, 16, 0); \
        *hi = ah M##= bh; *lo = al M##= bl;                                                       \
        return ((unsigned int)(S2C_PICK(M, ah, bh)) << 16) | ((unsigned int)(S2C_PICK(M, al, bl)) & 0xffffu); \
    }
S2C_VIALL(max, >)
S2C_VIALL(min, <)
#undef S2C_SX
#undef S2C_ZX
#undef S2C_S16
#undef S2C_WADD
#undef S2C_MASK
#undef S2C_TOP
#undef S2C_LOW
#undef S2C_VU
#undef S2C_VB
#undef S2C_VSAD
#undef S2C_VCMP
#undef S2C_VALL
#undef S2C_PICK
#undef S2C_RELU
#undef S2C_VT16
#undef S2C_VIALL
#undef S2C_LL
#undef S2C_ULL

// CUDA math functions that the C library lacks. Templates, so that a host header defining the same
// function (helper_math.h defines rsqrtf for non-CUDA compilers) wins without a redefinition error.
template <class = void> inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
template <class = void> inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
template <class = void> inline float rcbrtf(float x) { return float(s2c::mathfn::rcbrt(double(x))); }   // w31fn: 1.0f / std::cbrt(x) was 1.36 ulp off (CUDA: 1)
template <class = void> inline float exp10f(float x) { return std::pow(10.0f, x); }
// sin(pi x) in double after reducing x by 2 exactly, and exact zeros at integers (float(M_PI) * x was up to
// 12,000 ulp off near integers); cos likewise at half-integers. normcdff in double (150 ulp off in the far tail before).
template <class = void> inline float sinpif(float x) { double r = std::fmod((double)x, 2.0); if (r == std::floor(r)) return x * 0.0f; return (float)std::sin(M_PI * r); }
template <class = void> inline float cospif(float x) { double r = std::fmod(std::fabs((double)x), 2.0); if (r == 0.5 || r == 1.5) return 0.0f; return (float)std::cos(M_PI * r); }
// w31fn: sin(M_PI * x) lost all its digits near integers (CUDA: 2 ulp)
template <class = void> inline double sinpi(double x) { double s, c; s2c::mathfn::sincospi(x, &s, &c); return s; }
template <class = void> inline double cospi(double x) { double s, c; s2c::mathfn::sincospi(x, &s, &c); return c; }
template <class = void> inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
template <class = void> inline void sincos(double x, double* s, double* c) { *s = std::sin(x); *c = std::cos(x); }
template <class = void> inline void sincospif(float x, float* s, float* c) { *s = sinpif(x); *c = cospif(x); }
template <class = void> inline float normcdff(float x) { return (float)(0.5 * std::erfc(-(double)x * M_SQRT1_2)); }
template <class = void> inline double normcdf(double x) { return s2c::mathfn::normcdf(x); }   // w31fn: was up to 1500 ulp off in the tail (CUDA: 5)
template <class = void> inline float saturate(float x) { return __saturatef(x); }
