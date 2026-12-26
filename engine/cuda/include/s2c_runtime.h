// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA runtime — the subset of the CUDA runtime API that .cu programs use most,
// implemented on Metal. Included through the cuda_runtime.h shim, so .cu files keep their
// usual `#include <cuda_runtime.h>`.
//
// Memory is shared between CPU and GPU on Intel Macs, so device pointers are ordinary
// pointers into Metal buffers and cudaMemcpy is a plain copy. Kernel launches return at once, as in
// CUDA; all streams share one Metal queue, so work runs in the order it was issued.

#pragma once
#include <memory>

// cuda_runtime.h also brings in the C math library and these standard headers.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <math.h>

// Headers that check for the CUDA runtime (helper_cuda.h, for example) look for these.
#ifndef __CUDA_RUNTIME_H__
#define __CUDA_RUNTIME_H__
#endif
#ifndef __DRIVER_TYPES_H__
#define __DRIVER_TYPES_H__
#endif
#define CUDART_VERSION 12000
#define SSD2CUDA 1

// CUDA keywords that s2cc has already handled; on the host side they mean nothing.
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#define __managed__
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(...)
#define __grid_constant__
#define CUDART_CB
#define __align__(n) __attribute__((aligned(n)))

// CUDA declares min/max for host code in the global namespace (math_functions.hpp).
// w15: templates, so that a host file's own min(int, int) (helper_math.h without __CUDACC__) is no redefinition
template <class S2C_D = void> inline int min(int a, int b) { return a < b ? a : b; }
template <class S2C_D = void> inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
inline unsigned int min(int a, unsigned int b) { return min(static_cast<unsigned int>(a), b); }
inline unsigned int max(int a, unsigned int b) { return max(static_cast<unsigned int>(a), b); }
inline unsigned int min(unsigned int a, int b) { return min(a, static_cast<unsigned int>(b)); }
inline unsigned int max(unsigned int a, int b) { return max(a, static_cast<unsigned int>(b)); }
inline long long min(long long a, long long b) { return a < b ? a : b; }
inline long long max(long long a, long long b) { return a > b ? a : b; }
inline unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
inline unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
// w31fn: long is a type of its own beside long long; mixed signs give the unsigned type (CUDA Math API, Integer)
inline long min(long a, long b) { return a < b ? a : b; }
inline long max(long a, long b) { return a > b ? a : b; }
inline unsigned long min(unsigned long a, unsigned long b) { return a < b ? a : b; }
inline unsigned long max(unsigned long a, unsigned long b) { return a > b ? a : b; }
inline unsigned long min(long a, unsigned long b) { return min((unsigned long)a, b); }
inline unsigned long max(long a, unsigned long b) { return max((unsigned long)a, b); }
inline unsigned long min(unsigned long a, long b) { return min(a, (unsigned long)b); }
inline unsigned long max(unsigned long a, long b) { return max(a, (unsigned long)b); }
inline unsigned long long min(long long a, unsigned long long b) { return min((unsigned long long)a, b); }
inline unsigned long long max(long long a, unsigned long long b) { return max((unsigned long long)a, b); }
inline unsigned long long min(unsigned long long a, long long b) { return min(a, (unsigned long long)b); }
inline unsigned long long max(unsigned long long a, long long b) { return max(a, (unsigned long long)b); }
inline float min(float a, float b) { return std::fmin(a, b); }
inline float max(float a, float b) { return std::fmax(a, b); }
inline double min(double a, double b) { return std::fmin(a, b); }
inline double max(double a, double b) { return std::fmax(a, b); }
inline double min(float a, double b) { return std::fmin(double(a), b); }   // w31fn: was rounded to float
inline double max(float a, double b) { return std::fmax(double(a), b); }   // w31fn: was rounded to float
inline double min(double a, float b) { return std::fmin(a, double(b)); }
inline double max(double a, float b) { return std::fmax(a, double(b)); }

// MARK: - Types

struct uint3 { unsigned int x, y, z; };
inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
    constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
};

// Vector types with the same size and alignment as in CUDA and in Metal.
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) int2 { int x, y; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned int x, y; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
// w13: the other small vectors of CUDA (same size and alignment)
struct alignas(2) uchar2 { unsigned char x, y; };
inline uchar2 make_uchar2(unsigned char x, unsigned char y) { return {x, y}; }
struct alignas(2) char2 { signed char x, y; };
inline char2 make_char2(signed char x, signed char y) { return {x, y}; }
struct alignas(4) char4 { signed char x, y, z, w; };
inline char4 make_char4(signed char x, signed char y, signed char z, signed char w) { return {x, y, z, w}; }
struct alignas(4) short2 { short x, y; };
inline short2 make_short2(short x, short y) { return {x, y}; }
struct alignas(8) short4 { short x, y, z, w; };
inline short4 make_short4(short x, short y, short z, short w) { return {x, y, z, w}; }
struct alignas(4) ushort2 { unsigned short x, y; };
inline ushort2 make_ushort2(unsigned short x, unsigned short y) { return {x, y}; }
struct alignas(8) ushort4 { unsigned short x, y, z, w; };
inline ushort4 make_ushort4(unsigned short x, unsigned short y, unsigned short z, unsigned short w) { return {x, y, z, w}; }
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline int2 make_int2(int x, int y) { return {x, y}; }
inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
inline uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) { return {x, y, z, w}; }
// MacBook v25: CUDA's 3-element vectors (12 bytes, the element's alignment); the GPU code uses Metal's packed types.
struct float3 { float x, y, z; };
struct int3 { int x, y, z; };
struct char3 { signed char x, y, z; };
struct uchar3 { unsigned char x, y, z; };
struct short3 { short x, y, z; };
struct ushort3 { unsigned short x, y, z; };
inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
inline int3 make_int3(int x, int y, int z) { return {x, y, z}; }
inline char3 make_char3(signed char x, signed char y, signed char z) { return {x, y, z}; }
inline uchar3 make_uchar3(unsigned char x, unsigned char y, unsigned char z) { return {x, y, z}; }
inline short3 make_short3(short x, short y, short z) { return {x, y, z}; }
inline ushort3 make_ushort3(unsigned short x, unsigned short y, unsigned short z) { return {x, y, z}; }
// w14: CUDA's double vectors on the host (double2 and double4 aligned to 16 bytes, double3 to 8, as in CUDA)
struct alignas(16) double2 { double x, y; };
struct double3 { double x, y, z; };
struct alignas(16) double4 { double x, y, z, w; };
inline double2 make_double2(double x, double y) { return {x, y}; }
inline double3 make_double3(double x, double y, double z) { return {x, y, z}; }
inline double4 make_double4(double x, double y, double z, double w) { return {x, y, z, w}; }

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorLaunchFailure = 4,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidSymbol = 13,
    cudaErrorInvalidDevicePointer = 17,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorInvalidDeviceFunction = 98,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorNotReady = 600,
    cudaErrorPeerAccessAlreadyEnabled = 704,   // w14
    cudaErrorPeerAccessNotEnabled = 705,   // w14
    cudaErrorLaunchTimeout = 702,   // a loop hit S2C_LOOP_LIMIT (CUDA: the kernel ran too long)
    cudaErrorAssert = 710,
    cudaErrorCooperativeLaunchTooLarge = 720,
    cudaErrorNotSupported = 801,
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorGraphExecUpdateFailure = 910,   // w15
    cudaErrorStreamCaptureInvalidated = 901,
    cudaErrorStreamCaptureUnmatched = 903,
    cudaErrorStreamCaptureIsolation = 905,   // w14
    cudaErrorUnknown = 999,
};
typedef cudaError_t cudaError;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

enum cudaComputeMode {
    cudaComputeModeDefault = 0,
    cudaComputeModeExclusive = 1,
    cudaComputeModeProhibited = 2,
    cudaComputeModeExclusiveProcess = 3,
};

enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1,
    cudaDevAttrMaxBlockDimX = 2,
    cudaDevAttrMaxBlockDimY = 3,
    cudaDevAttrMaxBlockDimZ = 4,
    cudaDevAttrMaxGridDimX = 5,
    cudaDevAttrMaxGridDimY = 6,
    cudaDevAttrMaxGridDimZ = 7,
    cudaDevAttrMaxSharedMemoryPerBlock = 8,
    cudaDevAttrTotalConstantMemory = 9,
    cudaDevAttrWarpSize = 10,
    cudaDevAttrMaxPitch = 11,
    cudaDevAttrMaxRegistersPerBlock = 12,
    cudaDevAttrClockRate = 13,
    cudaDevAttrTextureAlignment = 14,
    cudaDevAttrGpuOverlap = 15,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrKernelExecTimeout = 17,
    cudaDevAttrIntegrated = 18,
    cudaDevAttrCanMapHostMemory = 19,
    cudaDevAttrComputeMode = 20,
    cudaDevAttrConcurrentKernels = 31,
    cudaDevAttrEccEnabled = 32,
    cudaDevAttrPciBusId = 33,
    cudaDevAttrPciDeviceId = 34,
    cudaDevAttrMemoryClockRate = 36,
    cudaDevAttrGlobalMemoryBusWidth = 37,
    cudaDevAttrL2CacheSize = 38,
    cudaDevAttrMaxThreadsPerMultiProcessor = 39,
    cudaDevAttrUnifiedAddressing = 41,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrManagedMemory = 83,
    cudaDevAttrConcurrentManagedAccess = 89,
    cudaDevAttrCooperativeLaunch = 95,
    cudaDevAttrMemoryPoolsSupported = 115,
    cudaDevAttrMemoryPoolSupportedHandleTypes = 119,   // ipc: s2c_ipc.h
    cudaDevAttrHostNativeAtomicSupported = 86,   // w14
    cudaDevAttrLocalityDomainCount = 150,   // w15: none on this GPU (0)
    cudaDevAttrLocalityDomainMultiprocessorCount = 151,
};

// L2 access policies and limits: accepted and ignored (Metal manages caches itself).
enum cudaAccessProperty { cudaAccessPropertyNormal = 0, cudaAccessPropertyStreaming = 1, cudaAccessPropertyPersisting = 2 };
struct cudaAccessPolicyWindow {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    cudaAccessProperty hitProp;
    cudaAccessProperty missProp;
};
enum cudaStreamAttrID { cudaStreamAttributeAccessPolicyWindow = 1, cudaStreamAttributeSynchronizationPolicy = 3 };
union cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
    int syncPolicy;
};
enum cudaLimit {
    cudaLimitStackSize = 0,
    cudaLimitPrintfFifoSize = 1,
    cudaLimitMallocHeapSize = 2,
    cudaLimitDevRuntimeSyncDepth = 3,
    cudaLimitDevRuntimePendingLaunchCount = 4,
    cudaLimitMaxL2FetchGranularity = 5,
    cudaLimitPersistingL2CacheSize = 6,
};

// Stream-ordered memory pools: allocations are ordinary cudaMalloc/cudaFree.
typedef struct S2CMemPool* cudaMemPool_t;
enum cudaMemPoolAttr {
    cudaMemPoolReuseFollowEventDependencies = 1,
    cudaMemPoolReuseAllowOpportunistic = 2,
    cudaMemPoolReuseAllowInternalDependencies = 3,
    cudaMemPoolAttrReleaseThreshold = 4,
    cudaMemPoolAttrReservedMemCurrent = 5,
    cudaMemPoolAttrReservedMemHigh = 6,
    cudaMemPoolAttrUsedMemCurrent = 7,
    cudaMemPoolAttrUsedMemHigh = 8,
};

enum cudaFuncCache { cudaFuncCachePreferNone = 0, cudaFuncCachePreferShared = 1, cudaFuncCachePreferL1 = 2, cudaFuncCachePreferEqual = 3 };
enum cudaSharedMemConfig { cudaSharedMemBankSizeDefault = 0, cudaSharedMemBankSizeFourByte = 1, cudaSharedMemBankSizeEightByte = 2 };

#define cudaHostAllocDefault 0x00
#define cudaHostAllocPortable 0x01
#define cudaHostAllocMapped 0x02
#define cudaHostAllocWriteCombined 0x04
#define cudaHostRegisterDefault 0x00
#define cudaHostRegisterPortable 0x01
#define cudaHostRegisterMapped 0x02
#define cudaDeviceScheduleAuto 0x00
#define cudaDeviceScheduleSpin 0x01
#define cudaDeviceScheduleYield 0x02
#define cudaDeviceScheduleBlockingSync 0x04
#define cudaDeviceBlockingSync 0x04
#define cudaDeviceMapHost 0x08
#define cudaDeviceLmemResizeToMax 0x10
#define cudaDeviceSyncMemops 0x80
#define cudaStreamDefault 0x00
#define cudaStreamNonBlocking 0x01
#define cudaEventDefault 0x00
#define cudaEventBlockingSync 0x01
#define cudaEventDisableTiming 0x02
#define cudaMemAttachGlobal 0x01
#define cudaMemAttachHost 0x02
#define cudaMemAttachSingle 0x04
#define cudaCpuDeviceId (-1)

typedef struct S2CEvent* cudaEvent_t;
typedef struct S2CStream* cudaStream_t;
typedef void (*cudaHostFn_t)(void* userData);
typedef void (*cudaStreamCallback_t)(cudaStream_t stream, cudaError_t status, void* userData);

// Per-kernel limits. maxThreadsPerBlock is the GPU's limit: the runtime recompiles a kernel when a
// block needs more threads than its default build allows (see README).
struct cudaFuncAttributes {
    size_t sharedSizeBytes, constSizeBytes, localSizeBytes;
    int maxThreadsPerBlock, numRegs, ptxVersion, binaryVersion, cacheModeCA;
    int maxDynamicSharedSizeBytes, preferredShmemCarveout;
};

// Fields CUDA reports but Metal does not are filled with nominal values; see README.
struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;       // Metal's recommended working set (memory is shared with the CPU)
    size_t sharedMemPerBlock;    // threadgroup memory per threadgroup
    int regsPerBlock;
    int warpSize;                // nominal 32
    size_t memPitch;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int clockRate;               // nominal (kHz)
    size_t totalConstMem;
    int major, minor;            // nominal compute capability 5.3
    size_t textureAlignment;
    int deviceOverlap;
    int multiProcessorCount;     // nominal
    int kernelExecTimeoutEnabled;
    int integrated;
    int canMapHostMemory;
    int computeMode;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID, pciDeviceID, pciDomainID;
    int asyncEngineCount;
    int unifiedAddressing;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int maxThreadsPerMultiProcessor;
    int managedMemory;
    int concurrentManagedAccess;
    int cooperativeLaunch;
    int persistingL2CacheMaxSize;
    int accessPolicyMaxWindowSize;
    int pageableMemoryAccess;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    // w14: what deviceQuery prints (Metal's limits)
    int maxTexture1D, maxTexture2D[2], maxTexture3D[3], maxTexture1DLayered[2], maxTexture2DLayered[3];
    size_t surfaceAlignment, sharedMemPerMultiprocessor;
    int cooperativeMultiDeviceLaunch, computePreemptionSupported;
};

// w14: one GPU per program, so no peer access (the cuda-samples that need two GPUs say so and stop)
enum cudaDeviceP2PAttr {
    cudaDevP2PAttrPerformanceRank = 1,
    cudaDevP2PAttrAccessSupported = 2,
    cudaDevP2PAttrNativeAtomicSupported = 3,
    cudaDevP2PAttrCudaArrayAccessSupported = 4,
};

// MARK: - Runtime API

// w14: peer access between GPUs (one GPU per program here, so never possible)
cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice);
cudaError_t cudaDeviceGetP2PAttribute(int* value, cudaDeviceP2PAttr attr, int srcDevice, int dstDevice);
cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags);
cudaError_t cudaDeviceDisablePeerAccess(int peerDevice);

cudaError_t cudaMalloc(void** devPtr, size_t size);
template <class T> cudaError_t cudaMalloc(T** devPtr, size_t size) { return cudaMalloc((void**)(devPtr), size); }
cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int flags = cudaMemAttachGlobal);
template <class T> cudaError_t cudaMallocManaged(T** devPtr, size_t size, unsigned int flags = cudaMemAttachGlobal) {
    return cudaMallocManaged((void**)(devPtr), size, flags);
}
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMallocHost(void** ptr, size_t size);
template <class T> cudaError_t cudaMallocHost(T** ptr, size_t size) { return cudaMallocHost((void**)(ptr), size); }
template <class T> cudaError_t cudaMallocHost(T** ptr, size_t size, unsigned int) { return cudaMallocHost((void**)(ptr), size); }
cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags);
template <class T> cudaError_t cudaHostAlloc(T** ptr, size_t size, unsigned int flags) {
    return cudaHostAlloc((void**)(ptr), size, flags);
}
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags);
cudaError_t cudaHostUnregister(void* ptr);
cudaError_t cudaHostGetDevicePointer(void** devPtr, void* hostPtr, unsigned int flags);
template <class T> cudaError_t cudaHostGetDevicePointer(T** devPtr, void* hostPtr, unsigned int flags) {
    return cudaHostGetDevicePointer((void**)(devPtr), hostPtr, flags);
}
cudaError_t cudaMemGetInfo(size_t* free, size_t* total);

// Unified-memory hints. CPU and GPU share memory on these Macs, so there is nothing to move or advise.
enum cudaMemLocationType { cudaMemLocationTypeInvalid = 0, cudaMemLocationTypeDevice = 1, cudaMemLocationTypeHost = 2, cudaMemLocationTypeDeviceLocalityDomain = 5 /* w15 */ };
struct cudaMemLocation {   // w15: CUDA 13 adds .localized (a locality domain), in a union with .id
    cudaMemLocationType type;
    union { int id; struct { unsigned char deviceId, localityDomainId; unsigned short reserved; } localized; };
};
enum cudaMemoryAdvise {
    cudaMemAdviseSetReadMostly = 1, cudaMemAdviseUnsetReadMostly = 2,
    cudaMemAdviseSetPreferredLocation = 3, cudaMemAdviseUnsetPreferredLocation = 4,
    cudaMemAdviseSetAccessedBy = 5, cudaMemAdviseUnsetAccessedBy = 6,
};
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, cudaMemLocation, unsigned int, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, int, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaMemAdvise(const void*, size_t, cudaMemoryAdvise, cudaMemLocation) { return cudaSuccess; }
inline cudaError_t cudaMemAdvise(const void*, size_t, cudaMemoryAdvise, int) { return cudaSuccess; }
inline cudaError_t cudaStreamAttachMemAsync(cudaStream_t, void*, size_t = 0, unsigned int = cudaMemAttachSingle) { return cudaSuccess; }

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream = nullptr);
// w14: one GPU: a copy between devices is an ordinary copy (CUDA lets the devices be the same one)
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int, const void* src, int, size_t count, cudaStream_t stream = nullptr) {
    return cudaMemcpyAsync(dst, src, count, cudaMemcpyDefault, stream);
}
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
inline cudaError_t cudaMemcpyPeer(void* dst, int, const void* src, int, size_t count) { return cudaMemcpy(dst, src, count, cudaMemcpyDefault); }
cudaError_t cudaMemset(void* devPtr, int value, size_t count);
cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr);

// __constant__ and __device__ variables live on the host side too (see s2cc), so symbol copies are plain copies.
template <class T>
cudaError_t cudaMemcpyToSymbol(const T& symbol, const void* src, size_t count, size_t offset = 0,
                               cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    return cudaMemcpy(reinterpret_cast<char*>(const_cast<T*>(&symbol)) + offset, src, count, kind);
}
template <class T>
cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t count, size_t offset = 0,
                                 cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    return cudaMemcpy(dst, reinterpret_cast<const char*>(&symbol) + offset, count, kind);
}
template <class T>
cudaError_t cudaMemcpyToSymbolAsync(const T& symbol, const void* src, size_t count, size_t offset = 0,
                                    cudaMemcpyKind kind = cudaMemcpyHostToDevice, cudaStream_t = nullptr) {
    return cudaMemcpyToSymbol(symbol, src, count, offset, kind);
}
template <class T> cudaError_t cudaGetSymbolAddress(void** devPtr, const T& symbol) {
    *devPtr = const_cast<T*>(&symbol);
    return cudaSuccess;
}
template <class T> cudaError_t cudaGetSymbolSize(size_t* size, const T&) {
    *size = sizeof(T);
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize();
cudaError_t cudaThreadSynchronize();
cudaError_t cudaDeviceReset();
cudaError_t cudaThreadExit();
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
const char* cudaGetErrorString(cudaError_t error);
const char* cudaGetErrorName(cudaError_t error);

cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDeviceFlags(unsigned int flags);
cudaError_t cudaGetDeviceFlags(unsigned int* flags);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device);
cudaError_t cudaDriverGetVersion(int* version);
cudaError_t cudaRuntimeGetVersion(int* version);
cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache config);
cudaError_t cudaDeviceSetSharedMemConfig(cudaSharedMemConfig config);
template <class F> cudaError_t cudaFuncSetCacheConfig(F*, cudaFuncCache) { return cudaSuccess; }
// w17a: cudaFuncSetAttribute (the tensor core samples ask for more dynamic shared memory; Metal's limit is the
// device's, which cudaGetDeviceProperties already reports, so the request changes nothing).
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8, cudaFuncAttributePreferredSharedMemoryCarveout = 9,
                         cudaFuncAttributeRequiredClusterWidth = 10, cudaFuncAttributeRequiredClusterHeight = 11,
                         cudaFuncAttributeRequiredClusterDepth = 12, cudaFuncAttributeNonPortableClusterSizeAllowed = 13,
                         cudaFuncAttributeClusterSchedulingPolicyPreference = 14, cudaFuncAttributeMax };
template <class F> cudaError_t cudaFuncSetAttribute(F*, cudaFuncAttribute, int) { return cudaSuccess; }
inline cudaError_t cudaFuncSetAttribute(const void*, cudaFuncAttribute, int) { return cudaSuccess; }
template <class F> cudaError_t cudaFuncSetSharedMemConfig(F*, cudaSharedMemConfig) { return cudaSuccess; }
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func);
template <class F> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, F* func) {
    return cudaFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}

cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
inline cudaError_t cudaEventCreate(cudaEvent_t* event, unsigned int flags) { return cudaEventCreateWithFlags(event, flags); }   // w14
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr);
cudaError_t cudaEventQuery(cudaEvent_t event);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t event);

namespace s2c { namespace cpu { bool active(); bool cpuOnly(const void* f); bool markCpuOnly(const void* f); } }   // w15k: cpuOnly
// Occupancy: Metal does not report per-kernel occupancy, so these suggest safe, typical values. In CPU
// mode a "multiprocessor" is a worker thread, which runs one block at a time.
template <class F>
cudaError_t cudaOccupancyMaxPotentialBlockSize(int* minGridSize, int* blockSize, F, size_t = 0, int blockSizeLimit = 0) {
    int b = blockSizeLimit > 0 && blockSizeLimit < 512 ? blockSizeLimit : 512;
    if (blockSize) *blockSize = b;
    if (minGridSize) *minGridSize = 8 * (2048 / b);
    return cudaSuccess;
}
template <class F>
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, F f, int blockSize, size_t = 0) {
    const bool cpu = s2c::cpu::active() || s2c::cpu::cpuOnly((const void*)f);   // w15k: also a kernel that runs on the CPU in GPU mode
    if (numBlocks) *numBlocks = blockSize <= 0 ? 0 : cpu ? 1 : (2048 / blockSize > 0 ? 2048 / blockSize : 1);
    return cudaSuccess;
}

cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t value);
cudaError_t cudaDeviceGetLimit(size_t* value, cudaLimit limit);
cudaError_t cudaCtxResetPersistingL2Cache();
cudaError_t cudaStreamSetAttribute(cudaStream_t stream, cudaStreamAttrID attr, const cudaStreamAttrValue* value);
cudaError_t cudaStreamGetAttribute(cudaStream_t stream, cudaStreamAttrID attr, cudaStreamAttrValue* value);

cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream);
template <class T> cudaError_t cudaMallocAsync(T** devPtr, size_t size, cudaStream_t stream) {
    return cudaMallocAsync((void**)(devPtr), size, stream);
}
cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream);
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int device);
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value);
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value);
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t minBytesToKeep);

cudaError_t cudaStreamCreate(cudaStream_t* stream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags);
cudaError_t cudaStreamQuery(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
// These wait for the work queued before them, then call the function on the calling thread.
cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData);
cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int flags);

// MARK: - Used by code that s2cc generates

namespace s2c {

/// Registers the Metal source translated from one .cu file, with the format strings of its device printf calls.
struct Program {
    Program(const char* metalSource, const char* cuFile, const char* const* printfFormats = nullptr);
};

/// Stores the <<<grid, block, sharedMem, stream>>> configuration for the next kernel call.
void config(dim3 grid, dim3 block, size_t sharedMem = 0, cudaStream_t stream = nullptr);
/// The same for cudaLaunchCooperativeKernel (s2cc rewrites it): in CPU mode the grid may then wait at
/// grid.sync(), so all its blocks must run at once (at most one per CPU worker thread).
void configCooperative(dim3 grid, dim3 block, size_t sharedMem = 0, cudaStream_t stream = nullptr);

/// w31gx: `pretty` (__PRETTY_FUNCTION__) with the values of its template arguments ("... [T = vec]") as the GPU code writes
/// them. `names` is "half=halF;vec=::vec;": another name, or `::` before one that stands alone.
const char* gpuNames(const char* pretty, const char* names);   // the text stays until this thread's next call

/// One kernel launch: arguments are added in Metal parameter order, then run() queues the dispatch.
/// For template kernels, `prettyFunction` (the host function's __PRETTY_FUNCTION__) carries the
/// template arguments, which are substituted into `signature` to instantiate the Metal kernel.
class Launch {
public:
    Launch(const char* kernel, const char* signature, const char* prettyFunction, const char* templateParams);
    ~Launch();
    void ptr(const volatile void* p);
    void val(const void* data, size_t size);
    void constant(const void* data, size_t size);
    void printfBuffer(bool output = true);   // the kernel calls printf (or only has loop guards: output = false,
                                             // a small buffer): bind the buffer and print its records afterwards
    void clockTicker();
    void waitsForHost();   // w15i: the kernel spins on a value the host writes after the launch: hold it until the next wait
    void cpuFallback();     // w12: if this GPU cannot build the kernel, run() does nothing and fallBackToCpu() says so
    bool fallBackToCpu();   // w12: true when the CPU version must run instead (s2cc calls it, then waits)    // w12: the kernel reads clock(): a ticker in one more column of threadgroups
    void emuErrBuffer();   // warp operations, no printf buffer: in the warp emulation, a buffer for its reports
    void warp32();         // the kernel uses warp-level operations: run it with 32-wide SIMD groups
    void coarsenable();    // w15v: s2cc wrote an S2C_COARSEN version: a block too big for one threadgroup may run with
                           // each GPU thread doing several of its threads, between the barriers
    void threadsApart();   // no thread of the kernel works with another (no shared memory, barrier or warp operation):
                           // a block too big for one threadgroup may run as several (S2C_SPLIT)
    void run();
    bool configAgain();    // waits for this launch; if it worked, the next Launch uses its configuration (a kernel
                           // cut at grid.sync(), see s2cc); if not, returns false and leaves the error

    struct Impl;

private:
    Impl* impl;
};

/// Storage for a __device__ variable in GPU-visible memory, optionally initialized.
void* deviceGlobalBytes(size_t size, const void* init);
template <class T> T& deviceGlobal(const T* init) { return *static_cast<T*>(deviceGlobalBytes(sizeof(T), init)); }

/// w31gy: `s2cc -devices=N` (CPU mode only): the program sees N devices of one kind. Each has its own queue and worker threads
/// (kernels on two devices run at the same time, and may wait for each other), its own __device__ and __constant__ variables, its
/// own default memory pool; all share this computer's CPU and memory. Without the option there is one device, as before.
constexpr int kMaxDevices = 8;
extern thread_local int deviceNow;   // on a host thread: the one cudaSetDevice chose; on a worker thread: the kernel's
struct Devices { explicit Devices(int n); };
constexpr size_t deviceStride(size_t size) { return (size + 16383) / 16384 * 16384; }   // whole pages, on every Mac
void* deviceGlobalCopies(size_t size, const void* init, int devices);
template <class T> T& deviceGlobals(int devices, const T* init) { return *static_cast<T*>(deviceGlobalCopies(sizeof(T), init, devices)); }
template <class T> T& onDevice(T& first) {
    return *reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(std::addressof(first)) + size_t(deviceNow) * deviceStride(sizeof(T)));
}
#if defined(S2C_DEVICES) && S2C_DEVICES > 1
namespace { const Devices s2cDevicesOfThisFile(S2C_DEVICES); }
#endif

}  // namespace s2c

#include "s2c_texture.h"   // CUDA arrays, pitched memory, texture objects
#include "s2c_graph.h"     // CUDA Graphs, 3D copies, cudaLaunchKernel
#include "s2c_ipc.h"       // memory and events shared between processes
#define __tile_global__ __global__   // w14: CUDA Tile (s2cc launches it with one thread per block)
