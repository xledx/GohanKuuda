// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim (w14): a small part of CUDA's driver API (cuda.h), on top of the SSD2CUDA runtime.
// One GPU: contexts are records only (create, push, pop and destroy keep a per-thread stack); a module reads nothing
// (the kernels are built into the program, cuModuleGetFunction finds them by name); memory is cudaMalloc's.
#pragma once
#include "s2c_runtime.h"
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#define __cuda_cuda_h__ 1
#ifndef CUDA_VERSION
#define CUDA_VERSION 13000
#endif
#define CUDAAPI

typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef cudaStream_t CUstream;
typedef cudaEvent_t CUevent;
struct CUctx_st { CUdevice dev; };
#include <s2c_rtc.h>   // w20n
struct CUmod_st { std::shared_ptr<s2c::rtc::Module> made; };   // w20n: null: the kernels built into the program
struct CUfunc_st { const void* func; std::string name; };
typedef CUctx_st* CUcontext;
typedef CUmod_st* CUmodule;
typedef CUfunc_st* CUfunction;
typedef struct CUctxCreateParams_st { void* execAffinityParams; int numExecAffinityParams; void* cigParams; } CUctxCreateParams;
typedef size_t (*CUoccupancyB2DSize)(int blockSize);

typedef enum cudaError_enum {
    CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2, CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_DEINITIALIZED = 4, CUDA_ERROR_NO_DEVICE = 100, CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_IMAGE = 200, CUDA_ERROR_INVALID_CONTEXT = 201, CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_FOUND = 500, CUDA_ERROR_LAUNCH_FAILED = 719, CUDA_ERROR_NOT_SUPPORTED = 801, CUDA_ERROR_UNKNOWN = 999
} CUresult;

typedef enum CUdevice_attribute_enum {
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y = 3,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z = 4, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = 5, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y = 6,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z = 7, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8,
    CU_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_BLOCK = 8, CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY = 9, CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10,
    CU_DEVICE_ATTRIBUTE_MAX_PITCH = 11, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12, CU_DEVICE_ATTRIBUTE_REGISTERS_PER_BLOCK = 12,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13, CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT = 14, CU_DEVICE_ATTRIBUTE_GPU_OVERLAP = 15,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT = 17, CU_DEVICE_ATTRIBUTE_INTEGRATED = 18,
    CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19, CU_DEVICE_ATTRIBUTE_COMPUTE_MODE = 20,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH = 21, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH = 22,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT = 23, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH = 24,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT = 25, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH = 26,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH = 27, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT = 28,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS = 29, CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT = 30,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS = 31, CU_DEVICE_ATTRIBUTE_ECC_ENABLED = 32, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33,
    CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34, CU_DEVICE_ATTRIBUTE_TCC_DRIVER = 35, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36,
    CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40,
    CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41, CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH = 42,
    CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS = 43, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = 50,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY = 83, CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED = 86,
    CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS = 89, CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED = 90,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 95, CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH = 96,
    CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED = 115,
    CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 99, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED = 102,   // w15
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED = 103, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED = 104,   // ipc
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED = 105, CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES = 119,
    CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT = 150, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT = 151
} CUdevice_attribute;

typedef enum CUcomputemode_enum { CU_COMPUTEMODE_DEFAULT = 0, CU_COMPUTEMODE_PROHIBITED = 2, CU_COMPUTEMODE_EXCLUSIVE_PROCESS = 3 } CUcomputemode;
typedef enum CUjit_option_enum {
    CU_JIT_MAX_REGISTERS = 0, CU_JIT_THREADS_PER_BLOCK = 1, CU_JIT_WALL_TIME = 2, CU_JIT_INFO_LOG_BUFFER = 3,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4, CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6,
    CU_JIT_OPTIMIZATION_LEVEL = 7, CU_JIT_TARGET_FROM_CUCONTEXT = 8, CU_JIT_TARGET = 9, CU_JIT_FALLBACK_STRATEGY = 10,
    CU_JIT_GENERATE_DEBUG_INFO = 11, CU_JIT_LOG_VERBOSE = 12
} CUjit_option;
#define CU_LAUNCH_PARAM_END ((void*)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER ((void*)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE ((void*)0x02)
#define CU_CTX_SCHED_AUTO 0x00
#define CU_CTX_SCHED_SPIN 0x01
#define CU_CTX_SCHED_YIELD 0x02
#define CU_CTX_SCHED_BLOCKING_SYNC 0x04
#define CU_CTX_MAP_HOST 0x08
#define CU_STREAM_DEFAULT 0x0
#define CU_STREAM_NON_BLOCKING 0x1

namespace s2c { namespace drv {
inline CUresult fromRuntime(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return CUDA_SUCCESS;
        case cudaErrorInvalidValue: return CUDA_ERROR_INVALID_VALUE;
        case cudaErrorMemoryAllocation: return CUDA_ERROR_OUT_OF_MEMORY;
        case cudaErrorInvalidDevice: return CUDA_ERROR_INVALID_DEVICE;
        case cudaErrorNotSupported: return CUDA_ERROR_NOT_SUPPORTED;
        default: return CUDA_ERROR_UNKNOWN;
    }
}
inline std::vector<CUcontext>& stack() { static thread_local std::vector<CUcontext> s; return s; }
} }

inline CUresult cuInit(unsigned int) { int n = 0; return s2c::drv::fromRuntime(cudaGetDeviceCount(&n)); }
inline CUresult cuDriverGetVersion(int* v) { return s2c::drv::fromRuntime(cudaDriverGetVersion(v)); }
inline CUresult cuDeviceGetCount(int* n) { return s2c::drv::fromRuntime(cudaGetDeviceCount(n)); }
inline CUresult cuDeviceGet(CUdevice* d, int ordinal) {
    int n = 0;
    cudaGetDeviceCount(&n);
    if (!d || ordinal < 0 || ordinal >= n) return CUDA_ERROR_INVALID_DEVICE;
    *d = ordinal;
    return CUDA_SUCCESS;
}
inline CUresult cuDeviceGetName(char* name, int len, CUdevice d) {
    cudaDeviceProp p;
    if (cudaError_t e = cudaGetDeviceProperties(&p, d)) return s2c::drv::fromRuntime(e);
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    std::strncpy(name, p.name, size_t(len) - 1);
    name[len - 1] = 0;
    return CUDA_SUCCESS;
}
inline CUresult cuDeviceTotalMem(size_t* bytes, CUdevice d) {
    cudaDeviceProp p;
    if (cudaError_t e = cudaGetDeviceProperties(&p, d)) return s2c::drv::fromRuntime(e);
    *bytes = p.totalGlobalMem;
    return CUDA_SUCCESS;
}
#define cuDeviceTotalMem_v2 cuDeviceTotalMem
inline CUresult cuDeviceGetAttribute(int* v, CUdevice_attribute a, CUdevice d) {
    if (!v) return CUDA_ERROR_INVALID_VALUE;
    cudaDeviceProp p;
    if (cudaError_t e = cudaGetDeviceProperties(&p, d)) return s2c::drv::fromRuntime(e);
    switch (a) {   // the ones cudaDeviceGetAttribute does not answer
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH: *v = p.maxTexture1D; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH: *v = p.maxTexture2D[0]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT: *v = p.maxTexture2D[1]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH: *v = p.maxTexture3D[0]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT: *v = p.maxTexture3D[1]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH: *v = p.maxTexture3D[2]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH: *v = p.maxTexture2DLayered[0]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT: *v = p.maxTexture2DLayered[1]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS: *v = p.maxTexture2DLayered[2]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH: *v = p.maxTexture1DLayered[0]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS: *v = p.maxTexture1DLayered[1]; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT: *v = int(p.surfaceAlignment); return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_TCC_DRIVER: *v = 0; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: *v = p.asyncEngineCount; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: *v = p.pciDomainID; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED: *v = p.computePreemptionSupported; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: *v = p.cooperativeMultiDeviceLaunch; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED: *v = 1; return CUDA_SUCCESS;   // w15 (below)
        case CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED: *v = 0; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED: *v = s2c::vm::real(); return CUDA_SUCCESS;   // ipc
        case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED: case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED: *v = 0; return CUDA_SUCCESS;
        case CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT: case CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT: *v = 0; return CUDA_SUCCESS;
        default: return s2c::drv::fromRuntime(cudaDeviceGetAttribute(v, cudaDeviceAttr(int(a)), d));
    }
}
inline CUresult cuDeviceCanAccessPeer(int* can, CUdevice a, CUdevice b) { return s2c::drv::fromRuntime(cudaDeviceCanAccessPeer(can, a, b)); }

inline CUresult cuCtxCreate(CUcontext* c, CUctxCreateParams*, unsigned int, CUdevice d) {
    if (!c) return CUDA_ERROR_INVALID_VALUE;
    if (cudaError_t e = cudaSetDevice(d)) return s2c::drv::fromRuntime(e);
    *c = new CUctx_st{d};
    s2c::drv::stack().push_back(*c);
    return CUDA_SUCCESS;
}
inline CUresult cuCtxDestroy(CUcontext c) {
    if (!c) return CUDA_ERROR_INVALID_CONTEXT;
    cudaDeviceSynchronize();
    auto& s = s2c::drv::stack();
    for (size_t i = s.size(); i-- > 0;) if (s[i] == c) s.erase(s.begin() + long(i));
    delete c;
    return CUDA_SUCCESS;
}
inline CUresult cuCtxPushCurrent(CUcontext c) {
    if (!c) return CUDA_ERROR_INVALID_CONTEXT;
    s2c::drv::stack().push_back(c);
    return s2c::drv::fromRuntime(cudaSetDevice(c->dev));
}
inline CUresult cuCtxPopCurrent(CUcontext* c) {
    auto& s = s2c::drv::stack();
    if (s.empty()) return CUDA_ERROR_INVALID_CONTEXT;
    if (c) *c = s.back();
    s.pop_back();
    if (!s.empty()) cudaSetDevice(s.back()->dev);   // w31gy
    return CUDA_SUCCESS;
}
inline CUresult cuCtxGetCurrent(CUcontext* c) { if (!c) return CUDA_ERROR_INVALID_VALUE; *c = s2c::drv::stack().empty() ? nullptr : s2c::drv::stack().back(); return CUDA_SUCCESS; }
inline CUresult cuCtxSetCurrent(CUcontext c) {
    auto& s = s2c::drv::stack();
    if (!s.empty()) s.pop_back();
    if (c) s.push_back(c);
    return c ? s2c::drv::fromRuntime(cudaSetDevice(c->dev)) : CUDA_SUCCESS;
}
inline CUresult cuCtxGetDevice(CUdevice* d) { int v = 0; cudaError_t e = cudaGetDevice(&v); if (d) *d = v; return s2c::drv::fromRuntime(e); }
inline CUresult cuCtxSynchronize() { return s2c::drv::fromRuntime(cudaDeviceSynchronize()); }
#define cuCtxCreate_v4 cuCtxCreate
#define cuCtxDestroy_v2 cuCtxDestroy
#define cuCtxPopCurrent_v2 cuCtxPopCurrent
#define cuCtxPushCurrent_v2 cuCtxPushCurrent

// w20n: the text of nvrtc.h, cuLink* and nvJitLink.h is translated and loaded; any other data stands for the program's own kernels
inline CUresult cuModuleLoadData(CUmodule* m, const void* image) {
    if (!m) return CUDA_ERROR_INVALID_VALUE;
    std::shared_ptr<s2c::rtc::Module> made;
    if (s2c::rtc::isModule(image)) {
        std::string log;
        made = s2c::rtc::load(static_cast<const char*>(image), log);
        if (!made) { std::fprintf(stderr, "[ssd2cuda] cuModuleLoadData: %s\n", log.c_str()); return CUDA_ERROR_INVALID_IMAGE; }
    }
    *m = new CUmod_st{made};
    return CUDA_SUCCESS;
}
inline CUresult cuModuleLoad(CUmodule* m, const char* file) {
    std::stringstream text;
    if (file) { std::ifstream in(file, std::ios::binary); if (in) text << in.rdbuf(); }
    return cuModuleLoadData(m, text.str().c_str());
}
inline CUresult cuModuleLoadDataEx(CUmodule* m, const void* image, unsigned int, CUjit_option*, void**) { return cuModuleLoadData(m, image); }
inline CUresult cuModuleLoadFatBinary(CUmodule* m, const void* image) { return cuModuleLoadData(m, image); }

typedef enum CUjitInputType_enum {
    CU_JIT_INPUT_CUBIN = 0, CU_JIT_INPUT_PTX = 1, CU_JIT_INPUT_FATBINARY = 2, CU_JIT_INPUT_OBJECT = 3, CU_JIT_INPUT_LIBRARY = 4, CU_JIT_INPUT_NVVM = 5
} CUjitInputType;
struct CUlinkState_st {
    s2c::rtc::Source source;
    std::string image;
    bool any = false;
    char* log[2] = {nullptr, nullptr};   // info, error: the caller's buffers
    size_t room[2] = {0, 0};
    float* wall = nullptr;
    void say(int which, const std::string& t) { if (log[which] && room[which]) std::snprintf(log[which], room[which], "%s", t.c_str()); }
};
typedef CUlinkState_st* CUlinkState;
inline CUresult cuLinkCreate(unsigned int n, CUjit_option* options, void** values, CUlinkState* out) {
    if (!out || (n && (!options || !values))) return CUDA_ERROR_INVALID_VALUE;
    CUlinkState s = new CUlinkState_st;
    for (unsigned int i = 0; i < n; ++i) switch (options[i]) {
        case CU_JIT_WALL_TIME: s->wall = static_cast<float*>(values[i]); break;
        case CU_JIT_INFO_LOG_BUFFER: s->log[0] = static_cast<char*>(values[i]); break;
        case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: s->room[0] = reinterpret_cast<size_t>(values[i]) & 0xffffffffu; break;
        case CU_JIT_ERROR_LOG_BUFFER: s->log[1] = static_cast<char*>(values[i]); break;
        case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: s->room[1] = reinterpret_cast<size_t>(values[i]) & 0xffffffffu; break;
        default: break;
    }
    if (s->wall) *s->wall = 0;
    s->say(0, "");
    s->say(1, "");
    *out = s;
    return CUDA_SUCCESS;
}
inline CUresult cuLinkAddData(CUlinkState s, CUjitInputType, void* data, size_t size, const char* name, unsigned int, CUjit_option*, void**) {
    if (!s || !data) return CUDA_ERROR_INVALID_VALUE;
    const std::string text(static_cast<const char*>(data), strnlen(static_cast<const char*>(data), size));
    s2c::rtc::Source one;
    std::string why = "not a module made by s2c (real PTX and cubins cannot be loaded)";
    if (!one.unpack(text.c_str()) || !s->source.merge(one, why)) { s->say(1, std::string(name ? name : "input") + ": " + why); return CUDA_ERROR_INVALID_IMAGE; }
    s->any = true;
    return CUDA_SUCCESS;
}
inline CUresult cuLinkAddFile(CUlinkState s, CUjitInputType t, const char* file, unsigned int n, CUjit_option* o, void** v) {
    if (!s || !file) return CUDA_ERROR_INVALID_VALUE;
    std::ifstream in(file, std::ios::binary);
    if (!in) { s->say(1, std::string("cannot read ") + file); return CUDA_ERROR_NOT_FOUND; }
    std::stringstream text;
    text << in.rdbuf();
    std::string data = text.str();
    return cuLinkAddData(s, t, &data[0], data.size(), file, n, o, v);
}
inline CUresult cuLinkComplete(CUlinkState s, void** image, size_t* size) {
    if (!s || !image || !size || !s->any) return CUDA_ERROR_INVALID_VALUE;
    timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    s->image = s->source.pack();
    std::string log;
    const bool ok = bool(s2c::rtc::load(s->image, log));
    clock_gettime(CLOCK_MONOTONIC, &b);
    if (s->wall) *s->wall = float(double(b.tv_sec - a.tv_sec) * 1e3 + double(b.tv_nsec - a.tv_nsec) / 1e6);
    s->say(ok ? 0 : 1, log);
    if (!ok) return CUDA_ERROR_INVALID_IMAGE;
    *image = &s->image[0];
    *size = s->image.size() + 1;
    return CUDA_SUCCESS;
}
inline CUresult cuLinkDestroy(CUlinkState s) { delete s; return CUDA_SUCCESS; }
#define cuLinkCreate_v2 cuLinkCreate
#define cuLinkAddData_v2 cuLinkAddData
#define cuLinkAddFile_v2 cuLinkAddFile
inline CUresult cuModuleUnload(CUmodule m) { delete m; return CUDA_SUCCESS; }
inline CUresult cuModuleGetFunction(CUfunction* f, CUmodule m, const char* name) {
    if (!f || !m || !name) return CUDA_ERROR_INVALID_VALUE;
    if (m->made) {   // w20n
        const void* k = s2c::rtc::find(*m->made, name);
        if (!k) return CUDA_ERROR_NOT_FOUND;
        *f = new CUfunc_st{k, name};
        return CUDA_SUCCESS;
    }
    auto it = s2c::kernelNames().find(name);
    if (it == s2c::kernelNames().end()) return CUDA_ERROR_NOT_FOUND;
    *f = new CUfunc_st{it->second, name};
    return CUDA_SUCCESS;
}

inline CUresult cuMemAlloc(CUdeviceptr* p, size_t n) {
    if (!p) return CUDA_ERROR_INVALID_VALUE;
    void* v = nullptr;
    cudaError_t e = cudaMalloc(&v, n);
    *p = CUdeviceptr(reinterpret_cast<uintptr_t>(v));
    return s2c::drv::fromRuntime(e);
}
inline CUresult cuMemFree(CUdeviceptr p) { return s2c::drv::fromRuntime(cudaFree(reinterpret_cast<void*>(uintptr_t(p)))); }
inline CUresult cuMemAllocHost(void** p, size_t n) { return s2c::drv::fromRuntime(cudaMallocHost(p, n)); }
inline CUresult cuMemFreeHost(void* p) { return s2c::drv::fromRuntime(cudaFreeHost(p)); }
inline CUresult cuMemcpyHtoD(CUdeviceptr d, const void* h, size_t n) { return s2c::drv::fromRuntime(cudaMemcpy(reinterpret_cast<void*>(uintptr_t(d)), h, n, cudaMemcpyHostToDevice)); }
inline CUresult cuMemcpyDtoH(void* h, CUdeviceptr d, size_t n) { return s2c::drv::fromRuntime(cudaMemcpy(h, reinterpret_cast<void*>(uintptr_t(d)), n, cudaMemcpyDeviceToHost)); }
inline CUresult cuMemcpyDtoD(CUdeviceptr a, CUdeviceptr b, size_t n) { return s2c::drv::fromRuntime(cudaMemcpy(reinterpret_cast<void*>(uintptr_t(a)), reinterpret_cast<void*>(uintptr_t(b)), n, cudaMemcpyDeviceToDevice)); }
inline CUresult cuMemcpyHtoDAsync(CUdeviceptr d, const void* h, size_t n, CUstream s) { return s2c::drv::fromRuntime(cudaMemcpyAsync(reinterpret_cast<void*>(uintptr_t(d)), h, n, cudaMemcpyHostToDevice, s)); }
inline CUresult cuMemcpyDtoHAsync(void* h, CUdeviceptr d, size_t n, CUstream s) { return s2c::drv::fromRuntime(cudaMemcpyAsync(h, reinterpret_cast<void*>(uintptr_t(d)), n, cudaMemcpyDeviceToHost, s)); }
#define cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync
#define cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync
inline CUresult cuMemsetD8(CUdeviceptr d, unsigned char v, size_t n) { return s2c::drv::fromRuntime(cudaMemset(reinterpret_cast<void*>(uintptr_t(d)), v, n)); }
#define cuMemAlloc_v2 cuMemAlloc
#define cuMemFree_v2 cuMemFree
#define cuMemcpyHtoD_v2 cuMemcpyHtoD
#define cuMemcpyDtoH_v2 cuMemcpyDtoH

inline CUresult cuStreamCreate(CUstream* s, unsigned int flags) { return s2c::drv::fromRuntime(cudaStreamCreateWithFlags(s, flags)); }
inline CUresult cuStreamDestroy(CUstream s) { return s2c::drv::fromRuntime(cudaStreamDestroy(s)); }
inline CUresult cuStreamSynchronize(CUstream s) { return s2c::drv::fromRuntime(cudaStreamSynchronize(s)); }

inline CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                               unsigned shared, CUstream stream, void** params, void** extra) {
    if (!f) return CUDA_ERROR_INVALID_HANDLE;
    std::vector<void*> unpacked;
    if (!params && extra) {   // CU_LAUNCH_PARAM_BUFFER_POINTER, buf, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END
        char* buf = nullptr;
        size_t size = 0;
        for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
            if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) buf = static_cast<char*>(extra[i + 1]);
            else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) size = *static_cast<size_t*>(extra[i + 1]);
            else return CUDA_ERROR_INVALID_VALUE;
        }
        auto u = s2c::kernelUnpackers().find(f->func);
        if (!buf || u == s2c::kernelUnpackers().end()) return CUDA_ERROR_INVALID_VALUE;
        unpacked = u->second(buf, size);
        if (unpacked.empty() && size) return CUDA_ERROR_INVALID_VALUE;
        unpacked.push_back(nullptr);
        params = unpacked.data();
    }
    return s2c::drv::fromRuntime(cudaLaunchKernel(f->func, dim3(gx, gy, gz), dim3(bx, by, bz), params, shared, stream));
}
inline CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, CUfunction f, int blockSize, size_t dynamicShared) {
    if (!blocks || !f || blockSize <= 0) return CUDA_ERROR_INVALID_VALUE;
    return s2c::drv::fromRuntime(cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks, f->func, blockSize, dynamicShared));
}
inline CUresult cuOccupancyMaxPotentialBlockSize(int* minGrid, int* block, CUfunction, CUoccupancyB2DSize, size_t, int limit) {
    cudaDeviceProp p;
    if (cudaError_t e = cudaGetDeviceProperties(&p, 0)) return s2c::drv::fromRuntime(e);
    int b = p.maxThreadsPerBlock;
    if (limit > 0 && limit < b) b = limit;
    if (block) *block = b;
    if (minGrid) *minGrid = p.multiProcessorCount;
    return CUDA_SUCCESS;
}

inline CUresult cuGetErrorName(CUresult r, const char** s) {
    if (!s) return CUDA_ERROR_INVALID_VALUE;
    switch (r) {
        case CUDA_SUCCESS: *s = "CUDA_SUCCESS"; break;
        case CUDA_ERROR_INVALID_VALUE: *s = "CUDA_ERROR_INVALID_VALUE"; break;
        case CUDA_ERROR_OUT_OF_MEMORY: *s = "CUDA_ERROR_OUT_OF_MEMORY"; break;
        case CUDA_ERROR_NOT_INITIALIZED: *s = "CUDA_ERROR_NOT_INITIALIZED"; break;
        case CUDA_ERROR_INVALID_DEVICE: *s = "CUDA_ERROR_INVALID_DEVICE"; break;
        case CUDA_ERROR_INVALID_IMAGE: *s = "CUDA_ERROR_INVALID_IMAGE"; break;
        case CUDA_ERROR_INVALID_CONTEXT: *s = "CUDA_ERROR_INVALID_CONTEXT"; break;
        case CUDA_ERROR_INVALID_HANDLE: *s = "CUDA_ERROR_INVALID_HANDLE"; break;
        case CUDA_ERROR_NOT_FOUND: *s = "CUDA_ERROR_NOT_FOUND"; break;
        case CUDA_ERROR_NOT_SUPPORTED: *s = "CUDA_ERROR_NOT_SUPPORTED"; break;
        default: *s = "CUDA_ERROR_UNKNOWN"; break;
    }
    return CUDA_SUCCESS;
}
inline CUresult cuGetErrorString(CUresult r, const char** s) { return cuGetErrorName(r, s); }

// w15: textures of the driver API, on top of the runtime's (s2c_texture.h)
typedef cudaTextureObject_t CUtexObject;
typedef cudaSurfaceObject_t CUsurfObject;
typedef cudaArray_t CUarray;
typedef enum CUarray_format_enum {
    CU_AD_FORMAT_UNSIGNED_INT8 = 0x01, CU_AD_FORMAT_UNSIGNED_INT16 = 0x02, CU_AD_FORMAT_UNSIGNED_INT32 = 0x03,
    CU_AD_FORMAT_SIGNED_INT8 = 0x08, CU_AD_FORMAT_SIGNED_INT16 = 0x09, CU_AD_FORMAT_SIGNED_INT32 = 0x0a,
    CU_AD_FORMAT_HALF = 0x10, CU_AD_FORMAT_FLOAT = 0x20
} CUarray_format;
typedef struct CUDA_ARRAY_DESCRIPTOR_st { size_t Width; size_t Height; CUarray_format Format; unsigned int NumChannels; } CUDA_ARRAY_DESCRIPTOR;
typedef enum CUmemorytype_enum { CU_MEMORYTYPE_HOST = 1, CU_MEMORYTYPE_DEVICE = 2, CU_MEMORYTYPE_ARRAY = 3, CU_MEMORYTYPE_UNIFIED = 4 } CUmemorytype;
typedef struct CUDA_MEMCPY2D_st {
    size_t srcXInBytes, srcY; CUmemorytype srcMemoryType; const void* srcHost; CUdeviceptr srcDevice; CUarray srcArray; size_t srcPitch;
    size_t dstXInBytes, dstY; CUmemorytype dstMemoryType; void* dstHost; CUdeviceptr dstDevice; CUarray dstArray; size_t dstPitch;
    size_t WidthInBytes; size_t Height;
} CUDA_MEMCPY2D;
typedef enum CUresourcetype_enum {
    CU_RESOURCE_TYPE_ARRAY = 0, CU_RESOURCE_TYPE_MIPMAPPED_ARRAY = 1, CU_RESOURCE_TYPE_LINEAR = 2, CU_RESOURCE_TYPE_PITCH2D = 3
} CUresourcetype;
typedef struct CUDA_RESOURCE_DESC_st {
    CUresourcetype resType;
    union {
        struct { CUarray hArray; } array;
        struct { void* hMipmappedArray; } mipmap;
        struct { CUdeviceptr devPtr; CUarray_format format; unsigned int numChannels; size_t sizeInBytes; } linear;
        struct { CUdeviceptr devPtr; CUarray_format format; unsigned int numChannels; size_t width; size_t height; size_t pitchInBytes; } pitch2D;
        struct { int reserved[32]; } reserved;
    } res;
    unsigned int flags;
} CUDA_RESOURCE_DESC;
typedef enum CUaddress_mode_enum { CU_TR_ADDRESS_MODE_WRAP = 0, CU_TR_ADDRESS_MODE_CLAMP = 1, CU_TR_ADDRESS_MODE_MIRROR = 2, CU_TR_ADDRESS_MODE_BORDER = 3 } CUaddress_mode;
typedef enum CUfilter_mode_enum { CU_TR_FILTER_MODE_POINT = 0, CU_TR_FILTER_MODE_LINEAR = 1 } CUfilter_mode;
#define CU_TRSF_READ_AS_INTEGER 0x01
#define CU_TRSF_NORMALIZED_COORDINATES 0x02
#define CU_TRSF_SRGB 0x10
typedef struct CUDA_TEXTURE_DESC_st {
    CUaddress_mode addressMode[3]; CUfilter_mode filterMode; unsigned int flags; unsigned int maxAnisotropy;
    CUfilter_mode mipmapFilterMode; float mipmapLevelBias; float minMipmapLevelClamp; float maxMipmapLevelClamp;
    float borderColor[4]; int reserved[12];
} CUDA_TEXTURE_DESC;
typedef struct CUDA_RESOURCE_VIEW_DESC_st CUDA_RESOURCE_VIEW_DESC;

namespace s2c {
namespace drv {
inline bool floatFormat(CUarray_format f) { return f == CU_AD_FORMAT_FLOAT || f == CU_AD_FORMAT_HALF; }
inline cudaChannelFormatDesc channelOf(CUarray_format f, unsigned n) {
    int bits = 32;
    cudaChannelFormatKind k = cudaChannelFormatKindFloat;
    switch (f) {
        case CU_AD_FORMAT_UNSIGNED_INT8: bits = 8; k = cudaChannelFormatKindUnsigned; break;
        case CU_AD_FORMAT_UNSIGNED_INT16: bits = 16; k = cudaChannelFormatKindUnsigned; break;
        case CU_AD_FORMAT_UNSIGNED_INT32: bits = 32; k = cudaChannelFormatKindUnsigned; break;
        case CU_AD_FORMAT_SIGNED_INT8: bits = 8; k = cudaChannelFormatKindSigned; break;
        case CU_AD_FORMAT_SIGNED_INT16: bits = 16; k = cudaChannelFormatKindSigned; break;
        case CU_AD_FORMAT_SIGNED_INT32: bits = 32; k = cudaChannelFormatKindSigned; break;
        case CU_AD_FORMAT_HALF: bits = 16; k = cudaChannelFormatKindFloat; break;
        default: break;
    }
    return cudaCreateChannelDesc(bits, n > 1 ? bits : 0, n > 2 ? bits : 0, n > 3 ? bits : 0, k);
}
inline const void* memOf(CUmemorytype t, const void* host, CUdeviceptr dev) {
    return t == CU_MEMORYTYPE_HOST ? host : reinterpret_cast<const void*>(uintptr_t(dev));
}
inline cudaMemcpyKind kindOf(CUmemorytype src, CUmemorytype dst) {
    const bool sh = src == CU_MEMORYTYPE_HOST, dh = dst == CU_MEMORYTYPE_HOST;
    return sh && dh ? cudaMemcpyHostToHost : sh ? cudaMemcpyHostToDevice : dh ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
}
}  // namespace drv
}  // namespace s2c

inline CUresult cuArrayCreate(CUarray* a, const CUDA_ARRAY_DESCRIPTOR* d) {
    if (!a || !d || d->NumChannels < 1 || d->NumChannels > 4) return CUDA_ERROR_INVALID_VALUE;
    cudaChannelFormatDesc c = s2c::drv::channelOf(d->Format, d->NumChannels);
    return s2c::drv::fromRuntime(cudaMallocArray(a, &c, d->Width, d->Height));
}
inline CUresult cuArrayDestroy(CUarray a) { return s2c::drv::fromRuntime(cudaFreeArray(a)); }
inline CUresult cuMemcpy2D(const CUDA_MEMCPY2D* p) {
    if (!p) return CUDA_ERROR_INVALID_VALUE;
    const bool sa = p->srcMemoryType == CU_MEMORYTYPE_ARRAY, da = p->dstMemoryType == CU_MEMORYTYPE_ARRAY;
    if (sa && da) return CUDA_ERROR_NOT_SUPPORTED;
    if (da) {
        const char* src = static_cast<const char*>(s2c::drv::memOf(p->srcMemoryType, p->srcHost, p->srcDevice)) + p->srcY * p->srcPitch + p->srcXInBytes;
        return s2c::drv::fromRuntime(cudaMemcpy2DToArray(p->dstArray, p->dstXInBytes, p->dstY, src, p->srcPitch, p->WidthInBytes, p->Height,
                                                         s2c::drv::kindOf(p->srcMemoryType, CU_MEMORYTYPE_DEVICE)));
    }
    char* dst = const_cast<char*>(static_cast<const char*>(s2c::drv::memOf(p->dstMemoryType, p->dstHost, p->dstDevice))) + p->dstY * p->dstPitch + p->dstXInBytes;
    if (sa)
        return s2c::drv::fromRuntime(cudaMemcpy2DFromArray(dst, p->dstPitch, p->srcArray, p->srcXInBytes, p->srcY, p->WidthInBytes, p->Height,
                                                           s2c::drv::kindOf(CU_MEMORYTYPE_DEVICE, p->dstMemoryType)));
    const char* src = static_cast<const char*>(s2c::drv::memOf(p->srcMemoryType, p->srcHost, p->srcDevice)) + p->srcY * p->srcPitch + p->srcXInBytes;
    return s2c::drv::fromRuntime(cudaMemcpy2D(dst, p->dstPitch, src, p->srcPitch, p->WidthInBytes, p->Height,
                                              s2c::drv::kindOf(p->srcMemoryType, p->dstMemoryType)));
}
inline CUresult cuMemcpy2DUnaligned(const CUDA_MEMCPY2D* p) { return cuMemcpy2D(p); }
inline CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* p, CUstream s) {
    if (CUresult r = s2c::drv::fromRuntime(cudaStreamSynchronize(s))) return r;
    return cuMemcpy2D(p);
}
inline CUresult cuTexObjectCreate(CUtexObject* t, const CUDA_RESOURCE_DESC* r, const CUDA_TEXTURE_DESC* d, const CUDA_RESOURCE_VIEW_DESC* v) {
    if (!t || !r || !d) return CUDA_ERROR_INVALID_VALUE;
    if (v) return CUDA_ERROR_NOT_SUPPORTED;
    cudaResourceDesc rr;
    std::memset(&rr, 0, sizeof rr);
    bool isFloat = true;
    switch (r->resType) {
        case CU_RESOURCE_TYPE_ARRAY:
            rr.resType = cudaResourceTypeArray;
            rr.res.array.array = r->res.array.hArray;
            isFloat = r->res.array.hArray && r->res.array.hArray->desc.f == cudaChannelFormatKindFloat;
            break;
        case CU_RESOURCE_TYPE_LINEAR:
            rr.resType = cudaResourceTypeLinear;
            rr.res.linear.devPtr = reinterpret_cast<void*>(uintptr_t(r->res.linear.devPtr));
            rr.res.linear.desc = s2c::drv::channelOf(r->res.linear.format, r->res.linear.numChannels);
            rr.res.linear.sizeInBytes = r->res.linear.sizeInBytes;
            isFloat = s2c::drv::floatFormat(r->res.linear.format);
            break;
        case CU_RESOURCE_TYPE_PITCH2D:
            rr.resType = cudaResourceTypePitch2D;
            rr.res.pitch2D.devPtr = reinterpret_cast<void*>(uintptr_t(r->res.pitch2D.devPtr));
            rr.res.pitch2D.desc = s2c::drv::channelOf(r->res.pitch2D.format, r->res.pitch2D.numChannels);
            rr.res.pitch2D.width = r->res.pitch2D.width;
            rr.res.pitch2D.height = r->res.pitch2D.height;
            rr.res.pitch2D.pitchInBytes = r->res.pitch2D.pitchInBytes;
            isFloat = s2c::drv::floatFormat(r->res.pitch2D.format);
            break;
        default: return CUDA_ERROR_NOT_SUPPORTED;
    }
    cudaTextureDesc tt;
    std::memset(&tt, 0, sizeof tt);
    for (int i = 0; i < 3; ++i) tt.addressMode[i] = cudaTextureAddressMode(d->addressMode[i]);
    tt.filterMode = cudaTextureFilterMode(d->filterMode);
    // The driver API reads integer texels as normalized floats unless CU_TRSF_READ_AS_INTEGER.
    tt.readMode = isFloat || (d->flags & CU_TRSF_READ_AS_INTEGER) ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    tt.normalizedCoords = (d->flags & CU_TRSF_NORMALIZED_COORDINATES) ? 1 : 0;
    tt.sRGB = (d->flags & CU_TRSF_SRGB) ? 1 : 0;
    for (int i = 0; i < 4; ++i) tt.borderColor[i] = d->borderColor[i];
    tt.maxAnisotropy = d->maxAnisotropy;
    tt.mipmapFilterMode = cudaTextureFilterMode(d->mipmapFilterMode);
    tt.mipmapLevelBias = d->mipmapLevelBias;
    tt.minMipmapLevelClamp = d->minMipmapLevelClamp;
    tt.maxMipmapLevelClamp = d->maxMipmapLevelClamp;
    return s2c::drv::fromRuntime(cudaCreateTextureObject(t, &rr, &tt, nullptr));
}
inline CUresult cuTexObjectDestroy(CUtexObject t) { return s2c::drv::fromRuntime(cudaDestroyTextureObject(t)); }
inline CUresult cuSurfObjectCreate(CUsurfObject* s, const CUDA_RESOURCE_DESC* r) {
    if (!s || !r || r->resType != CU_RESOURCE_TYPE_ARRAY) return CUDA_ERROR_INVALID_VALUE;
    cudaResourceDesc rr;
    std::memset(&rr, 0, sizeof rr);
    rr.resType = cudaResourceTypeArray;
    rr.res.array.array = r->res.array.hArray;
    return s2c::drv::fromRuntime(cudaCreateSurfaceObject(s, &rr));
}
inline CUresult cuSurfObjectDestroy(CUsurfObject s) { return s2c::drv::fromRuntime(cudaDestroySurfaceObject(s)); }

// w15: virtual memory of the driver API. In CPU mode on macOS (s2c::vm::real(), s2c_ipc.h) mappings are real: an allocation
// can be mapped at several places and exported to other processes. Otherwise, as follows: reserving an address range allocates it (cudaMalloc); a physical allocation
// (cuMemCreate) only records its size; mapping checks that the range is reserved. One GPU, so any offset in the range
// works in kernels. Not as in CUDA: mapping one allocation at two places does not share its contents.
typedef unsigned long long CUmemGenericAllocationHandle;
typedef enum CUmemAllocationType_enum { CU_MEM_ALLOCATION_TYPE_INVALID = 0, CU_MEM_ALLOCATION_TYPE_PINNED = 1 } CUmemAllocationType;
typedef enum CUmemAllocationHandleType_enum {
    CU_MEM_HANDLE_TYPE_NONE = 0, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1, CU_MEM_HANDLE_TYPE_WIN32 = 2, CU_MEM_HANDLE_TYPE_WIN32_KMT = 4
} CUmemAllocationHandleType;
typedef enum CUmemLocationType_enum { CU_MEM_LOCATION_TYPE_INVALID = 0, CU_MEM_LOCATION_TYPE_DEVICE = 1, CU_MEM_LOCATION_TYPE_HOST = 2, CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN = 5 } CUmemLocationType;
typedef struct CUmemLocation_st {   // w15: .localized as in CUDA 13
    CUmemLocationType type;
    union { int id; struct { unsigned char deviceId, localityDomainId; unsigned short reserved; } localized; };
} CUmemLocation;
typedef enum CUmemAllocationCompType_enum { CU_MEM_ALLOCATION_COMP_NONE = 0, CU_MEM_ALLOCATION_COMP_GENERIC = 1 } CUmemAllocationCompType;
typedef struct CUmemAllocationProp_st {
    CUmemAllocationType type;
    CUmemAllocationHandleType requestedHandleTypes;
    CUmemLocation location;
    void* win32HandleMetaData;
    struct { unsigned char compressionType; unsigned char gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
} CUmemAllocationProp;
typedef enum CUmemAllocationGranularity_flags_enum { CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1 } CUmemAllocationGranularity_flags;
typedef enum CUmemAccess_flags_enum { CU_MEM_ACCESS_FLAGS_PROT_NONE = 0, CU_MEM_ACCESS_FLAGS_PROT_READ = 1, CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3 } CUmemAccess_flags;
typedef struct CUmemAccessDesc_st { CUmemLocation location; CUmemAccess_flags flags; } CUmemAccessDesc;

namespace s2c {
namespace drv {
struct VmAlloc { size_t size; CUmemAllocationProp prop; int fd = -1; };   // fd: the memory, with real mappings
inline std::map<CUdeviceptr, size_t>& reservations() { static std::map<CUdeviceptr, size_t> m; return m; }
inline bool reserved(CUdeviceptr p, size_t n) {
    auto& r = reservations();
    auto it = r.upper_bound(p);
    if (it == r.begin()) return false;
    --it;
    return p >= it->first && p + n <= it->first + it->second;
}
}  // namespace drv
}  // namespace s2c

inline CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp* prop, CUmemAllocationGranularity_flags) {
    if (!g || !prop) return CUDA_ERROR_INVALID_VALUE;
    *g = 64 * 1024;
    return CUDA_SUCCESS;
}
inline CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr, unsigned long long) {
    if (!ptr || !size) return CUDA_ERROR_INVALID_VALUE;
    void* p = nullptr;
    if (cudaError_t e = s2c::vm::real() ? s2c::vm::reserve(&p, size, alignment) : cudaMalloc(&p, size)) return s2c::drv::fromRuntime(e);
    *ptr = CUdeviceptr(uintptr_t(p));
    s2c::drv::reservations()[*ptr] = size;
    return CUDA_SUCCESS;
}
inline CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    auto& r = s2c::drv::reservations();
    auto it = r.find(ptr);
    if (it == r.end()) return CUDA_ERROR_INVALID_VALUE;
    if (s2c::vm::real()) {
        const CUresult e = s2c::drv::fromRuntime(s2c::vm::release(reinterpret_cast<void*>(uintptr_t(ptr)), size));
        if (e == CUDA_SUCCESS) r.erase(it);
        return e;
    }
    r.erase(it);
    return s2c::drv::fromRuntime(cudaFree(reinterpret_cast<void*>(uintptr_t(ptr))));
}
inline CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t size, const CUmemAllocationProp* prop, unsigned long long) {
    if (!h || !size || !prop) return CUDA_ERROR_INVALID_VALUE;
    int fd = -1;
    if (s2c::vm::real()) if (cudaError_t e = s2c::vm::create(&fd, size)) return s2c::drv::fromRuntime(e);
    *h = CUmemGenericAllocationHandle(uintptr_t(new s2c::drv::VmAlloc{size, *prop, fd}));
    return CUDA_SUCCESS;
}
inline CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
    if (!h) return CUDA_ERROR_INVALID_VALUE;
    s2c::drv::VmAlloc* a = reinterpret_cast<s2c::drv::VmAlloc*>(uintptr_t(h));
    s2c::vm::closeFd(a->fd);
    delete a;
    return CUDA_SUCCESS;
}
// ipc: to and from other processes, as a file descriptor (written to *(int*)out; given as (void*)(uintptr_t)descriptor)
inline CUresult cuMemExportToShareableHandle(void* out, CUmemGenericAllocationHandle h, CUmemAllocationHandleType type, unsigned long long flags) {
    if (!out || !h || flags) return CUDA_ERROR_INVALID_VALUE;
    const s2c::drv::VmAlloc* a = reinterpret_cast<s2c::drv::VmAlloc*>(uintptr_t(h));
    if (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR || !s2c::vm::real()) return CUDA_ERROR_NOT_SUPPORTED;
    if (!(a->prop.requestedHandleTypes & type) || a->fd < 0) return CUDA_ERROR_INVALID_VALUE;
    return s2c::drv::fromRuntime(s2c::vm::exportFd(static_cast<int*>(out), a->fd));
}
inline CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* h, void* osHandle, CUmemAllocationHandleType type) {
    if (!h) return CUDA_ERROR_INVALID_VALUE;
    if (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR || !s2c::vm::real()) return CUDA_ERROR_NOT_SUPPORTED;
    int fd = -1;
    size_t size = 0;
    if (cudaError_t e = s2c::vm::importFd(&fd, &size, int(intptr_t(osHandle)))) return s2c::drv::fromRuntime(e);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = type;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    *h = CUmemGenericAllocationHandle(uintptr_t(new s2c::drv::VmAlloc{size, prop, fd}));
    return CUDA_SUCCESS;
}
inline CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp* prop, CUmemGenericAllocationHandle h) {
    if (!prop || !h) return CUDA_ERROR_INVALID_VALUE;
    *prop = reinterpret_cast<s2c::drv::VmAlloc*>(uintptr_t(h))->prop;
    prop->allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_NONE;   // no compression here
    return CUDA_SUCCESS;
}
inline CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle h, unsigned long long) {
    if (!h) return CUDA_ERROR_INVALID_VALUE;
    const s2c::drv::VmAlloc* a = reinterpret_cast<s2c::drv::VmAlloc*>(uintptr_t(h));
    if (a->fd >= 0) return s2c::drv::fromRuntime(s2c::vm::map(reinterpret_cast<void*>(uintptr_t(ptr)), size, a->fd, offset, a->size));
    if (offset + size > a->size) return CUDA_ERROR_INVALID_VALUE;
    return s2c::drv::reserved(ptr, size) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
inline CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    if (s2c::vm::real()) return s2c::drv::fromRuntime(s2c::vm::unmap(reinterpret_cast<void*>(uintptr_t(ptr)), size));
    return s2c::drv::reserved(ptr, size) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
inline CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
    if (!desc && count) return CUDA_ERROR_INVALID_VALUE;
    if (s2c::vm::real()) return s2c::vm::mapped(reinterpret_cast<void*>(uintptr_t(ptr)), size) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
    return s2c::drv::reserved(ptr, size) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
inline CUresult cuCtxEnablePeerAccess(CUcontext, unsigned int) { return CUDA_SUCCESS; }   // one GPU
inline CUresult cuCtxDisablePeerAccess(CUcontext) { return CUDA_SUCCESS; }

// w15: CUDA 13's locality domains and green contexts, driver API (none here; see the runtime's in s2c_graph.h)
typedef cudaDevResource CUdevResource;
typedef cudaDevResourceDesc_t CUdevResourceDesc;
typedef cudaDevSmResourceGroupParams CU_DEV_SM_RESOURCE_GROUP_PARAMS;
typedef cudaExecutionContext_t CUgreenCtx;
typedef enum CUdevResourceType_enum { CU_DEV_RESOURCE_TYPE_INVALID = 0, CU_DEV_RESOURCE_TYPE_SM = 1 } CUdevResourceType;
#define CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID cudaDevSmResourceGroupLocalityDomainId
#define CU_GREEN_CTX_DEFAULT_STREAM 0x1
typedef enum CUpointer_attribute_enum { CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2, CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 3,
    CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL = 30 } CUpointer_attribute;
inline CUresult cuDeviceGetDevResource(CUdevice d, CUdevResource* r, CUdevResourceType t) {
    return s2c::drv::fromRuntime(cudaDeviceGetDevResource(d, r, cudaDevResourceType(int(t))));
}
inline CUresult cuStreamGetDevResource(CUstream s, CUdevResource* r, CUdevResourceType t) {
    return s2c::drv::fromRuntime(cudaStreamGetDevResource(s, r, cudaDevResourceType(int(t))));
}
inline CUresult cuDevSmResourceSplit(CUdevResource*, unsigned int, const CUdevResource*, CUdevResource*, unsigned int,
                                     CU_DEV_SM_RESOURCE_GROUP_PARAMS*) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuDevResourceGenerateDesc(CUdevResourceDesc*, CUdevResource*, unsigned int) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuGreenCtxCreate(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuGreenCtxStreamCreate(CUstream*, CUgreenCtx, unsigned int, int) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuGreenCtxDestroy(CUgreenCtx g) { return g ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS; }
inline CUresult cuPointerGetAttribute(void* data, CUpointer_attribute a, CUdeviceptr p) {
    if (!data) return CUDA_ERROR_INVALID_VALUE;
    cudaPointerAttributes at;
    if (cudaError_t e = cudaPointerGetAttributes(&at, reinterpret_cast<const void*>(uintptr_t(p)))) return s2c::drv::fromRuntime(e);
    switch (a) {
        case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: *static_cast<unsigned int*>(data) = at.type == cudaMemoryTypeHost ? 1u : at.type == cudaMemoryTypeUnregistered ? 0u : 2u; return CUDA_SUCCESS;
        case CU_POINTER_ATTRIBUTE_DEVICE_POINTER: *static_cast<CUdeviceptr*>(data) = CUdeviceptr(uintptr_t(at.devicePointer)); return CUDA_SUCCESS;
        case CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL: *static_cast<int*>(data) = at.localityDomainOrdinal; return CUDA_SUCCESS;
        default: return CUDA_ERROR_NOT_SUPPORTED;
    }
}
