// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA: CUDA Graphs (included by s2c_runtime.h; the work is done in s2c_runtime.cpp), 3D copies, and
// launching a kernel from its address (cudaLaunchKernel, graph kernel nodes).
//
// Written for SSD2CUDA from the CUDA Runtime API reference and the CUDA C++ Programming Guide ("CUDA Graphs").
// How it runs, and what differs from CUDA:
//   - A graph is a list of nodes. Nodes can only depend on nodes added before them, so that order already
//     respects every dependency; cudaGraphLaunch issues the nodes in that order to the stream, one after
//     another (CUDA may run independent nodes at the same time; the results are the same).
//   - Instantiating copies the graph, so changing the graph later does not change the executable graph,
//     as in CUDA. Kernel arguments and copy and memset parameters are copied when the node is added.
//   - Stream capture records cudaMemcpyAsync, cudaMemsetAsync, cudaMemcpy3DAsync, cudaLaunchHostFunc,
//     cudaStreamAddCallback and kernel launches issued to the capturing stream, in both modes. Events in a
//     capture (cudaEventRecord on a capturing stream, joining other streams into it) are not supported and
//     end the capture with cudaErrorStreamCaptureUnsupported.
//   - Kernels launched from their address must not be templates (s2cc registers each other kernel).
//   - Not provided: child-graph, event and memory-allocation nodes, conditional nodes, CUDA user objects.
//     Updating an executable graph (w15): cudaGraphExecKernelNodeSetParams, cudaGraphKernelNodeSetParams and
//     cudaGraphExecUpdate (a graph of the same shape) only.
#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <tuple>
#include <type_traits>
#include <utility>

// MARK: - 3D copies

struct cudaPos { size_t x, y, z; };
struct cudaPitchedPtr { void* ptr; size_t pitch, xsize, ysize; };
struct cudaExtent { size_t width, height, depth; };
inline cudaPos make_cudaPos(size_t x, size_t y, size_t z) { return {x, y, z}; }
inline cudaPitchedPtr make_cudaPitchedPtr(void* d, size_t p, size_t xsz, size_t ysz) { return {d, p, xsz, ysz}; }
inline cudaExtent make_cudaExtent(size_t w, size_t h, size_t d) { return {w, h, d}; }

/// With a linear pointer, extent.width is in bytes; with an array, in texels (as in CUDA).
struct cudaMemcpy3DParms {
    cudaArray_t srcArray;
    cudaPos srcPos;
    cudaPitchedPtr srcPtr;
    cudaArray_t dstArray;
    cudaPos dstPos;
    cudaPitchedPtr dstPtr;
    cudaExtent extent;
    cudaMemcpyKind kind;
};

cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p);
cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms* p, cudaStream_t stream = nullptr);

// MARK: - Graph types

typedef struct CUgraph_st* cudaGraph_t;
typedef struct CUgraphNode_st* cudaGraphNode_t;
typedef struct CUgraphExec_st* cudaGraphExec_t;
struct cudaGraphEdgeData { unsigned char from_port, to_port, type, reserved[5]; };

enum cudaGraphNodeType {
    cudaGraphNodeTypeKernel = 0,
    cudaGraphNodeTypeMemcpy = 1,
    cudaGraphNodeTypeMemset = 2,
    cudaGraphNodeTypeHost = 3,
    cudaGraphNodeTypeGraph = 4,
    cudaGraphNodeTypeEmpty = 5,
    cudaGraphNodeTypeWaitEvent = 6,
    cudaGraphNodeTypeEventRecord = 7,
    cudaGraphNodeTypeConditional = 13,   // w14
};
enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
};
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2,
};

struct cudaKernelNodeParams {
    void* func = nullptr;
    dim3 gridDim, blockDim;
    unsigned int sharedMemBytes = 0;
    void** kernelParams = nullptr;
    void** extra = nullptr;
};
typedef cudaKernelNodeParams cudaKernelNodeParamsV2;

struct cudaMemsetParams {
    void* dst;
    size_t pitch;
    unsigned int value, elementSize;   // elementSize 1, 2 or 4
    size_t width, height;              // width in elements
};
typedef cudaMemsetParams cudaMemsetParamsV2;

struct cudaHostNodeParams {
    cudaHostFn_t fn;
    void* userData;
};
struct cudaHostNodeParamsV2 {
    cudaHostFn_t fn;
    void* userData;
    unsigned int syncMode;
};

struct cudaMemcpyNodeParams {
    int flags;
    int reserved[3];
    cudaMemcpy3DParms copyParams;
};

/// w14: conditional nodes. A handle is the address of 4 bytes from cudaMalloc, which kernels set (cudaGraphSetConditional).
typedef unsigned long long cudaGraphConditionalHandle;
enum cudaGraphConditionalNodeType { cudaGraphCondTypeIf = 0, cudaGraphCondTypeWhile = 1, cudaGraphCondTypeSwitch = 2 };
enum { cudaGraphCondAssignDefault = 1 };
struct cudaConditionalNodeParams {
    cudaGraphConditionalHandle handle;
    cudaGraphConditionalNodeType type;
    unsigned int size;              // the number of body graphs
    cudaGraph_t* phGraph_out;       // the body graphs, made by cudaGraphAddNode
};
/// Kernels that run on the CPU set the value here; on the GPU, s2cc's prelude has its own.
inline void cudaGraphSetConditional(cudaGraphConditionalHandle handle, unsigned int value) {
    *reinterpret_cast<volatile unsigned int*>(static_cast<uintptr_t>(handle)) = value;
}
cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* handle, cudaGraph_t graph,
                                             unsigned int defaultLaunchValue = 0, unsigned int flags = 0);
enum cudaStreamUpdateCaptureDependenciesFlags { cudaStreamAddCaptureDependencies = 0, cudaStreamSetCaptureDependencies = 1 };
cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t* dependencies,
                                          const cudaGraphEdgeData* dependencyData, size_t numDependencies, cudaStreamCaptureMode mode);
cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id,
                                     cudaGraph_t* graph, const cudaGraphNode_t** dependencies,
                                     const cudaGraphEdgeData** edgeData, size_t* numDependencies);
cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id = nullptr,
                                     cudaGraph_t* graph = nullptr, const cudaGraphNode_t** dependencies = nullptr,
                                     size_t* numDependencies = nullptr);
cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* dependencies,
                                                const cudaGraphEdgeData* dependencyData, size_t numDependencies, unsigned int flags);
cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* dependencies, size_t numDependencies,
                                                unsigned int flags = 0);

/// The parameters of cudaGraphAddNode: a type and the matching member of the union.
struct cudaGraphNodeParams {
    cudaGraphNodeType type;
    int reserved0[3];
    union {
        long long reserved1[29] = {};
        cudaKernelNodeParamsV2 kernel;
        cudaMemcpyNodeParams memcpy;
        cudaMemsetParamsV2 memset;
        cudaHostNodeParamsV2 host;
        cudaConditionalNodeParams conditional;   // w14
    };
    long long reserved2;
};

// MARK: - Graphs

cudaError_t cudaGraphCreate(cudaGraph_t* graph, unsigned int flags);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
cudaError_t cudaGraphClone(cudaGraph_t* clone, cudaGraph_t original);
cudaError_t cudaGraphAddNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                             const cudaGraphEdgeData* edgeData, size_t numDeps, cudaGraphNodeParams* params);
cudaError_t cudaGraphAddNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps,
                             cudaGraphNodeParams* params);
cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                   size_t numDeps, const cudaKernelNodeParams* params);
cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                   size_t numDeps, const cudaMemcpy3DParms* params);
cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                     size_t numDeps, void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                   size_t numDeps, const cudaMemsetParams* params);
cudaError_t cudaGraphAddHostNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                 size_t numDeps, const cudaHostNodeParams* params);
cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps);
cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to,
                                     size_t numDependencies);
cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes);
cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numRootNodes);
cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType* type);

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags = 0);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, cudaGraphNode_t* errorNode,
                                 char* logBuffer, size_t bufferSize);
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags);
cudaError_t cudaGraphUpload(cudaGraphExec_t exec, cudaStream_t stream);
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec);
// w15: updating an executable graph (kernel nodes' parameters; a whole graph of the same shape)
enum cudaGraphExecUpdateResult {
    cudaGraphExecUpdateSuccess = 0x0, cudaGraphExecUpdateError = 0x1, cudaGraphExecUpdateErrorTopologyChanged = 0x2,
    cudaGraphExecUpdateErrorNodeTypeChanged = 0x3, cudaGraphExecUpdateErrorFunctionChanged = 0x4,
    cudaGraphExecUpdateErrorParametersChanged = 0x5, cudaGraphExecUpdateErrorNotSupported = 0x6,
    cudaGraphExecUpdateErrorUnsupportedFunctionChange = 0x7, cudaGraphExecUpdateErrorAttributesChanged = 0x8
};
struct cudaGraphExecUpdateResultInfo { cudaGraphExecUpdateResult result; cudaGraphNode_t errorNode; cudaGraphNode_t errorFromNode; };
cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaKernelNodeParams* params);
cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node, const cudaKernelNodeParams* params);
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphNode_t* errorNode,
                                cudaGraphExecUpdateResult* result);
cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo* info);

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph);
cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* status);

// MARK: - Launching a kernel from its address

namespace s2c {

/// Binds a launch of a kernel (the host function s2cc makes for it) to copies of its arguments.
using KernelBinder = std::function<std::function<void()>(void** args)>;
std::map<const void*, KernelBinder>& kernelRegistry();

template <class... A, size_t... I>
std::function<void()> bindKernel(void (*f)(A...), void** args, std::index_sequence<I...>) {
    std::tuple<std::decay_t<A>...> values(*static_cast<std::decay_t<A>*>(args[I])...);
    return [f, values]() { std::apply(f, values); };
}

/// s2cc calls this once for every kernel that is not a template, so its address can be launched.
template <class... A> bool registerKernel(void (*f)(A...)) {
    kernelRegistry()[reinterpret_cast<const void*>(f)] = [f](void** args) {
        return bindKernel(f, args, std::index_sequence_for<A...>{});
    };
    return true;
}

/// w14: kernels by name (the driver API's cuModuleGetFunction), and how to read their arguments from one packed buffer
/// (cuLaunchKernel's CU_LAUNCH_PARAM_BUFFER_POINTER: each argument at the next offset aligned for its type).
inline std::map<std::string, const void*>& kernelNames() { static std::map<std::string, const void*> m; return m; }
inline std::map<const void*, std::function<std::vector<void*>(char*, size_t)>>& kernelUnpackers() {
    static std::map<const void*, std::function<std::vector<void*>(char*, size_t)>> m;
    return m;
}
template <class... A> bool registerKernelNamed(const char* name, void (*f)(A...)) {
    kernelNames()[name] = reinterpret_cast<const void*>(f);
    kernelUnpackers()[reinterpret_cast<const void*>(f)] = [](char* buf, size_t size) {
        std::vector<void*> v;
        size_t off = 0;
        bool fits = true;
        auto one = [&](size_t al, size_t sz) {
            off = (off + al - 1) / al * al;
            if (off + sz > size) fits = false;
            v.push_back(buf + off);
            off += sz;
        };
        (one(alignof(std::decay_t<A>), sizeof(std::decay_t<A>)), ...);
        if (!fits) v.clear();
        return v;
    };
    return registerKernel(f);
}

/// The bound launch for `func` (an empty function when it is not a registered kernel).
std::function<void()> bindLaunch(const void* func, void** args);

/// Stream capture of a kernel launch configured by s2c::config(): when the stream is capturing, takes the
/// configuration and records `replay` (which launches the kernel again) as a kernel node; returns whether
/// it did. Used by CPU mode (s2c_cpu.h); GPU launches are recorded in s2c::Launch::run.
bool captureLaunch(const char* kernel, std::function<void()> replay);

}  // namespace s2c

cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t sharedMem = 0,
                             cudaStream_t stream = nullptr);
template <class T>
cudaError_t cudaLaunchKernel(T* func, dim3 grid, dim3 block, void** args, size_t sharedMem = 0,
                             cudaStream_t stream = nullptr) {
    return cudaLaunchKernel(reinterpret_cast<const void*>(func), grid, block, args, sharedMem, stream);
}


// MARK: - w13: functions added in the header only

inline cudaError_t cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
    if (!devPtr || width > pitch) return cudaErrorInvalidValue;
    for (size_t y = 0; y < height; ++y)
        if (cudaError_t e = cudaMemset(static_cast<char*>(devPtr) + y * pitch, value, width)) return e;
    return cudaSuccess;
}
inline cudaError_t cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width, size_t height,
                                     cudaStream_t stream = nullptr) {
    if (!devPtr || width > pitch) return cudaErrorInvalidValue;
    for (size_t y = 0; y < height; ++y)
        if (cudaError_t e = cudaMemsetAsync(static_cast<char*>(devPtr) + y * pitch, value, width, stream)) return e;
    return cudaSuccess;
}

// Metal has no stream priorities: the range is [0, 0], which CUDA reports when priorities are not supported.
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = 0;
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned int flags, int) {
    return cudaStreamCreateWithFlags(stream, flags);
}
inline cudaError_t cudaStreamGetPriority(cudaStream_t, int* priority) {
    if (!priority) return cudaErrorInvalidValue;
    *priority = 0;
    return cudaSuccess;
}

enum cudaMemAllocationType { cudaMemAllocationTypeInvalid = 0, cudaMemAllocationTypePinned = 1, cudaMemAllocationTypeMax = 0x7FFFFFFF };
enum cudaMemAllocationHandleType { cudaMemHandleTypeNone = 0, cudaMemHandleTypePosixFileDescriptor = 1, cudaMemHandleTypeWin32 = 2, cudaMemHandleTypeWin32Kmt = 4 };
enum cudaMemAccessFlags { cudaMemAccessFlagsProtNone = 0, cudaMemAccessFlagsProtRead = 1, cudaMemAccessFlagsProtReadWrite = 3 };
struct cudaMemPoolProps {
    cudaMemAllocationType allocType;
    cudaMemAllocationHandleType handleTypes;
    cudaMemLocation location;
    void* win32SecurityAttributes;
    size_t maxSize;
    unsigned short usage;
    unsigned char reserved[54];
};
struct cudaMemAccessDesc { cudaMemLocation location; cudaMemAccessFlags flags; };
// w15: one GPU, its memory open to every "device": access is always read and write
inline cudaError_t cudaMemPoolSetAccess(cudaMemPool_t pool, const cudaMemAccessDesc* descs, size_t count) {
    return pool && (descs || count == 0) ? cudaSuccess : cudaErrorInvalidValue;
}
// w15: making pools (each is the device's default pool here, except one that can be exported: s2c_ipc.h), what a pointer points to, and the names of CUDA 13's
// locality domains and green contexts (this GPU has no locality domains; green contexts cannot be made)
cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const cudaMemPoolProps* props);
cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool);
cudaError_t cudaMallocFromPoolAsync(void** ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream);
template <class T> cudaError_t cudaMallocFromPoolAsync(T** ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream) {
    return cudaMallocFromPoolAsync((void**)ptr, size, pool, stream);
}
enum cudaMemoryType { cudaMemoryTypeUnregistered = 0, cudaMemoryTypeHost = 1, cudaMemoryTypeDevice = 2, cudaMemoryTypeManaged = 3 };
struct cudaPointerAttributes { cudaMemoryType type; int device; void* devicePointer; void* hostPointer; int localityDomainOrdinal; };
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr);
typedef struct S2CExecutionContext* cudaExecutionContext_t;
typedef struct S2CDevResourceDesc* cudaDevResourceDesc_t;
enum cudaDevResourceType { cudaDevResourceTypeInvalid = 0, cudaDevResourceTypeSm = 1 };
enum { cudaDevSmResourceGroupLocalityDomainId = 0x4 };
struct cudaDevSmResource { unsigned int smCount, minSmPartitionSize, smCoscheduledAlignment, flags, localityDomainId; };
struct cudaDevResource { cudaDevResourceType type; unsigned char reserved[92]; cudaDevSmResource sm; };
struct cudaDevSmResourceGroupParams {
    unsigned int smCount, coscheduledSmCount, preferredCoscheduledSmCount, flags, localityDomainId, reserved[11];
};
inline cudaError_t cudaDeviceGetDevResource(int device, cudaDevResource* r, cudaDevResourceType type) {
    if (!r || type != cudaDevResourceTypeSm) return cudaErrorInvalidValue;
    cudaDeviceProp p;
    if (cudaError_t e = cudaGetDeviceProperties(&p, device)) return e;
    *r = cudaDevResource{};
    r->type = cudaDevResourceTypeSm;
    r->sm.smCount = unsigned(p.multiProcessorCount);
    r->sm.minSmPartitionSize = 1;
    r->sm.smCoscheduledAlignment = 1;
    return cudaSuccess;
}
inline cudaError_t cudaStreamGetDevResource(cudaStream_t, cudaDevResource* r, cudaDevResourceType type) {
    return cudaDeviceGetDevResource(0, r, type);
}
inline cudaError_t cudaDevSmResourceSplit(cudaDevResource*, unsigned int, const cudaDevResource*, cudaDevResource*, unsigned int,
                                          cudaDevSmResourceGroupParams*) { return cudaErrorNotSupported; }
inline cudaError_t cudaDevResourceGenerateDesc(cudaDevResourceDesc_t*, cudaDevResource*, unsigned int) { return cudaErrorNotSupported; }
inline cudaError_t cudaGreenCtxCreate(cudaExecutionContext_t*, cudaDevResourceDesc_t, int, unsigned int) { return cudaErrorNotSupported; }
inline cudaError_t cudaExecutionCtxStreamCreate(cudaStream_t*, cudaExecutionContext_t, unsigned int, int) { return cudaErrorNotSupported; }
inline cudaError_t cudaExecutionCtxDestroy(cudaExecutionContext_t ctx) { return ctx ? cudaErrorInvalidValue : cudaSuccess; }
inline cudaError_t cudaMemPoolGetAccess(cudaMemAccessFlags* flags, cudaMemPool_t pool, cudaMemLocation* location) {
    if (!flags || !pool || !location) return cudaErrorInvalidValue;
    *flags = cudaMemAccessFlagsProtReadWrite;
    return cudaSuccess;
}
struct cudaMemAllocNodeParams {
    cudaMemPoolProps poolProps;
    const cudaMemAccessDesc* accessDescs;
    size_t accessDescCount;
    size_t bytesize;
    void* dptr;
};
enum cudaGraphMemAttributeType {
    cudaGraphMemAttrUsedMemCurrent = 0,
    cudaGraphMemAttrUsedMemHigh = 1,
    cudaGraphMemAttrReservedMemCurrent = 2,
    cudaGraphMemAttrReservedMemHigh = 3,
};
namespace s2c { inline unsigned long long& graphMemBytes() { static unsigned long long n = 0; return n; } }
namespace s2c { void graphMemKeep(void* p); }   // w14: s2c_runtime.cpp

/// The memory is allocated when the node is added and stays allocated (see above); the node itself is empty.
inline cudaError_t cudaGraphAddMemAllocNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                            size_t numDeps, cudaMemAllocNodeParams* params) {
    if (!node || !params || params->bytesize == 0) return cudaErrorInvalidValue;
    if (cudaError_t e = cudaGraphAddEmptyNode(node, graph, deps, numDeps)) return e;
    if (cudaError_t e = cudaMalloc(&params->dptr, params->bytesize)) return e;
    s2c::graphMemBytes() += params->bytesize;
    s2c::graphMemKeep(params->dptr);   // w14
    return cudaSuccess;
}
inline cudaError_t cudaGraphAddMemFreeNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                           size_t numDeps, void* dptr) {
    if (!dptr) return cudaErrorInvalidValue;
    return cudaGraphAddEmptyNode(node, graph, deps, numDeps);
}
inline cudaError_t cudaDeviceGetGraphMemAttribute(int, cudaGraphMemAttributeType attr, void* value) {
    if (!value || (int)attr < 0 || (int)attr > 3) return cudaErrorInvalidValue;
    *static_cast<unsigned long long*>(value) = s2c::graphMemBytes();
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSetGraphMemAttribute(int, cudaGraphMemAttributeType attr, void* value) {
    if (!value || (attr != cudaGraphMemAttrUsedMemHigh && attr != cudaGraphMemAttrReservedMemHigh)) return cudaErrorInvalidValue;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceGraphMemTrim(int) { return cudaSuccess; }

// w14 (here because cudaExtent is defined in this header)
/// w14: a 3D, layered or cubemap array (extent in texels; for layered arrays depth is the number of layers, and a
/// cubemap has 6 faces of width x width, or 6 x layers for a layered cubemap).
inline cudaError_t cudaMalloc3DArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, cudaExtent extent,
                                     unsigned int flags = 0) {
    if (!array || !desc || !extent.width) return cudaErrorInvalidValue;
    if ((flags & cudaArrayCubemap) && (extent.width != extent.height || extent.depth == 0 || extent.depth % 6)) return cudaErrorInvalidValue;
    if ((flags & cudaArrayLayered) && !(flags & cudaArrayCubemap) && extent.depth == 0) return cudaErrorInvalidValue;
    size_t texel = s2c::tex::texelBytes(*desc);
    if (!texel) return cudaErrorInvalidValue;
    cudaArray* a = new cudaArray{*desc, extent.width, extent.height, extent.depth, texel, nullptr, flags};
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&a->data), s2c::tex::rowBytes(a) * s2c::tex::rows(a));
    if (e != cudaSuccess) { delete a; return e; }
    *array = a;
    return cudaSuccess;
}



#include <algorithm>
// w15u: mipmapped arrays (here because cudaExtent is defined in this header). Each level is an array of its own.
inline cudaError_t cudaMallocMipmappedArray(cudaMipmappedArray_t* mipmappedArray, const cudaChannelFormatDesc* desc,
                                            cudaExtent extent, unsigned int numLevels, unsigned int flags = 0) {
    if (!mipmappedArray || !desc || !extent.width) return cudaErrorInvalidValue;
    unsigned int most = 1;   // levels until every side is 1
    for (size_t m = std::max(extent.width, std::max(extent.height, extent.depth)); m > 1; m >>= 1) ++most;
    if (numLevels == 0 || numLevels > most) numLevels = most;
    if (numLevels > 32) return cudaErrorInvalidValue;
    cudaMipmappedArray* m = new cudaMipmappedArray{*desc, extent.width, extent.height, extent.depth, flags, numLevels, {}};
    for (unsigned int l = 0; l < numLevels; ++l) {
        const size_t w = std::max<size_t>(1, extent.width >> l);
        const size_t h = extent.height ? std::max<size_t>(1, extent.height >> l) : 0;
        const size_t d = extent.depth ? std::max<size_t>(1, extent.depth >> l) : 0;
        cudaError_t e = d ? cudaMalloc3DArray(&m->level[l], desc, cudaExtent{w, h, d}, flags)
                          : cudaMallocArray(&m->level[l], desc, w, h, flags);
        if (e != cudaSuccess) {
            for (unsigned int k = 0; k < l; ++k) cudaFreeArray(m->level[k]);
            delete m;
            return e;
        }
    }
    *mipmappedArray = m;
    return cudaSuccess;
}
inline cudaError_t cudaGetMipmappedArrayLevel(cudaArray_t* levelArray, cudaMipmappedArray_const_t mipmappedArray,
                                              unsigned int level) {
    if (!levelArray || !mipmappedArray || level >= mipmappedArray->levels) return cudaErrorInvalidValue;
    *levelArray = mipmappedArray->level[level];
    return cudaSuccess;
}
inline cudaError_t cudaFreeMipmappedArray(cudaMipmappedArray_t mipmappedArray) {
    if (!mipmappedArray) return cudaSuccess;
    cudaError_t e = cudaSuccess;
    for (unsigned int l = 0; l < mipmappedArray->levels; ++l)
        if (cudaError_t f = cudaFreeArray(mipmappedArray->level[l])) e = f;
    delete mipmappedArray;
    return e;
}
/// The array's format, extent (0 for an unused dimension, as it was made) and flags; any of them may be null.
inline cudaError_t cudaArrayGetInfo(cudaChannelFormatDesc* desc, cudaExtent* extent, unsigned int* flags, cudaArray_t array) {
    if (!array) return cudaErrorInvalidValue;
    if (desc) *desc = array->desc;
    if (extent) *extent = cudaExtent{array->width, array->height, array->depth};
    if (flags) *flags = array->flags;
    return cudaSuccess;
}
