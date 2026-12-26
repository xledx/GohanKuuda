// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Memory and events shared between processes (CPU mode, macOS): CUDA IPC handles, memory pools that can be exported,
// and the functions behind the driver API's virtual memory. The memory is POSIX shared memory. In GPU mode, and on
// other systems, every function here that would share something returns cudaErrorNotSupported. Runtime: s2c_share.inc.
#pragma once
#define CUDA_IPC_HANDLE_SIZE 64
typedef struct cudaIpcMemHandle_st { char reserved[CUDA_IPC_HANDLE_SIZE]; } cudaIpcMemHandle_t;
typedef struct cudaIpcEventHandle_st { char reserved[CUDA_IPC_HANDLE_SIZE]; } cudaIpcEventHandle_t;
struct cudaMemPoolPtrExportData { unsigned char reserved[64]; };
#define cudaIpcMemLazyEnablePeerAccess 0x01
#define cudaEventInterprocess 0x04   // needs cudaEventDisableTiming, as in CUDA

cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr);
cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags);
cudaError_t cudaIpcCloseMemHandle(void* devPtr);
cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event);
cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle);

cudaError_t cudaMemPoolExportToShareableHandle(void* shareableHandle, cudaMemPool_t pool, cudaMemAllocationHandleType type,
                                               unsigned int flags);
cudaError_t cudaMemPoolImportFromShareableHandle(cudaMemPool_t* pool, void* shareableHandle, cudaMemAllocationHandleType type,
                                                 unsigned int flags);
cudaError_t cudaMemPoolExportPointer(cudaMemPoolPtrExportData* data, void* ptr);
cudaError_t cudaMemPoolImportPointer(void** ptr, cudaMemPool_t pool, cudaMemPoolPtrExportData* data);
inline cudaError_t cudaMallocAsync(void** ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream) {
    return cudaMallocFromPoolAsync(ptr, size, pool, stream);
}
template <class T> cudaError_t cudaMallocAsync(T** ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream) {
    return cudaMallocFromPoolAsync((void**)ptr, size, pool, stream);
}

// For cuda.h (cuMemCreate, cuMemMap, ...): an allocation is a file descriptor of shared memory, an address range is
// reserved without memory (touching it before cuMemMap stops the program, as on a GPU), and mapping puts the one at the other.
namespace s2c {
namespace vm {
constexpr size_t kGranularity = 64 * 1024;
bool real();   // false in GPU mode and on other systems: cuda.h then works without real mappings, as before
cudaError_t reserve(void** p, size_t size, size_t alignment);
cudaError_t release(void* p, size_t size);
cudaError_t create(int* fd, size_t size);
cudaError_t exportFd(int* out, int fd);                 // a descriptor the caller owns
cudaError_t importFd(int* fd, size_t* size, int from);   // checks that it came from create(); `from` stays the caller's
void closeFd(int fd);                                   // memory that is mapped stays until it is unmapped
cudaError_t map(void* p, size_t size, int fd, size_t offset, size_t allocation);
cudaError_t unmap(void* p, size_t size);
bool mapped(const void* p, size_t size);   // all of it
}  // namespace vm
}  // namespace s2c
