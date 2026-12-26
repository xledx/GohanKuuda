// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: CUDA / OpenGL buffer interop (cudaGraphicsGLRegisterBuffer and the map/unmap calls),
// written for SSD2CUDA from the CUDA Runtime API reference. macOS only (its OpenGL framework, deprecated by
// Apple but still present); s2cc links OpenGL and GLUT when a program includes them.
//
// How it works: a registered GL buffer gets a device buffer of the same size (cudaMalloc). Mapping copies
// the GL buffer's contents into it (unless the flags say the kernel overwrites everything), and unmapping
// copies it back into the GL buffer, after the kernels using it have finished. CUDA shares the memory
// instead; the result is the same as long as the program, as CUDA requires, does not use the buffer from
// OpenGL while it is mapped. GL textures and renderbuffers (cudaGraphicsGLRegisterImage) are not provided.
#pragma once

#include "s2c_runtime.h"

#if defined(__APPLE__)
#include <OpenGL/gl.h>
#else
#include <GL/gl.h>
#endif

#include <cstddef>

enum cudaGraphicsRegisterFlags {
    cudaGraphicsRegisterFlagsNone = 0,
    cudaGraphicsRegisterFlagsReadOnly = 1,
    cudaGraphicsRegisterFlagsWriteDiscard = 2,
    cudaGraphicsRegisterFlagsSurfaceLoadStore = 4,
    cudaGraphicsRegisterFlagsTextureGather = 8,
};
enum cudaGraphicsMapFlags {
    cudaGraphicsMapFlagsNone = 0,
    cudaGraphicsMapFlagsReadOnly = 1,
    cudaGraphicsMapFlagsWriteDiscard = 2,
};

struct cudaGraphicsResource {
    GLuint buffer;
    unsigned int flags;   // cudaGraphicsRegisterFlags / cudaGraphicsMapFlags (same values for these two)
    void* dev;
    size_t size;
    bool mapped;
};
typedef cudaGraphicsResource* cudaGraphicsResource_t;

namespace s2c {
namespace gl {
/// Runs f with `buffer` bound to GL_ARRAY_BUFFER, then restores the binding the program had.
template <class F> void withBuffer(GLuint buffer, F f) {
    GLint old = 0;
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &old);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    f();
    glBindBuffer(GL_ARRAY_BUFFER, (GLuint)old);
}
}  // namespace gl
}  // namespace s2c

inline cudaError_t cudaGraphicsGLRegisterBuffer(cudaGraphicsResource_t* resource, GLuint buffer, unsigned int flags) {
    if (!resource || !buffer) return cudaErrorInvalidValue;
    GLint size = 0;
    s2c::gl::withBuffer(buffer, [&] { glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &size); });
    if (size <= 0) return cudaErrorInvalidValue;
    cudaGraphicsResource* r = new cudaGraphicsResource{buffer, flags, nullptr, (size_t)size, false};
    cudaError_t e = cudaMalloc(&r->dev, r->size);
    if (e != cudaSuccess) { delete r; return e; }
    *resource = r;
    return cudaSuccess;
}

inline cudaError_t cudaGraphicsResourceSetMapFlags(cudaGraphicsResource_t resource, unsigned int flags) {
    if (!resource) return cudaErrorInvalidValue;
    resource->flags = flags;
    return cudaSuccess;
}

inline cudaError_t cudaGraphicsMapResources(int count, cudaGraphicsResource_t* resources, cudaStream_t stream = nullptr) {
    (void)stream;
    if (count < 0 || (count && !resources)) return cudaErrorInvalidValue;
    for (int i = 0; i < count; ++i) {
        cudaGraphicsResource* r = resources[i];
        if (!r || r->mapped) return cudaErrorInvalidValue;
        if (!(r->flags & cudaGraphicsMapFlagsWriteDiscard)) {
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return e;
            s2c::gl::withBuffer(r->buffer, [&] { glGetBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)r->size, r->dev); });
        }
        r->mapped = true;
    }
    return cudaSuccess;
}

inline cudaError_t cudaGraphicsResourceGetMappedPointer(void** devPtr, size_t* size, cudaGraphicsResource_t resource) {
    if (!devPtr || !resource || !resource->mapped) return cudaErrorInvalidValue;
    *devPtr = resource->dev;
    if (size) *size = resource->size;
    return cudaSuccess;
}

inline cudaError_t cudaGraphicsUnmapResources(int count, cudaGraphicsResource_t* resources, cudaStream_t stream = nullptr) {
    (void)stream;
    if (count < 0 || (count && !resources)) return cudaErrorInvalidValue;
    cudaError_t e = cudaDeviceSynchronize();   // the kernels writing the buffers finish first
    if (e != cudaSuccess) return e;
    for (int i = 0; i < count; ++i) {
        cudaGraphicsResource* r = resources[i];
        if (!r || !r->mapped) return cudaErrorInvalidValue;
        if (!(r->flags & cudaGraphicsMapFlagsReadOnly))
            s2c::gl::withBuffer(r->buffer, [&] { glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)r->size, r->dev); });
        r->mapped = false;
    }
    return cudaSuccess;
}

inline cudaError_t cudaGraphicsUnregisterResource(cudaGraphicsResource_t resource) {
    if (!resource) return cudaErrorInvalidValue;
    cudaError_t e = cudaFree(resource->dev);
    delete resource;
    return e;
}

/// Older call: there is one device, so there is nothing to choose.
inline cudaError_t cudaGLSetGLDevice(int device) { return device == 0 ? cudaSuccess : cudaErrorInvalidDevice; }
