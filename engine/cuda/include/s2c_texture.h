// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA: CUDA arrays, pitched memory and texture objects (included by s2c_runtime.h).
//
// Everything works in both modes. Reading a texture in device code (tex1Dfetch, tex1D, tex2D, tex3D) is done
// here in CPU mode, and by the same formulas in s2cc's Metal prelude in GPU mode (in float there).
//
// Written for SSD2CUDA from the CUDA C++ Programming Guide (the "Texture Fetching" appendix: address modes,
// point and linear filtering with a 9-bit fixed-point weight) and the CUDA Runtime API reference.
// Differences from CUDA, and what is not checked against a real GPU:
//   - A texel is read straight from the array's memory on every fetch (no texture cache), so it always
//     sees the newest data; CUDA leaves the result undefined when a kernel writes memory it reads as a texture.
//   - Linear filtering rounds the weight to 8 fractional bits as the Guide describes, and blends in float;
//     the last bits may differ from a GPU's.
//   - Wrap and mirror apply to normalized coordinates only, as in CUDA; with unnormalized coordinates they
//     act as clamp here (CUDA does not define that case; FunctionPointers reads past the edge this way, and its
//     reference images, made on a GPU, match ours pixel for pixel).
//   - Not provided: mipmaps, sRGB, anisotropic filtering, texture gather. (w14: layered and cubemap textures, surfaces
//     and 3D arrays are; a cubemap's seams are not blended: a filtered fetch at a face's edge clamps to that face.)
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

enum cudaChannelFormatKind {
    cudaChannelFormatKindSigned = 0,
    cudaChannelFormatKindUnsigned = 1,
    cudaChannelFormatKindFloat = 2,
    cudaChannelFormatKindNone = 3,
};

struct cudaChannelFormatDesc {
    int x, y, z, w;   // bits per channel
    cudaChannelFormatKind f;
};

inline cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, cudaChannelFormatKind f) {
    return {x, y, z, w, f};
}

template <class T> cudaChannelFormatDesc cudaCreateChannelDesc() {
    return {0, 0, 0, 0, cudaChannelFormatKindNone};
}
#define S2C_CHANNEL_DESC(T, n, bits, kind)                                                       \
    template <> inline cudaChannelFormatDesc cudaCreateChannelDesc<T>() {                       \
        return {bits, n > 1 ? bits : 0, n > 2 ? bits : 0, n > 3 ? bits : 0, kind};               \
    }
S2C_CHANNEL_DESC(char, 1, 8, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(signed char, 1, 8, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(unsigned char, 1, 8, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(short, 1, 16, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(unsigned short, 1, 16, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(int, 1, 32, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(unsigned int, 1, 32, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(float, 1, 32, cudaChannelFormatKindFloat)
S2C_CHANNEL_DESC(float2, 2, 32, cudaChannelFormatKindFloat)
S2C_CHANNEL_DESC(float4, 4, 32, cudaChannelFormatKindFloat)
S2C_CHANNEL_DESC(int2, 2, 32, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(int4, 4, 32, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(uint2, 2, 32, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(uint4, 4, 32, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(uchar4, 4, 8, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(uchar2, 2, 8, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(char2, 2, 8, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(char4, 4, 8, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(short2, 2, 16, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(short4, 4, 16, cudaChannelFormatKindSigned)
S2C_CHANNEL_DESC(ushort2, 2, 16, cudaChannelFormatKindUnsigned)
S2C_CHANNEL_DESC(ushort4, 4, 16, cudaChannelFormatKindUnsigned)
#undef S2C_CHANNEL_DESC

/// A CUDA array: texels in rows, kept in device memory (cudaMalloc).
struct cudaArray {
    cudaChannelFormatDesc desc;
    size_t width, height, depth;   // height 0 for a 1D array, as given to cudaMallocArray
    size_t texel;                  // bytes per texel
    char* data;
    unsigned int flags;            // w14: cudaArrayLayered, cudaArrayCubemap, cudaArraySurfaceLoadStore
};
// w14: cudaMalloc3DArray's flags
#define cudaArrayDefault 0x00
#define cudaArrayLayered 0x01
#define cudaArraySurfaceLoadStore 0x02
#define cudaArrayCubemap 0x04
#define cudaArrayTextureGather 0x08
typedef cudaArray* cudaArray_t;
typedef const cudaArray* cudaArray_const_t;

enum cudaResourceType {
    cudaResourceTypeArray = 0,
    cudaResourceTypeMipmappedArray = 1,
    cudaResourceTypeLinear = 2,
    cudaResourceTypePitch2D = 3,
};
enum cudaTextureAddressMode {
    cudaAddressModeWrap = 0,
    cudaAddressModeClamp = 1,
    cudaAddressModeMirror = 2,
    cudaAddressModeBorder = 3,
};
enum cudaTextureFilterMode {
    cudaFilterModePoint = 0,
    cudaFilterModeLinear = 1,
};
enum cudaTextureReadMode {
    cudaReadModeElementType = 0,
    cudaReadModeNormalizedFloat = 1,
};

/// w15u: a mipmapped array: its levels are arrays of their own (level l is max(1, size >> l) texels each way).
struct cudaMipmappedArray {
    cudaChannelFormatDesc desc;
    size_t width, height, depth;
    unsigned int flags, levels;
    cudaArray* level[32];
};
typedef cudaMipmappedArray* cudaMipmappedArray_t;
typedef const cudaMipmappedArray* cudaMipmappedArray_const_t;

struct cudaResourceDesc {
    cudaResourceType resType;
    union {
        struct { cudaArray_t array; } array;
        struct { cudaMipmappedArray_t mipmap; } mipmap;
        struct { void* devPtr; cudaChannelFormatDesc desc; size_t sizeInBytes; } linear;
        struct { void* devPtr; cudaChannelFormatDesc desc; size_t width, height, pitchInBytes; } pitch2D;
    } res;
};

struct cudaTextureDesc {
    cudaTextureAddressMode addressMode[3];
    cudaTextureFilterMode filterMode;
    cudaTextureReadMode readMode;
    int sRGB;
    float borderColor[4];
    int normalizedCoords;
    unsigned int maxAnisotropy;
    cudaTextureFilterMode mipmapFilterMode;
    float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
    int disableTrilinearOptimization;
    int seamlessCubemap;
};

struct cudaResourceViewDesc;
typedef unsigned long long cudaTextureObject_t;

namespace s2c {
namespace tex {

/// What a texture object points to, worked out once at cudaCreateTextureObject.
struct Object {
    cudaResourceDesc res;
    cudaTextureDesc desc;
    cudaChannelFormatDesc fmt;
    const char* base;
    size_t texel, pitch, slice;   // bytes per texel, per row, per 2D slice
    int size[3];                  // texels in x, y, z (1 for unused dimensions)
    bool linearMemory;            // cudaResourceTypeLinear: only tex1Dfetch
    int layered;                  // w14: 1 layered, 2 cubemap, 3 cubemap layered (size[2]: layers, or faces)
    const cudaMipmappedArray* mip; // w15u: the levels of a mipmapped array (the fields above describe level 0)
};

inline const Object& object(cudaTextureObject_t t) { return *reinterpret_cast<const Object*>(t); }

/// GPU mode: a kernel's texture parameter arrives as its texels (gpuData) and this description, laid out like
/// __s2c_texdesc in s2cc's Metal prelude (32-bit fields only).
struct GpuDesc {
    int filter, readMode, normalized, kind;
    int bits[4], addr[3], size[3];
    uint32_t texel, pitch, slice;
    float border[4];
    int linearMemory;
    int layered;   // w14
};
inline const void* gpuData(cudaTextureObject_t t) { return t ? object(t).base : nullptr; }
inline GpuDesc gpuDesc(cudaTextureObject_t t) {
    GpuDesc d{};
    if (!t) return d;
    const Object& o = object(t);
    d.filter = o.desc.filterMode;
    d.readMode = o.desc.readMode;
    d.normalized = o.desc.normalizedCoords != 0;
    d.kind = o.fmt.f;
    d.bits[0] = o.fmt.x; d.bits[1] = o.fmt.y; d.bits[2] = o.fmt.z; d.bits[3] = o.fmt.w;
    for (int k = 0; k < 3; ++k) {
        d.addr[k] = o.desc.addressMode[k];
        d.size[k] = o.size[k];
    }
    d.texel = (uint32_t)o.texel;
    d.pitch = (uint32_t)o.pitch;
    d.slice = (uint32_t)o.slice;
    for (int c = 0; c < 4; ++c) d.border[c] = o.desc.borderColor[c];
    d.linearMemory = o.linearMemory;
    d.layered = o.layered;   // w14
    return d;
}

inline float halfToFloat(unsigned short h) {
    unsigned sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    float v = exp == 0    ? std::ldexp((float)man, -24)
              : exp == 31 ? (man ? NAN : INFINITY)
                          : std::ldexp((float)(man | 0x400u), (int)exp - 25);
    return sign ? -v : v;
}

/// One channel of a texel, as a double (exact for every integer channel), normalized if asked.
inline double channel(const char* p, int bits, cudaChannelFormatKind kind, bool normalize) {
    if (kind == cudaChannelFormatKindFloat) {
        if (bits == 16) { unsigned short h; std::memcpy(&h, p, 2); return halfToFloat(h); }
        float f; std::memcpy(&f, p, 4); return f;
    }
    double v;
    bool sign = kind == cudaChannelFormatKindSigned;
    switch (bits) {
    case 8: v = sign ? (double)*(const signed char*)p : (double)*(const unsigned char*)p; break;
    case 16: { short s; std::memcpy(&s, p, 2); v = sign ? (double)s : (double)(unsigned short)s; break; }
    default: { int i; std::memcpy(&i, p, 4); v = sign ? (double)i : (double)(unsigned)i; break; }
    }
    if (normalize && bits < 32) {
        double top = sign ? (double)((1 << (bits - 1)) - 1) : (double)((1 << bits) - 1);
        v /= top;
        if (v < -1) v = -1;
    }
    return v;
}

struct Value { double v[4]; };

inline Value texel(const Object& o, int i, int j, int k) {
    Value r = {{0, 0, 0, 0}};
    const char* p = o.base + (size_t)k * o.slice + (size_t)j * o.pitch + (size_t)i * o.texel;
    bool normalize = o.desc.readMode == cudaReadModeNormalizedFloat;
    const int bits[4] = {o.fmt.x, o.fmt.y, o.fmt.z, o.fmt.w};
    for (int c = 0; c < 4 && bits[c]; ++c) {
        r.v[c] = channel(p, bits[c], o.fmt.f, normalize);
        p += bits[c] / 8;
    }
    return r;
}

/// Applies the address mode to a texel index; false means "outside, use the border color".
inline bool address(int& i, int n, cudaTextureAddressMode mode, bool normalized) {
    if (!normalized && (mode == cudaAddressModeWrap || mode == cudaAddressModeMirror)) mode = cudaAddressModeClamp;
    switch (mode) {
    case cudaAddressModeWrap: i %= n; if (i < 0) i += n; return true;
    case cudaAddressModeMirror: {
        int m = i % (2 * n);
        if (m < 0) m += 2 * n;
        i = m < n ? m : 2 * n - 1 - m;
        return true;
    }
    case cudaAddressModeBorder: return i >= 0 && i < n;
    default: i = i < 0 ? 0 : i >= n ? n - 1 : i; return true;
    }
}

inline Value fetch(const Object& o, const int idx[3], int dims) {
    int at[3] = {0, 0, 0};
    bool normalized = o.desc.normalizedCoords != 0;
    for (int d = 0; d < dims; ++d) {
        at[d] = idx[d];
        if (!address(at[d], o.size[d], o.desc.addressMode[d], normalized)) {
            Value b;
            for (int c = 0; c < 4; ++c) b.v[c] = o.desc.borderColor[c];
            return b;
        }
    }
    return texel(o, at[0], at[1], at[2]);
}

/// A filtered fetch at coordinates c (dims of them), as the Guide's appendix describes.
inline Value sample(cudaTextureObject_t t, const float c[3], int dims) {
    const Object& o = object(t);
    float x[3];
    for (int d = 0; d < dims; ++d) x[d] = o.desc.normalizedCoords ? c[d] * (float)o.size[d] : c[d];
    if (o.desc.filterMode == cudaFilterModePoint) {
        int idx[3];
        for (int d = 0; d < dims; ++d) idx[d] = (int)std::floor(x[d]);
        return fetch(o, idx, dims);
    }
    int base[3];
    float a[3];
    for (int d = 0; d < dims; ++d) {
        float xb = x[d] - 0.5f;
        float fl = std::floor(xb);
        base[d] = (int)fl;
        a[d] = std::round((xb - fl) * 256.0f) / 256.0f;   // 9-bit fixed point, 8 fractional bits
    }
    float sum[4] = {0, 0, 0, 0};
    for (int corner = 0; corner < (1 << dims); ++corner) {
        int idx[3];
        float w = 1.0f;
        for (int d = 0; d < dims; ++d) {
            int hi = (corner >> d) & 1;
            idx[d] = base[d] + hi;
            w *= hi ? a[d] : 1.0f - a[d];
        }
        if (w == 0.0f) continue;
        Value v = fetch(o, idx, dims);
        for (int ch = 0; ch < 4; ++ch) sum[ch] += w * (float)v.v[ch];
    }
    return {{sum[0], sum[1], sum[2], sum[3]}};
}

/// The fetched value as the type the kernel asked for.
template <class T> struct Out;
template <class S> struct OutScalar {
    static S make(const Value& v) { return (S)v.v[0]; }
};
template <> struct Out<float> : OutScalar<float> {};
template <> struct Out<int> : OutScalar<int> {};
template <> struct Out<unsigned int> : OutScalar<unsigned int> {};
template <> struct Out<short> : OutScalar<short> {};
template <> struct Out<unsigned short> : OutScalar<unsigned short> {};
template <> struct Out<char> : OutScalar<char> {};
template <> struct Out<signed char> : OutScalar<signed char> {};
template <> struct Out<unsigned char> : OutScalar<unsigned char> {};
template <> struct Out<float2> { static float2 make(const Value& v) { return {(float)v.v[0], (float)v.v[1]}; } };
template <> struct Out<float4> {
    static float4 make(const Value& v) { return {(float)v.v[0], (float)v.v[1], (float)v.v[2], (float)v.v[3]}; }
};
template <> struct Out<int2> { static int2 make(const Value& v) { return {(int)v.v[0], (int)v.v[1]}; } };
template <> struct Out<int4> {
    static int4 make(const Value& v) { return {(int)v.v[0], (int)v.v[1], (int)v.v[2], (int)v.v[3]}; }
};
template <> struct Out<uint2> {
    static uint2 make(const Value& v) { return {(unsigned)v.v[0], (unsigned)v.v[1]}; }
};
template <> struct Out<uint4> {
    static uint4 make(const Value& v) {
        return {(unsigned)v.v[0], (unsigned)v.v[1], (unsigned)v.v[2], (unsigned)v.v[3]};
    }
};
template <> struct Out<uchar2> { static uchar2 make(const Value& v) { return {(unsigned char)v.v[0], (unsigned char)v.v[1]}; } };
template <> struct Out<char2> { static char2 make(const Value& v) { return {(signed char)v.v[0], (signed char)v.v[1]}; } };
template <> struct Out<char4> { static char4 make(const Value& v) { return {(signed char)v.v[0], (signed char)v.v[1], (signed char)v.v[2], (signed char)v.v[3]}; } };
template <> struct Out<short2> { static short2 make(const Value& v) { return {(short)v.v[0], (short)v.v[1]}; } };
template <> struct Out<short4> { static short4 make(const Value& v) { return {(short)v.v[0], (short)v.v[1], (short)v.v[2], (short)v.v[3]}; } };
template <> struct Out<ushort2> { static ushort2 make(const Value& v) { return {(unsigned short)v.v[0], (unsigned short)v.v[1]}; } };
template <> struct Out<ushort4> { static ushort4 make(const Value& v) { return {(unsigned short)v.v[0], (unsigned short)v.v[1], (unsigned short)v.v[2], (unsigned short)v.v[3]}; } };
template <> struct Out<uchar4> {
    static uchar4 make(const Value& v) {
        return {(unsigned char)v.v[0], (unsigned char)v.v[1], (unsigned char)v.v[2], (unsigned char)v.v[3]};
    }
};

inline size_t texelBytes(const cudaChannelFormatDesc& d) { return (size_t)(d.x + d.y + d.z + d.w) / 8; }

/// Copies `height` rows of `width` bytes between pitched buffers (all memory is shared with the CPU here).
inline cudaError_t copy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    if (height > 1 && (width > dpitch || width > spitch)) return cudaErrorInvalidValue;   // w14: one row uses no pitch (volumeRender: 0)
    cudaError_t e = cudaDeviceSynchronize();   // kernels writing either buffer finish first
    if (e != cudaSuccess) return e;
    for (size_t r = 0; r < height; ++r)
        std::memmove(static_cast<char*>(dst) + r * dpitch, static_cast<const char*>(src) + r * spitch, width);
    return cudaSuccess;
}

inline size_t rowBytes(cudaArray_const_t a) { return a->width * a->texel; }
inline size_t rows(cudaArray_const_t a) { return (a->height ? a->height : 1) * (a->depth ? a->depth : 1); }

}  // namespace tex
}  // namespace s2c

// MARK: - Arrays and pitched memory

inline cudaError_t cudaMallocArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, size_t width,
                                   size_t height = 0, unsigned int flags = 0) {
    if (!array || !desc || !width) return cudaErrorInvalidValue;
    size_t texel = s2c::tex::texelBytes(*desc);
    if (!texel) return cudaErrorInvalidValue;
    cudaArray* a = new cudaArray{*desc, width, height, 0, texel, nullptr, flags};
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&a->data), s2c::tex::rowBytes(a) * s2c::tex::rows(a));
    if (e != cudaSuccess) { delete a; return e; }
    *array = a;
    return cudaSuccess;
}

inline cudaError_t cudaFreeArray(cudaArray_t array) {
    if (!array) return cudaSuccess;
    cudaError_t e = cudaFree(array->data);
    delete array;
    return e;
}

inline cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc* desc, cudaArray_const_t array) {
    if (!desc || !array) return cudaErrorInvalidValue;
    *desc = array->desc;
    return cudaSuccess;
}

/// Rows start at multiples of 256 bytes (cudaDeviceProp::textureAlignment here).
inline cudaError_t cudaMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
    if (!devPtr || !pitch) return cudaErrorInvalidValue;
    size_t p = (width + 255) / 256 * 256;
    if (!p) p = 256;
    cudaError_t e = cudaMalloc(devPtr, p * (height ? height : 1));
    if (e == cudaSuccess) *pitch = p;
    return e;
}
template <typename T>   // w14: cudaMallocPitch(&uintPtr, ...)
inline cudaError_t cudaMallocPitch(T** devPtr, size_t* pitch, size_t width, size_t height) {
    return cudaMallocPitch(reinterpret_cast<void**>(devPtr), pitch, width, height);
}

inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                size_t height, cudaMemcpyKind kind) {
    (void)kind;
    return s2c::tex::copy2D(dst, dpitch, src, spitch, width, height);
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                     size_t height, cudaMemcpyKind kind, cudaStream_t stream = nullptr) {
    (void)stream;
    return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

/// wOffset is in bytes, hOffset in rows, as in CUDA.
inline cudaError_t cudaMemcpy2DToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                                       size_t spitch, size_t width, size_t height, cudaMemcpyKind kind) {
    (void)kind;
    if (!dst) return cudaErrorInvalidValue;
    size_t row = s2c::tex::rowBytes(dst);
    if (wOffset + width > row || hOffset + height > s2c::tex::rows(dst)) return cudaErrorInvalidValue;
    return s2c::tex::copy2D(dst->data + hOffset * row + wOffset, row, src, spitch, width, height);
}
inline cudaError_t cudaMemcpy2DFromArray(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset,
                                         size_t hOffset, size_t width, size_t height, cudaMemcpyKind kind) {
    (void)kind;
    if (!src) return cudaErrorInvalidValue;
    size_t row = s2c::tex::rowBytes(src);
    if (wOffset + width > row || hOffset + height > s2c::tex::rows(src)) return cudaErrorInvalidValue;
    return s2c::tex::copy2D(dst, dpitch, src->data + hOffset * row + wOffset, row, width, height);
}
inline cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                                            size_t spitch, size_t width, size_t height, cudaMemcpyKind kind,
                                            cudaStream_t stream = nullptr) {
    (void)stream;
    return cudaMemcpy2DToArray(dst, wOffset, hOffset, src, spitch, width, height, kind);
}
inline cudaError_t cudaMemcpy2DFromArrayAsync(void* dst, size_t dpitch, cudaArray_const_t src, size_t wOffset,
                                              size_t hOffset, size_t width, size_t height, cudaMemcpyKind kind,
                                              cudaStream_t stream = nullptr) {
    (void)stream;
    return cudaMemcpy2DFromArray(dst, dpitch, src, wOffset, hOffset, width, height, kind);
}

/// The older calls: `count` bytes from (wOffset bytes, hOffset rows) on, running on into the next rows.
inline cudaError_t cudaMemcpyToArray(cudaArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                                     size_t count, cudaMemcpyKind kind) {
    (void)kind;
    if (!dst) return cudaErrorInvalidValue;
    size_t at = hOffset * s2c::tex::rowBytes(dst) + wOffset;
    if (at + count > s2c::tex::rowBytes(dst) * s2c::tex::rows(dst)) return cudaErrorInvalidValue;
    return s2c::tex::copy2D(dst->data + at, count, src, count, count, 1);
}
inline cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_const_t src, size_t wOffset, size_t hOffset,
                                       size_t count, cudaMemcpyKind kind) {
    (void)kind;
    if (!src) return cudaErrorInvalidValue;
    size_t at = hOffset * s2c::tex::rowBytes(src) + wOffset;
    if (at + count > s2c::tex::rowBytes(src) * s2c::tex::rows(src)) return cudaErrorInvalidValue;
    return s2c::tex::copy2D(dst, count, src->data + at, count, count, 1);
}

// MARK: - Texture objects

inline cudaError_t cudaCreateTextureObject(cudaTextureObject_t* tex, const cudaResourceDesc* res,
                                           const cudaTextureDesc* desc, const cudaResourceViewDesc* view) {
    (void)view;
    if (!tex || !res || !desc) return cudaErrorInvalidValue;
    s2c::tex::Object o{};
    o.res = *res;
    o.desc = *desc;
    o.size[0] = o.size[1] = o.size[2] = 1;
    switch (res->resType) {
    case cudaResourceTypeArray: {
        cudaArray_const_t a = res->res.array.array;
        if (!a) return cudaErrorInvalidValue;
        o.fmt = a->desc;
        o.base = a->data;
        o.texel = a->texel;
        o.pitch = s2c::tex::rowBytes(a);
        o.slice = o.pitch * (a->height ? a->height : 1);
        o.size[0] = (int)a->width;
        o.size[1] = a->height ? (int)a->height : 1;
        o.size[2] = a->depth ? (int)a->depth : 1;
        o.layered = ((a->flags & cudaArrayLayered) ? 1 : 0) | ((a->flags & cudaArrayCubemap) ? 2 : 0);   // w14
        break;
    }
    case cudaResourceTypeLinear:
        o.fmt = res->res.linear.desc;
        o.base = static_cast<const char*>(res->res.linear.devPtr);
        o.texel = s2c::tex::texelBytes(o.fmt);
        if (!o.base || !o.texel) return cudaErrorInvalidValue;
        o.pitch = o.slice = res->res.linear.sizeInBytes;
        o.size[0] = (int)(res->res.linear.sizeInBytes / o.texel);
        o.linearMemory = true;
        break;
    case cudaResourceTypePitch2D:
        o.fmt = res->res.pitch2D.desc;
        o.base = static_cast<const char*>(res->res.pitch2D.devPtr);
        o.texel = s2c::tex::texelBytes(o.fmt);
        if (!o.base || !o.texel || res->res.pitch2D.pitchInBytes < res->res.pitch2D.width * o.texel)
            return cudaErrorInvalidValue;
        o.pitch = res->res.pitch2D.pitchInBytes;
        o.slice = o.pitch * res->res.pitch2D.height;
        o.size[0] = (int)res->res.pitch2D.width;
        o.size[1] = (int)res->res.pitch2D.height;
        break;
    case cudaResourceTypeMipmappedArray: {   // w15u: described by its level 0; the levels are read by tex2DLod
        const cudaMipmappedArray* m = res->res.mipmap.mipmap;
        if (!m || !m->levels || !m->level[0]) return cudaErrorInvalidValue;
        cudaArray_const_t a = m->level[0];
        o.fmt = a->desc;
        o.base = a->data;
        o.texel = a->texel;
        o.pitch = s2c::tex::rowBytes(a);
        o.slice = o.pitch * (a->height ? a->height : 1);
        o.size[0] = (int)a->width;
        o.size[1] = a->height ? (int)a->height : 1;
        o.size[2] = a->depth ? (int)a->depth : 1;
        o.mip = m;
        break;
    }
    default:
        return cudaErrorNotSupported;
    }
    // Linear filtering needs float results (CUDA: float channels, or a normalized read of 8/16-bit ones).
    if (desc->filterMode == cudaFilterModeLinear && o.fmt.f != cudaChannelFormatKindFloat &&
        desc->readMode != cudaReadModeNormalizedFloat)
        return cudaErrorInvalidValue;
    *tex = reinterpret_cast<cudaTextureObject_t>(new s2c::tex::Object(o));
    return cudaSuccess;
}

inline cudaError_t cudaDestroyTextureObject(cudaTextureObject_t tex) {
    if (tex) cudaDeviceSynchronize();   // w13: launches already issued may still read it
    delete reinterpret_cast<s2c::tex::Object*>(tex);
    return cudaSuccess;
}

inline cudaError_t cudaGetTextureObjectResourceDesc(cudaResourceDesc* res, cudaTextureObject_t tex) {
    if (!res || !tex) return cudaErrorInvalidValue;
    *res = s2c::tex::object(tex).res;
    return cudaSuccess;
}
inline cudaError_t cudaGetTextureObjectTextureDesc(cudaTextureDesc* desc, cudaTextureObject_t tex) {
    if (!desc || !tex) return cudaErrorInvalidValue;
    *desc = s2c::tex::object(tex).desc;
    return cudaSuccess;
}

// MARK: - Reading textures in device code (CPU mode)

/// Linear memory: an integer index, no filtering or address modes; outside the buffer gives 0.
template <class T> T tex1Dfetch(cudaTextureObject_t tex, int x) {
    const s2c::tex::Object& o = s2c::tex::object(tex);
    if (x < 0 || x >= o.size[0]) return s2c::tex::Out<T>::make(s2c::tex::Value{{0, 0, 0, 0}});
    return s2c::tex::Out<T>::make(s2c::tex::texel(o, x, 0, 0));
}
template <class T> T tex1D(cudaTextureObject_t tex, float x) {
    const float c[3] = {x, 0, 0};
    return s2c::tex::Out<T>::make(s2c::tex::sample(tex, c, 1));
}
template <class T> T tex2D(cudaTextureObject_t tex, float x, float y) {
    const float c[3] = {x, y, 0};
    return s2c::tex::Out<T>::make(s2c::tex::sample(tex, c, 2));
}
template <class T> T tex3D(cudaTextureObject_t tex, float x, float y, float z) {
    const float c[3] = {x, y, z};
    return s2c::tex::Out<T>::make(s2c::tex::sample(tex, c, 3));
}


// MARK: - w14: layered and cubemap textures, and surfaces

namespace s2c {
namespace tex {
/// One 2D (or 1D) layer of a layered or cubemap texture, as a texture of its own.
inline Object layerOf(const Object& o, int layer, int dims) {
    Object l = o;
    if (layer < 0) layer = 0;
    if (layer >= o.size[2]) layer = o.size[2] - 1;
    if (dims == 1) { l.base = o.base + (size_t)layer * o.pitch; l.size[1] = 1; }   // a layered 1D array: layers are rows
    else l.base = o.base + (size_t)layer * o.slice;
    l.size[2] = 1;
    return l;
}
/// The face of a cubemap and its coordinates in [0, 1] (CUDA Programming Guide, "Cubemap Textures").
inline int cubeFace(float x, float y, float z, float& u, float& v) {
    float ax = std::fabs(x), ay = std::fabs(y), az = std::fabs(z), m, s, t;
    int face;
    if (ax >= ay && ax >= az) { m = ax; face = x >= 0 ? 0 : 1; s = x >= 0 ? -z : z; t = -y; }
    else if (ay >= az) { m = ay; face = y >= 0 ? 2 : 3; s = x; t = y >= 0 ? z : -z; }
    else { m = az; face = z >= 0 ? 4 : 5; s = z >= 0 ? x : -x; t = -y; }
    if (m == 0) m = 1;
    u = (s / m + 1.0f) * 0.5f;
    v = (t / m + 1.0f) * 0.5f;
    return face;
}
inline Value sampleObject(const Object& o, const float c[3], int dims) {
    return sample(reinterpret_cast<cudaTextureObject_t>(&o), c, dims);
}
}  // namespace tex
}  // namespace s2c

template <class T> T tex1DLayered(cudaTextureObject_t tex, float x, int layer) {
    const s2c::tex::Object l = s2c::tex::layerOf(s2c::tex::object(tex), layer, 1);
    const float c[3] = {x, 0, 0};
    return s2c::tex::Out<T>::make(s2c::tex::sampleObject(l, c, 1));
}
template <class T> T tex2DLayered(cudaTextureObject_t tex, float x, float y, int layer) {
    const s2c::tex::Object l = s2c::tex::layerOf(s2c::tex::object(tex), layer, 2);
    const float c[3] = {x, y, 0};
    return s2c::tex::Out<T>::make(s2c::tex::sampleObject(l, c, 2));
}
template <class T> T texCubemapLayered(cudaTextureObject_t tex, float x, float y, float z, int layer) {
    float u, v;
    const int face = s2c::tex::cubeFace(x, y, z, u, v);
    s2c::tex::Object l = s2c::tex::layerOf(s2c::tex::object(tex), layer * 6 + face, 2);
    l.desc.normalizedCoords = 1;   // cubemaps read with normalized coordinates
    for (int d = 0; d < 2; ++d) if (l.desc.addressMode[d] != cudaAddressModeBorder) l.desc.addressMode[d] = cudaAddressModeClamp;
    const float c[3] = {u, v, 0};
    return s2c::tex::Out<T>::make(s2c::tex::sampleObject(l, c, 2));
}
template <class T> T texCubemap(cudaTextureObject_t tex, float x, float y, float z) { return texCubemapLayered<T>(tex, x, y, z, 0); }

typedef unsigned long long cudaSurfaceObject_t;
enum cudaSurfaceBoundaryMode { cudaBoundaryModeZero = 0, cudaBoundaryModeClamp = 1, cudaBoundaryModeTrap = 2 };
enum cudaSurfaceFormatMode { cudaFormatModeForced = 0, cudaFormatModeAuto = 1 };

/// A surface is an array that kernels write: the same description as a texture over that array.
inline cudaError_t cudaCreateSurfaceObject(cudaSurfaceObject_t* surf, const cudaResourceDesc* res) {
    if (!surf || !res || res->resType != cudaResourceTypeArray || !res->res.array.array) return cudaErrorInvalidValue;
    cudaTextureDesc d{};
    d.addressMode[0] = d.addressMode[1] = d.addressMode[2] = cudaAddressModeClamp;
    cudaTextureObject_t t = 0;
    if (cudaError_t e = cudaCreateTextureObject(&t, res, &d, nullptr)) return e;
    *surf = t;
    return cudaSuccess;
}
inline cudaError_t cudaDestroySurfaceObject(cudaSurfaceObject_t surf) { return cudaDestroyTextureObject(surf); }
inline cudaError_t cudaGetSurfaceObjectResourceDesc(cudaResourceDesc* res, cudaSurfaceObject_t surf) {
    return cudaGetTextureObjectResourceDesc(res, surf);
}

namespace s2c {
namespace tex {
/// Where a surface access lands: x in bytes, y and z (or the layer) in rows and slices; null outside (zero/trap mode).
inline char* surfAt(cudaSurfaceObject_t surf, int xBytes, int y, int z, size_t bytes, int mode) {
    const Object& o = object(surf);
    const int w = (int)(o.size[0] * o.texel);
    if (mode == cudaBoundaryModeClamp) {
        xBytes = xBytes < 0 ? 0 : (xBytes + (int)bytes > w ? w - (int)bytes : xBytes);
        y = y < 0 ? 0 : (y >= o.size[1] ? o.size[1] - 1 : y);
        z = z < 0 ? 0 : (z >= o.size[2] ? o.size[2] - 1 : z);
    } else if (xBytes < 0 || xBytes + (int)bytes > w || y < 0 || y >= o.size[1] || z < 0 || z >= o.size[2]) {
        return nullptr;
    }
    return const_cast<char*>(o.base) + (size_t)z * o.slice + (size_t)y * o.pitch + (size_t)xBytes;
}
template <class T> inline T surfRead(cudaSurfaceObject_t s, int x, int y, int z, int mode) {
    T v{};
    if (const char* p = surfAt(s, x, y, z, sizeof(T), mode)) std::memcpy(&v, p, sizeof(T));
    return v;
}
template <class T> inline void surfWrite(const T& v, cudaSurfaceObject_t s, int x, int y, int z, int mode) {
    if (char* p = surfAt(s, x, y, z, sizeof(T), mode)) std::memcpy(p, &v, sizeof(T));
}
}  // namespace tex
}  // namespace s2c

#define S2C_SURF_MODE int boundaryMode = cudaBoundaryModeTrap
template <class T> T surf1Dread(cudaSurfaceObject_t s, int x, S2C_SURF_MODE) { return s2c::tex::surfRead<T>(s, x, 0, 0, boundaryMode); }
template <class T> T surf2Dread(cudaSurfaceObject_t s, int x, int y, S2C_SURF_MODE) { return s2c::tex::surfRead<T>(s, x, y, 0, boundaryMode); }
template <class T> T surf3Dread(cudaSurfaceObject_t s, int x, int y, int z, S2C_SURF_MODE) { return s2c::tex::surfRead<T>(s, x, y, z, boundaryMode); }
template <class T> T surf1DLayeredread(cudaSurfaceObject_t s, int x, int layer, S2C_SURF_MODE) { return s2c::tex::surfRead<T>(s, x, layer, 0, boundaryMode); }
template <class T> T surf2DLayeredread(cudaSurfaceObject_t s, int x, int y, int layer, S2C_SURF_MODE) { return s2c::tex::surfRead<T>(s, x, y, layer, boundaryMode); }
template <class T> void surf1Dread(T* out, cudaSurfaceObject_t s, int x, S2C_SURF_MODE) { *out = surf1Dread<T>(s, x, boundaryMode); }
template <class T> void surf2Dread(T* out, cudaSurfaceObject_t s, int x, int y, S2C_SURF_MODE) { *out = surf2Dread<T>(s, x, y, boundaryMode); }
template <class T> void surf3Dread(T* out, cudaSurfaceObject_t s, int x, int y, int z, S2C_SURF_MODE) { *out = surf3Dread<T>(s, x, y, z, boundaryMode); }
template <class T> void surf2DLayeredread(T* out, cudaSurfaceObject_t s, int x, int y, int layer, S2C_SURF_MODE) { *out = surf2DLayeredread<T>(s, x, y, layer, boundaryMode); }
template <class T> void surf1Dwrite(T v, cudaSurfaceObject_t s, int x, S2C_SURF_MODE) { s2c::tex::surfWrite(v, s, x, 0, 0, boundaryMode); }
template <class T> void surf2Dwrite(T v, cudaSurfaceObject_t s, int x, int y, S2C_SURF_MODE) { s2c::tex::surfWrite(v, s, x, y, 0, boundaryMode); }
template <class T> void surf3Dwrite(T v, cudaSurfaceObject_t s, int x, int y, int z, S2C_SURF_MODE) { s2c::tex::surfWrite(v, s, x, y, z, boundaryMode); }
template <class T> void surf1DLayeredwrite(T v, cudaSurfaceObject_t s, int x, int layer, S2C_SURF_MODE) { s2c::tex::surfWrite(v, s, x, layer, 0, boundaryMode); }
template <class T> void surf2DLayeredwrite(T v, cudaSurfaceObject_t s, int x, int y, int layer, S2C_SURF_MODE) { s2c::tex::surfWrite(v, s, x, y, layer, boundaryMode); }
#undef S2C_SURF_MODE


// MARK: - w15u: mipmapped textures (CPU mode)
namespace s2c {
namespace tex {
/// Level l of a mipmapped texture, as a texture of its own.
inline Object levelOf(const Object& o, int l) {
    Object r = o;
    const cudaArray* a = o.mip->level[l];
    r.base = a->data;
    r.pitch = rowBytes(a);
    r.slice = r.pitch * (a->height ? a->height : 1);
    r.size[0] = (int)a->width;
    r.size[1] = a->height ? (int)a->height : 1;
    r.size[2] = a->depth ? (int)a->depth : 1;
    r.mip = nullptr;
    return r;
}
/// A fetch at level of detail `lod`, as the Programming Guide describes for tex2DLod.
inline Value sampleLod(cudaTextureObject_t t, const float c[3], int dims, float lod) {
    const Object& o = object(t);
    if (!o.mip) return sample(t, c, dims);
    float lv = lod + o.desc.mipmapLevelBias;
    const float lo = o.desc.minMipmapLevelClamp, hi = o.desc.maxMipmapLevelClamp;
    if (lv > hi) lv = hi;
    if (lv < lo) lv = lo;
    const float top = (float)(o.mip->levels - 1);
    if (lv > top) lv = top;
    if (!(lv > 0.0f)) lv = 0.0f;
    if (o.desc.mipmapFilterMode == cudaFilterModePoint)
        return sampleObject(levelOf(o, (int)std::floor(lv + 0.5f)), c, dims);
    const int l0 = (int)std::floor(lv);
    const float f = std::round((lv - (float)l0) * 256.0f) / 256.0f;   // 8 fractional bits, as for linear filtering
    const Value a = sampleObject(levelOf(o, l0), c, dims);
    if (f == 0.0f || l0 + 1 > (int)top) return a;
    const Value b = sampleObject(levelOf(o, l0 + 1), c, dims);
    Value r;
    for (int ch = 0; ch < 4; ++ch) r.v[ch] = (1.0f - f) * (float)a.v[ch] + f * (float)b.v[ch];
    return r;
}
}  // namespace tex
}  // namespace s2c
template <class T> T tex1DLod(cudaTextureObject_t tex, float x, float level) {
    const float c[3] = {x, 0, 0};
    return s2c::tex::Out<T>::make(s2c::tex::sampleLod(tex, c, 1, level));
}
template <class T> T tex2DLod(cudaTextureObject_t tex, float x, float y, float level) {
    const float c[3] = {x, y, 0};
    return s2c::tex::Out<T>::make(s2c::tex::sampleLod(tex, c, 2, level));
}
template <class T> T tex3DLod(cudaTextureObject_t tex, float x, float y, float z, float level) {
    const float c[3] = {x, y, z};
    return s2c::tex::Out<T>::make(s2c::tex::sampleLod(tex, c, 3, level));
}
