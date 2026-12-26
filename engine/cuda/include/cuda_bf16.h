// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA w21i: __nv_bfloat16 (cuda_bf16.h) on the host side and the CPU path. 16 bits: the top half of a float,
// rounded to nearest even, so arrays have the same bytes as on the GPU (s2cc's Metal prelude has the same type).
// Arithmetic is done in float. Written for SSD2CUDA from CUDA's documented behavior.
#pragma once
#include <cstdint>
#include <cstring>

namespace s2c {
inline uint16_t floatToBf16Bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(0x7fc0u | ((u >> 16) & 0x8000u));   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
inline float bf16BitsToFloat(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace s2c

struct __nv_bfloat16 {
    uint16_t __x = 0;
    __nv_bfloat16() = default;
    __nv_bfloat16(float f) : __x(s2c::floatToBf16Bits(f)) {}
    __nv_bfloat16(double f) : __nv_bfloat16(float(f)) {}
    __nv_bfloat16(int i) : __nv_bfloat16(float(i)) {}
    operator float() const { return s2c::bf16BitsToFloat(__x); }
    __nv_bfloat16& operator+=(__nv_bfloat16 o) { return *this = float(*this) + float(o); }
    __nv_bfloat16& operator-=(__nv_bfloat16 o) { return *this = float(*this) - float(o); }
    __nv_bfloat16& operator*=(__nv_bfloat16 o) { return *this = float(*this) * float(o); }
};
inline __nv_bfloat16 operator+(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) + float(b); }
inline __nv_bfloat16 operator-(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) - float(b); }
inline __nv_bfloat16 operator*(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) * float(b); }
inline __nv_bfloat16 operator-(__nv_bfloat16 a) { return -float(a); }
struct alignas(4) __nv_bfloat162 {
    __nv_bfloat16 x, y;
    __nv_bfloat162() = default;
    __nv_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) : x(a), y(b) {}
};
typedef __nv_bfloat16 nv_bfloat16;
typedef __nv_bfloat162 nv_bfloat162;
inline float __bfloat162float(__nv_bfloat16 a) { return float(a); }
inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16(f); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __nv_bfloat16(f); }
