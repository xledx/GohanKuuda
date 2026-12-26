// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: half precision on the host side.
// __half is 16-bit IEEE storage with conversions to and from float (round to nearest even), so arrays
// of half / half2 have the same bytes as Metal's half / half2 and can be copied to the GPU as they are.
// Arithmetic on the host is done in float. In kernels, s2cc maps half / half2 to Metal's native types.
#pragma once
#include "s2c_runtime.h"   // float2
#include <cmath>
#include <cstdint>
#include <cstring>

namespace s2c {
inline uint16_t floatToHalfBits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu;
    int exp = int((x >> 23) & 0xff) - 127 + 15;
    if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0));   // inf / NaN
    if (exp >= 31) return uint16_t(sign | 0x7c00u);                                             // overflow -> inf
    if (exp <= 0) {                                                                             // subnormal or zero
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t h = mant >> shift, rest = mant & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rest > halfway || (rest == halfway && (h & 1))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = (uint32_t(exp) << 10) | (mant >> 13), rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1))) ++h;   // may carry into the exponent, which is correct
    return uint16_t(sign | h);
}

inline float halfBitsToFloat(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ffu, x;
    if (exp == 0x1f) x = sign | 0x7f800000u | (mant << 13);
    else if (exp != 0) x = sign | ((exp + 112) << 23) | (mant << 13);
    else if (mant == 0) x = sign;
    else {   // subnormal: normalize
        int e = -1;
        do { mant <<= 1; ++e; } while (!(mant & 0x400u));
        x = sign | uint32_t(112 - e) << 23 | ((mant & 0x3ffu) << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}
}  // namespace s2c

struct __half {
    uint16_t __x = 0;
    __half() = default;
    __half(float f) : __x(s2c::floatToHalfBits(f)) {}
    __half(double f) : __half(float(f)) {}
    __half(int i) : __half(float(i)) {}
    operator float() const { return s2c::halfBitsToFloat(__x); }
    __half& operator+=(__half o) { return *this = float(*this) + float(o); }
    __half& operator-=(__half o) { return *this = float(*this) - float(o); }
    __half& operator*=(__half o) { return *this = float(*this) * float(o); }
    __half& operator/=(__half o) { return *this = float(*this) / float(o); }
};
inline __half operator+(__half a, __half b) { return float(a) + float(b); }
inline __half operator-(__half a, __half b) { return float(a) - float(b); }
inline __half operator*(__half a, __half b) { return float(a) * float(b); }
inline __half operator/(__half a, __half b) { return float(a) / float(b); }
inline __half operator-(__half a) { return -float(a); }

struct alignas(4) __half2 {
    __half x, y;
    __half2() = default;
    __half2(__half a, __half b) : x(a), y(b) {}
};
inline __half2 operator+(__half2 a, __half2 b) { return {a.x + b.x, a.y + b.y}; }
inline __half2 operator-(__half2 a, __half2 b) { return {a.x - b.x, a.y - b.y}; }
inline __half2 operator*(__half2 a, __half2 b) { return {a.x * b.x, a.y * b.y}; }
inline __half2 operator/(__half2 a, __half2 b) { return {a.x / b.x, a.y / b.y}; }

typedef __half half;
typedef __half2 half2;
typedef uint16_t __half_raw_bits;

inline __half __float2half(float f) { return f; }
inline __half __float2half_rn(float f) { return f; }
// rounding toward zero / down / up (; missing before): the nearest half, then one step when it went the wrong way
inline __half __s2c_hstep(__half h, bool away) { __half r; uint16_t mag = h.__x & 0x7fffu; mag = away ? uint16_t(mag + 1) : uint16_t(mag - 1); r.__x = uint16_t((h.__x & 0x8000u) | mag); return r; }
inline __half __float2half_rz(float a) { __half h = a; float v = h; return a != a || (v < 0 ? -v : v) <= (a < 0 ? -a : a) ? h : __s2c_hstep(h, false); }
inline __half __float2half_rd(float a) { __half h = a; float v = h; if (a != a || v <= a) return h; if ((h.__x & 0x7fffu) == 0) { __half r; r.__x = 0x8001; return r; } return __s2c_hstep(h, !(v > 0.0f)); }
inline __half __float2half_ru(float a) { __half h = a; float v = h; if (a != a || v >= a) return h; if ((h.__x & 0x7fffu) == 0) { __half r; r.__x = 0x0001; return r; } return __s2c_hstep(h, !(v < 0.0f)); }
inline float __half2float(__half h) { return h; }
inline __half2 __float2half2_rn(float f) { return {f, f}; }
inline __half2 __floats2half2_rn(float a, float b) { return {a, b}; }
inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
inline float __low2float(__half2 h) { return h.x; }
inline float __high2float(__half2 h) { return h.y; }
inline __half __low2half(__half2 h) { return h.x; }
inline __half __high2half(__half2 h) { return h.y; }
inline unsigned short __half_as_ushort(__half h) { return h.__x; }
inline __half __ushort_as_half(unsigned short u) { __half h; h.__x = u; return h; }

// Half-precision intrinsics, for kernels compiled for the CPU (CPU mode): computed in float and
// rounded to half after each operation, like the GPU's half arithmetic.
inline __half __hadd(__half a, __half b) { return a + b; }
inline __half __hsub(__half a, __half b) { return a - b; }
inline __half __hmul(__half a, __half b) { return a * b; }
inline __half __hdiv(__half a, __half b) { return a / b; }
inline __half __hneg(__half a) { return -a; }
inline __half __hfma(__half a, __half b, __half c) { return float(a) * float(b) + float(c); }
inline __half __hmax(__half a, __half b) { return float(a) > float(b) ? a : b; }
inline __half __hmin(__half a, __half b) { return float(a) < float(b) ? a : b; }
inline bool __heq(__half a, __half b) { return float(a) == float(b); }
inline bool __hne(__half a, __half b) { return float(a) != float(b); }
inline bool __hlt(__half a, __half b) { return float(a) < float(b); }
inline bool __hle(__half a, __half b) { return float(a) <= float(b); }
inline bool __hgt(__half a, __half b) { return float(a) > float(b); }
inline bool __hge(__half a, __half b) { return float(a) >= float(b); }
inline __half hsqrt(__half a) { return __half(std::sqrt(float(a))); }
inline __half hexp(__half a) { return __half(std::exp(float(a))); }
inline __half hlog(__half a) { return __half(std::log(float(a))); }
inline __half2 __hadd2(__half2 a, __half2 b) { return a + b; }
inline __half2 __hsub2(__half2 a, __half2 b) { return a - b; }
inline __half2 __hmul2(__half2 a, __half2 b) { return a * b; }
inline __half2 __h2div(__half2 a, __half2 b) { return a / b; }
inline __half2 __hneg2(__half2 a) { return {-a.x, -a.y}; }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return {__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)}; }
inline __half2 __half2half2(__half a) { return {a, a}; }
inline __half2 __low2half2(__half2 h) { return {h.x, h.x}; }
inline __half2 __high2half2(__half2 h) { return {h.y, h.y}; }
inline __half2 __lowhigh2highlow(__half2 h) { return {h.y, h.x}; }
inline __half2 __lows2half2(__half2 a, __half2 b) { return {a.x, b.x}; }
inline __half2 __highs2half2(__half2 a, __half2 b) { return {a.y, b.y}; }
inline float2 __half22float2(__half2 h) { return {float(h.x), float(h.y)}; }
inline __half2 __float22half2_rn(float2 f) { return {f.x, f.y}; }
