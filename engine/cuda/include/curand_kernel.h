// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: the device side of cuRAND (XORWOW generator) for CPU mode (SSD2CUDA_DEVICE=cpu
// or s2cc -cpu-only). GPU (Metal) mode uses s2cc's Metal version of the same generator.
//
// Written for SSD2CUDA from Marsaglia's xorwow ("Xorshift RNGs", Journal of Statistical Software, 2003),
// Box and Muller (1958) for normal values, SplitMix64 (Steele, Lea, Flood, OOPSLA 2014) with Stafford's
// Mix13 constants to mix the seed, and the cuRAND documentation of the interface (README: references).
// Not checked against NVIDIA's cuRAND:
//   - The numbers are NOT the same as cuRAND's for the same seed (the seed is mixed differently), so a
//     program gets different, but equally valid, random numbers.
//   - As in cuRAND, each subsequence starts 2^67 numbers after the previous one, so the threads'
//     streams do not overlap; skipahead/skipahead_sequence jump exactly (by matrix powers over GF(2)).
//   - curand_uniform returns (0, 1], curand_normal uses the Box-Muller transform and keeps the second
//     value for the next call, as cuRAND does.
#pragma once

#include "s2c_runtime.h"

#include <cmath>
#include <cstdint>
#include <cstring>

struct curandStateXORWOW {
    unsigned int d, v[5];
    int boxmuller_flag;
    int boxmuller_flag_double;
    float boxmuller_extra;
    double boxmuller_extra_double;
};
typedef curandStateXORWOW curandStateXORWOW_t;
typedef curandStateXORWOW curandState_t;
typedef curandStateXORWOW curandState;

namespace s2c {
namespace rand {

/// The xorshift part of xorwow is linear over GF(2) on its 160 state bits; a jump of n steps is the
/// n-th power of that 160x160 bit matrix. Rows are 5 words; row i holds the bits that feed state bit i.
struct Matrix {
    uint32_t row[160][5];
};

inline void step(uint32_t v[5]) {
    uint32_t t = v[0] ^ (v[0] >> 2);
    v[0] = v[1]; v[1] = v[2]; v[2] = v[3]; v[3] = v[4];
    v[4] = (v[4] ^ (v[4] << 4)) ^ (t ^ (t << 1));
}

inline void apply(const Matrix& m, uint32_t v[5]) {
    uint32_t r[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 160; ++i) {
        uint32_t acc = 0;
        for (int w = 0; w < 5; ++w) acc ^= m.row[i][w] & v[w];
        acc = (uint32_t)__builtin_popcount(acc) & 1u;
        r[i / 32] |= acc << (i % 32);
    }
    std::memcpy(v, r, sizeof r);
}

inline Matrix multiply(const Matrix& a, const Matrix& b) {   // a * b: apply b, then a
    Matrix c;
    for (int i = 0; i < 160; ++i) {
        uint32_t r[5] = {0, 0, 0, 0, 0};
        for (int k = 0; k < 160; ++k)
            if ((a.row[i][k / 32] >> (k % 32)) & 1u)
                for (int w = 0; w < 5; ++w) r[w] ^= b.row[k][w];
        std::memcpy(c.row[i], r, sizeof r);
    }
    return c;
}

/// powers()[k] is the matrix of 2^k steps, k = 0 .. 130 (enough for subsequences below 2^64).
inline const Matrix* powers() {
    static const Matrix* table = [] {
        Matrix* p = new Matrix[131];
        for (int col = 0; col < 160; ++col) {   // one step, column by column
            uint32_t v[5] = {0, 0, 0, 0, 0};
            v[col / 32] = 1u << (col % 32);
            step(v);
            for (int i = 0; i < 160; ++i) {
                if (col == 0) std::memset(p[0].row[i], 0, sizeof p[0].row[i]);
                if ((v[i / 32] >> (i % 32)) & 1u) p[0].row[i][col / 32] |= 1u << (col % 32);
            }
        }
        for (int k = 1; k < 131; ++k) p[k] = multiply(p[k - 1], p[k - 1]);
        return p;
    }();
    return table;
}

/// The matrices as 4-bit tables, for fast jumps: matrix k at word k * 3200; group g (state bits 4g .. 4g+3) and value x
/// (those 4 bits) at word (g * 16 + x) * 5 hold the 5 words that x adds to the result. A jump is 40 lookups and xors,
/// in place of 160 row parities. Used by the CPU (about 5 times faster there, GohanKuuda fields_20261209 curand_check);
/// the GPU keeps the row form (deviceJumpTable), whose loads are the same for all threads of a SIMD group and so faster there.
inline const uint32_t* nibbles() {
    static const uint32_t* table = [] {
        uint32_t* t = new uint32_t[131 * 3200];
        const Matrix* p = powers();
        for (int k = 0; k < 131; ++k) {
            uint32_t col[160][5];   // column j: the result of state bit j alone
            std::memset(col, 0, sizeof col);
            for (int i = 0; i < 160; ++i)
                for (int j = 0; j < 160; ++j)
                    if ((p[k].row[i][j / 32] >> (j % 32)) & 1u) col[j][i / 32] |= 1u << (i % 32);
            uint32_t* m = t + k * 3200;
            for (int g = 0; g < 40; ++g)
                for (int x = 0; x < 16; ++x)
                    for (int w = 0; w < 5; ++w) {
                        uint32_t a = 0;
                        for (int b = 0; b < 4; ++b)
                            if ((x >> b) & 1) a ^= col[g * 4 + b][w];
                        m[(g * 16 + x) * 5 + w] = a;
                    }
        }
        return t;
    }();
    return table;
}

/// The same table in GPU-visible memory, for the GPU's curand_init and skipahead (s2cc binds it to kernels
/// that use them): matrix k at word k * 800, row i at word i * 5 of it.
inline const void* deviceJumpTable() {
    static void* table = [] {
        void* p = nullptr;
        cudaMalloc(&p, 131 * sizeof(Matrix));
        std::memcpy(p, powers(), 131 * sizeof(Matrix));
        return p;
    }();
    return table;
}

/// Jumps the xorshift state by n * 2^shift steps.
inline void jump(uint32_t v[5], unsigned long long n, int shift) {
    const uint32_t* t = nibbles();
    for (int k = 0; n && k + shift < 131; ++k, n >>= 1) {
        if (!(n & 1ull)) continue;
        const uint32_t* m = t + (k + shift) * 3200;
        uint32_t r[5] = {0, 0, 0, 0, 0};
        for (int g = 0; g < 40; ++g) {
            const uint32_t* e = m + (g * 16 + ((v[g / 8] >> ((g % 8) * 4)) & 15u)) * 5;
            for (int w = 0; w < 5; ++w) r[w] ^= e[w];
        }
        std::memcpy(v, r, sizeof r);
    }
}

}  // namespace rand
}  // namespace s2c

inline void skipahead(unsigned long long n, curandStateXORWOW_t* state) {
    s2c::rand::jump(state->v, n, 0);
    state->d += (unsigned int)(362437ull * n);
}

inline void skipahead_sequence(unsigned long long n, curandStateXORWOW_t* state) {
    s2c::rand::jump(state->v, n, 67);
    // d moves by 362437 per step; 2^67 * n steps leave it unchanged modulo 2^32.
}

inline void curand_init(unsigned long long seed, unsigned long long subsequence, unsigned long long offset,
                        curandStateXORWOW_t* state) {
    // Marsaglia's starting values, mixed with the seed (SplitMix64-style), never all zero.
    unsigned long long z = seed + 0x9E3779B97F4A7C15ull;
    auto next = [&z] {
        unsigned long long x = (z += 0x9E3779B97F4A7C15ull);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return (unsigned int)(x ^ (x >> 31));
    };
    state->v[0] = 123456789u ^ next();
    state->v[1] = 362436069u ^ next();
    state->v[2] = 521288629u ^ next();
    state->v[3] = 88675123u ^ next();
    state->v[4] = 5783321u ^ next();
    if (!(state->v[0] | state->v[1] | state->v[2] | state->v[3] | state->v[4])) state->v[0] = 123456789u;
    state->d = 6615241u + next();
    state->boxmuller_flag = state->boxmuller_flag_double = 0;
    state->boxmuller_extra = 0;
    state->boxmuller_extra_double = 0;
    if (subsequence) skipahead_sequence(subsequence, state);
    if (offset) skipahead(offset, state);
}

inline unsigned int curand(curandStateXORWOW_t* state) {
    s2c::rand::step(state->v);
    state->d += 362437u;
    return state->v[4] + state->d;
}

inline float curand_uniform(curandStateXORWOW_t* state) {   // (0, 1]
    return curand(state) * 2.3283064e-10f + 2.3283064e-10f / 2.0f;
}

inline double curand_uniform_double(curandStateXORWOW_t* state) {   // (0, 1], 53 bits
    unsigned long long hi = curand(state), lo = curand(state);
    unsigned long long x = (hi << 21) ^ (lo >> 11);   // 53 random bits
    return (double)x * (1.0 / 9007199254740992.0) + (1.0 / 9007199254740992.0) / 2.0;
}

inline float2 curand_normal2(curandStateXORWOW_t* state) {
    float u = curand_uniform(state), w = curand_uniform(state);
    float s = std::sqrt(-2.0f * std::log(u)), a = 6.2831853071795864f * w;
    return make_float2(s * std::sin(a), s * std::cos(a));
}

inline float curand_normal(curandStateXORWOW_t* state) {
    if (state->boxmuller_flag) {
        state->boxmuller_flag = 0;
        return state->boxmuller_extra;
    }
    float2 r = curand_normal2(state);
    state->boxmuller_extra = r.y;
    state->boxmuller_flag = 1;
    return r.x;
}

inline double curand_normal_double(curandStateXORWOW_t* state) {
    if (state->boxmuller_flag_double) {
        state->boxmuller_flag_double = 0;
        return state->boxmuller_extra_double;
    }
    double u = curand_uniform_double(state), w = curand_uniform_double(state);
    double r = std::sqrt(-2.0 * std::log(u)), a = 6.283185307179586477 * w;
    state->boxmuller_extra_double = r * std::cos(a);
    state->boxmuller_flag_double = 1;
    return r * std::sin(a);
}

inline float curand_log_normal(curandStateXORWOW_t* state, float mean, float stddev) {
    return std::exp(mean + stddev * curand_normal(state));
}

inline double curand_log_normal_double(curandStateXORWOW_t* state, double mean, double stddev) {
    return std::exp(mean + stddev * curand_normal_double(state));
}

// w14: Sobol quasi-random numbers (cuRAND's curandStateSobol32/64 with curand_init(direction vectors, offset, state)).
// Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the names of the copyright holders nor the names of the
//       University of New South Wales and the University of Waikato
//       and its contributors may be used to endorse or promote products derived
//       from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// Direction vectors: Joe and Kuo's table (new-joe-kuo-6), dimension 1 = van der Corput, as in cuRAND; 16 dimensions here.
typedef unsigned int curandDirectionVectors32_t[32];
typedef unsigned long long curandDirectionVectors64_t[64];
enum curandDirectionVectorSet {
    CURAND_DIRECTION_VECTORS_32_JOEKUO6 = 101,
    CURAND_SCRAMBLED_DIRECTION_VECTORS_32_JOEKUO6 = 102,
    CURAND_DIRECTION_VECTORS_64_JOEKUO6 = 103,
    CURAND_SCRAMBLED_DIRECTION_VECTORS_64_JOEKUO6 = 104,
};
typedef enum curandDirectionVectorSet curandDirectionVectorSet_t;
struct curandStateSobol32 { unsigned int i, x, c; unsigned int direction_vectors[32]; };
typedef curandStateSobol32 curandStateSobol32_t;
struct curandStateSobol64 { unsigned long long i, x, c; unsigned long long direction_vectors[64]; };
typedef curandStateSobol64 curandStateSobol64_t;
inline int __s2c_sobol_low_zero(unsigned long long i) { int b = 0; while (i & 1ull) i >>= 1, ++b; return b; }   // the lowest 0 bit
inline void curand_init(const unsigned int* direction_vectors, unsigned int offset, curandStateSobol32_t* state) {
    state->i = offset; state->c = 0; state->x = 0;
    for (int b = 0; b < 32; ++b) state->direction_vectors[b] = direction_vectors[b];
    const unsigned int g = offset ^ (offset >> 1);   // Gray code
    for (int b = 0; b < 32; ++b) if ((g >> b) & 1u) state->x ^= direction_vectors[b];
}
inline void curand_init(const unsigned long long* direction_vectors, unsigned long long offset, curandStateSobol64_t* state) {
    state->i = offset; state->c = 0; state->x = 0;
    for (int b = 0; b < 64; ++b) state->direction_vectors[b] = direction_vectors[b];
    const unsigned long long g = offset ^ (offset >> 1);
    for (int b = 0; b < 64; ++b) if ((g >> b) & 1ull) state->x ^= direction_vectors[b];
}
inline unsigned int curand(curandStateSobol32_t* state) {
    const unsigned int r = state->x;
    state->x ^= state->direction_vectors[__s2c_sobol_low_zero(state->i) & 31];
    ++state->i;
    return r;
}
inline unsigned long long curand(curandStateSobol64_t* state) {
    const unsigned long long r = state->x;
    state->x ^= state->direction_vectors[__s2c_sobol_low_zero(state->i) & 63];
    ++state->i;
    return r;
}
inline float curand_uniform(curandStateSobol32_t* state) { return curand(state) * 2.3283064e-10f + 2.3283064e-10f / 2.0f; }
inline double curand_uniform_double(curandStateSobol32_t* state) { return curand(state) * 2.3283064365386963e-10 + 2.3283064365386963e-10 / 2.0; }
inline float curand_uniform(curandStateSobol64_t* state) { return float(curand(state) * 5.4210108624275222e-20 + 5.4210108624275222e-20 / 2.0); }
inline double curand_uniform_double(curandStateSobol64_t* state) { return curand(state) * 5.4210108624275222e-20 + 5.4210108624275222e-20 / 2.0; }
inline void skipahead(unsigned int n, curandStateSobol32_t* state) {
    const unsigned int i = state->i + n, g = i ^ (i >> 1);
    state->i = i; state->x = 0;
    for (int b = 0; b < 32; ++b) if ((g >> b) & 1u) state->x ^= state->direction_vectors[b];
}
/// The direction vectors of dimension d (0-based) for 32 or 64 bits.
template <typename U, int Bits> inline void __s2c_sobol_directions(int d, U* v) {
    static const int sA[16][3] = {{0, 0, 0}, {1, 0, 0}, {2, 1, 0}, {3, 1, 0}, {3, 2, 0}, {4, 1, 0}, {4, 4, 0}, {5, 2, 0},
                                  {5, 4, 0}, {5, 7, 0}, {5, 11, 0}, {5, 13, 0}, {5, 14, 0}, {6, 1, 0}, {6, 13, 0}, {6, 16, 0}};
    static const int mI[16][6] = {{0}, {1}, {1, 3}, {1, 3, 1}, {1, 1, 1}, {1, 1, 3, 3}, {1, 3, 5, 13}, {1, 1, 5, 5, 17},
                                  {1, 1, 5, 5, 5}, {1, 1, 7, 11, 19}, {1, 1, 5, 1, 1}, {1, 1, 1, 3, 11}, {1, 3, 5, 5, 31},
                                  {1, 3, 3, 9, 7, 49}, {1, 1, 1, 15, 21, 21}, {1, 3, 1, 13, 27, 49}};
    if (d == 0) { for (int b = 0; b < Bits; ++b) v[b] = U(1) << (Bits - 1 - b); return; }
    const int sdeg = sA[d][0], a = sA[d][1];
    for (int b = 0; b < Bits; ++b) {
        if (b < sdeg) { v[b] = U(mI[d][b]) << (Bits - 1 - b); continue; }
        U x = v[b - sdeg] ^ (v[b - sdeg] >> sdeg);
        for (int j = 1; j < sdeg; ++j) if ((a >> (sdeg - 1 - j)) & 1) x ^= v[b - j];
        v[b] = x;
    }
}
#define S2C_SOBOL_DIMENSIONS 16

#include "curand.h"   // the host API too, as with cuRAND (it needs the state above)
