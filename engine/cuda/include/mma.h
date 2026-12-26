// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA w17: nvcuda::wmma (mma.h) for C++ (host code and the CPU path). The Metal side is the same code in
// s2cc's prelude (patch_w17a.py). There are no tensor cores: each lane of a warp computes its own share.
//
// Layout (SSD2CUDA's own; CUDA leaves it unspecified): an M x N accumulator has E = M*N/32 elements per lane, a block
// of R rows x C columns (C = 4, or E when E < 4; R = E / C). Lane l has rows (l / (N/C))*R .. +R-1 and columns
// (l % (N/C))*C .. +C-1; element i is row i / C, column i % C of its block. matrix_a fragments hold the lane's R rows of
// A (K values each), matrix_b fragments its C columns of B. No lane needs another lane's values, so no warp-level
// exchange is needed, on any SIMD width.
// Element-wise use of x[] (scaling, conversion) works as in CUDA. Shapes: N of 8, 16 or 32, M*N a multiple of 32.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "cuda_fp16.h"
#include "cuda_bf16.h"   // w21i

namespace s2c { namespace cpu { inline unsigned laneId(); } }

#include <s2c_cc_claim.h>
namespace s2c_wmma_claim {
struct Claim { Claim() { s2c_cc::claim(8); } };
static Claim claim;
}  // namespace s2c_wmma_claim

namespace nvcuda {
namespace wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };
namespace precision {
struct tf32 {};
}

namespace s2c_detail {
template <class T> struct elem { typedef T type; };
template <> struct elem<precision::tf32> { typedef float type; };
template <class Use, int M, int N, int K> struct count;
template <int M, int N> struct shape {
    enum { E = M * N / 32, C = E < 4 ? E : 4, R = E / C, NC = N / C };
};
template <int M, int N, int K> struct count<matrix_a, M, N, K> { enum { value = shape<M, N>::R * K }; };
template <int M, int N, int K> struct count<matrix_b, M, N, K> { enum { value = shape<M, N>::C * K }; };
template <int M, int N, int K> struct count<accumulator, M, N, K> { enum { value = M * N / 32 }; };
inline unsigned idx(row_major, int r, int k, unsigned ld) { return unsigned(r) * ld + unsigned(k); }
inline unsigned idx(col_major, int r, int k, unsigned ld) { return unsigned(k) * ld + unsigned(r); }
inline float val(float x) { return x; }
inline float val(__half x) { return float(x); }
inline float val(__nv_bfloat16 x) { return float(x); }   // w21i
inline double val(double x) { return x; }
inline int val(int x) { return x; }
inline int val(signed char x) { return x; }
inline int val(unsigned char x) { return x; }
inline int val(char x) { return x; }
}  // namespace s2c_detail

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment {
    typedef typename s2c_detail::elem<T>::type element_type;
    typedef element_type storage_element_type;
    enum { num_elements = s2c_detail::count<Use, M, N, K>::value };
    element_type x[num_elements];
};

template <class Use, int M, int N, int K, class T, class L, class V>
inline void fill_fragment(fragment<Use, M, N, K, T, L>& f, const V& v) {
    for (int i = 0; i < f.num_elements; ++i) f.x[i] = typename fragment<Use, M, N, K, T, L>::element_type(v);
}

template <int M, int N, int K, class T, class L, class P>
inline void load_matrix_sync(unsigned l, fragment<matrix_a, M, N, K, T, L>& f, P p, unsigned ldm) {
    typedef s2c_detail::shape<M, N> S;
    const int r0 = int(l % 32u) / S::NC * S::R;
    for (int r = 0; r < S::R; ++r)
        for (int k = 0; k < K; ++k) f.x[r * K + k] = p[s2c_detail::idx(L(), r0 + r, k, ldm)];
}
template <int M, int N, int K, class T, class L, class P>
inline void load_matrix_sync(unsigned l, fragment<matrix_b, M, N, K, T, L>& f, P p, unsigned ldm) {
    typedef s2c_detail::shape<M, N> S;
    const int c0 = int(l % 32u) % S::NC * S::C;
    for (int c = 0; c < S::C; ++c)
        for (int k = 0; k < K; ++k) f.x[c * K + k] = p[s2c_detail::idx(L(), k, c0 + c, ldm)];
}
template <int M, int N, int K, class T, class P>
inline void load_matrix_sync(unsigned l, fragment<accumulator, M, N, K, T>& f, P p, unsigned ldm, layout_t layout) {
    typedef s2c_detail::shape<M, N> S;
    const int r0 = int(l % 32u) / S::NC * S::R, c0 = int(l % 32u) % S::NC * S::C;
    for (int i = 0; i < S::E; ++i) {
        const unsigned r = unsigned(r0 + i / S::C), c = unsigned(c0 + i % S::C);
        f.x[i] = layout == mem_row_major ? p[r * ldm + c] : p[c * ldm + r];
    }
}
template <int M, int N, int K, class T, class P>
inline void store_matrix_sync(unsigned l, P p, const fragment<accumulator, M, N, K, T>& f, unsigned ldm, layout_t layout) {
    typedef s2c_detail::shape<M, N> S;
    const int r0 = int(l % 32u) / S::NC * S::R, c0 = int(l % 32u) % S::NC * S::C;
    for (int i = 0; i < S::E; ++i) {
        const unsigned r = unsigned(r0 + i / S::C), c = unsigned(c0 + i % S::C);
        if (layout == mem_row_major) p[r * ldm + c] = f.x[i];
        else p[c * ldm + r] = f.x[i];
    }
}
template <int M, int N, int K, class Ta, class La, class Tb, class Lb, class Tc>
inline void mma_sync(fragment<accumulator, M, N, K, Tc>& d, const fragment<matrix_a, M, N, K, Ta, La>& a,
                     const fragment<matrix_b, M, N, K, Tb, Lb>& b, const fragment<accumulator, M, N, K, Tc>& c,
                     bool = false) {
    typedef s2c_detail::shape<M, N> S;
    decltype(s2c_detail::val(a.x[0])) va[S::R * K];
    decltype(s2c_detail::val(b.x[0])) vb[S::C * K];
    for (int j = 0; j < S::R * K; ++j) va[j] = s2c_detail::val(a.x[j]);
    for (int j = 0; j < S::C * K; ++j) vb[j] = s2c_detail::val(b.x[j]);
    for (int i = 0; i < S::E; ++i) {
        const int r = i / S::C, cc = i % S::C;
        auto s = s2c_detail::val(c.x[i]);
        for (int k = 0; k < K; ++k) s += va[r * K + k] * vb[cc * K + k];
        d.x[i] = typename fragment<accumulator, M, N, K, Tc>::element_type(s);
    }
}

// Without the lane (device code compiled for the CPU, where s2cc does not add it): the CUDA thread being run.
template <class F, class P> inline void load_matrix_sync(F& f, P p, unsigned ldm) {
    load_matrix_sync(s2c::cpu::laneId(), f, p, ldm);
}
template <class F, class P> inline void load_matrix_sync(F& f, P p, unsigned ldm, layout_t layout) {
    load_matrix_sync(s2c::cpu::laneId(), f, p, ldm, layout);
}
template <class F, class P> inline void store_matrix_sync(P p, const F& f, unsigned ldm, layout_t layout) {
    store_matrix_sync(s2c::cpu::laneId(), p, f, ldm, layout);
}

inline float __float_to_tf32(float x) {
    unsigned u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) != 0x7f800000u) u = (u + 0x1000u) & 0xffffe000u;   // nearest, ties away from zero
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
}  // namespace wmma
}  // namespace nvcuda
