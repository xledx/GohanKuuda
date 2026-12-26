// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA: CUDA Tile C++ (cuda::tiles) for the CPU versions of kernels (w17t, 2026-12-15).
// A tile is an array on the heap and every operation runs at once, one block per worker thread. Only what the
// cuda-samples use is here (9_CUDA_Tile); anything else stops the build with the compiler's message. The hints
// ([[ cutile::hint(...) ]]) change only speed on NVIDIA's GPUs; s2cc removes them.
#pragma once
#include "cuda_fp16.h"
#include "s2c_cpu.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

namespace s2c {
/// A float template parameter of a tile kernel (C++20 in nvcc; this clang has only class types there).
struct TileFloat {
    float v;
    constexpr TileFloat(float x) : v(x) {}
    constexpr operator float() const { return v; }
};
}  // namespace s2c

namespace cuda {
namespace tiles {

template <int... E> struct shape {
    static constexpr int rank = int(sizeof...(E));
    static constexpr std::array<int, sizeof...(E)> dims{{E...}};
    static constexpr size_t size = (size_t(1) * ... * size_t(E));
    static_assert(((E > 0) && ...), "tile sizes must be positive");
    constexpr shape() = default;
    template <class... I, std::enable_if_t<(sizeof...(I) > 0) && sizeof...(I) == sizeof...(E), int> = 0>
    constexpr shape(I...) {}
};
template <class... I, std::enable_if_t<(sizeof...(I) > 0), int> = 0> shape(I...) -> shape<int(I::value)...>;

namespace literals {
template <char... C> constexpr auto operator""_ic() {
    constexpr int value = [] { int v = 0; for (char c : {C...}) if (c != '\'') v = v * 10 + (c - '0'); return v; }();
    static_assert(((C == '\'' || (C >= '0' && C <= '9')) && ...), "only decimal _ic constants are supported");
    return std::integral_constant<int, value>();
}
}  // namespace literals

inline constexpr size_t dynamic_extent = size_t(-1);
template <class Index, size_t... E> struct extents {
    static constexpr int rank = int(sizeof...(E));
    std::array<long long, sizeof...(E)> dims{{(E == dynamic_extent ? 0 : (long long)E)...}};
    constexpr extents() = default;
    template <class... I, std::enable_if_t<(sizeof...(I) > 0) && sizeof...(I) == sizeof...(E), int> = 0>
    constexpr extents(I... i) : dims{{(long long)i...}} {}
};
template <class... I, std::enable_if_t<(std::is_convertible_v<I, long long> && ...) && (sizeof...(I) > 0), int> = 0>
extents(I...) -> extents<size_t, (sizeof(I) ? dynamic_extent : 0)...>;

template <class Ext> struct layout_right_mapping {
    Ext ext;
    constexpr layout_right_mapping(Ext e) : ext(e) {}
};

template <class T, class Ext> struct tensor_span {
    T* ptr;
    Ext ext;
    constexpr tensor_span(T* p, Ext e) : ptr(p), ext(e) {}
    constexpr tensor_span(T* p, layout_right_mapping<Ext> m) : ptr(p), ext(m.ext) {}
};
template <class T, class I, size_t... E> tensor_span(T*, extents<I, E...>) -> tensor_span<T, extents<I, E...>>;
template <class T, class Ext> tensor_span(T*, layout_right_mapping<Ext>) -> tensor_span<T, Ext>;

template <class T, class Shape> class tile {
    std::unique_ptr<T[]> d_;
public:
    using value_type = T;
    using shape_type = Shape;
    static constexpr size_t count = Shape::size;
    tile() : d_(new T[count]()) {}
    tile(const tile& o) : d_(new T[count]) { for (size_t i = 0; i < count; ++i) d_[i] = o.d_[i]; }
    tile(tile&& o) : d_(std::move(o.d_)) { o.d_.reset(new T[count]()); }
    tile& operator=(const tile& o) { for (size_t i = 0; i < count; ++i) d_[i] = o.d_[i]; return *this; }
    tile& operator=(tile&& o) { std::swap(d_, o.d_); return *this; }
    T* data() { return d_.get(); }
    const T* data() const { return d_.get(); }
};

namespace detail {
template <class T> struct is_tile : std::false_type {};
template <class T, class S> struct is_tile<tile<T, S>> : std::true_type {};
template <class T> inline constexpr bool is_tile_v = is_tile<std::decay_t<T>>::value;

/// Element type of an operation on two element types. __half with a wider floating type gives that type.
template <class A, class B> struct promote { using type = std::common_type_t<A, B>; };
template <class A> struct promote<A, A> { using type = A; };
template <class B> struct promote<__half, B> { using type = std::conditional_t<std::is_floating_point_v<B>, B, __half>; };
template <class A> struct promote<A, __half> { using type = std::conditional_t<std::is_floating_point_v<A>, A, __half>; };
template <> struct promote<__half, __half> { using type = __half; };
template <class A, class B> using promote_t = typename promote<A, B>::type;

/// Shape of an elementwise operation: sizes are matched from the last dimension, and a 1 (or no dimension) stretches.
template <class A, class B, class Seq> struct joined;
template <class S> constexpr int dimFromEnd(int back) { return back < S::rank ? S::dims[size_t(S::rank - 1 - back)] : 1; }
template <class A, class B> constexpr int joinDim(int back) {
    const int a = dimFromEnd<A>(back), b = dimFromEnd<B>(back);
    return a == b || b == 1 ? a : a == 1 ? b : 0;   // 0: the sizes do not match (shape's static_assert stops it)
}
template <class A, class B, int... I> struct joined<A, B, std::integer_sequence<int, I...>> {
    using type = shape<joinDim<A, B>(int(sizeof...(I)) - 1 - I)...>;
};
template <class A, class B> using joined_t =
    typename joined<A, B, std::make_integer_sequence<int, (A::rank > B::rank ? A::rank : B::rank)>>::type;

template <class S> constexpr std::array<size_t, size_t(S::rank) + 1> strides() {
    std::array<size_t, size_t(S::rank) + 1> s{};
    size_t n = 1;
    for (int i = S::rank - 1; i >= 0; --i) { s[size_t(i)] = n; n *= size_t(S::dims[size_t(i)]); }
    return s;
}

template <class To, class T, class From> tile<T, To> stretch(const tile<T, From>& x) {
    static_assert(std::is_same_v<joined_t<From, To>, To>, "a tile of this shape cannot be broadcast to that shape");
    tile<T, To> r;
    constexpr auto from = strides<From>();
    constexpr auto to = strides<To>();
    for (size_t i = 0; i < To::size; ++i) {
        size_t at = 0;
        for (int d = 0; d < From::rank; ++d) {
            const int o = d + To::rank - From::rank;
            if (From::dims[size_t(d)] != 1) at += (i / to[size_t(o)]) % size_t(To::dims[size_t(o)]) * from[size_t(d)];
        }
        r.data()[i] = x.data()[at];
    }
    return r;
}

/// The tile's elements in shape To, without a copy when the shape is the same.
template <class To, class T, class From> struct View {
    tile<T, To> own;
    const T* p;
    View(const tile<T, From>& x) : own(stretch<To>(x)), p(own.data()) {}
};
template <class To, class T> struct View<To, T, To> {
    const T* p;
    View(const tile<T, To>& x) : p(x.data()) {}
};

template <class R, class A, class SA, class B, class SB, class F>
auto binary(const tile<A, SA>& a, const tile<B, SB>& b, F f) {
    using S = joined_t<SA, SB>;
    View<S, A, SA> va(a);
    View<S, B, SB> vb(b);
    tile<R, S> r;
    R* out = r.data();
    for (size_t i = 0; i < S::size; ++i) out[i] = f(va.p[i], vb.p[i]);
    return r;
}
template <class T> tile<T, shape<1>> one(T v) { tile<T, shape<1>> r; r.data()[0] = v; return r; }

/// A plain number next to a tile takes the tile's element type, except that a floating number makes integers floating.
template <class T, class V> using scalar_t = std::conditional_t<
    std::is_integral_v<T> && !std::is_integral_v<V>, V, std::conditional_t<std::is_same_v<T, bool>, V, T>>;
template <class V> inline constexpr bool is_number_v = std::is_arithmetic_v<V> || std::is_same_v<V, __half>;
}  // namespace detail

#define S2C_TILE_OP(op, RESULT)                                                                                        \
    template <class A, class SA, class B, class SB, std::enable_if_t<!std::is_pointer_v<A> && !std::is_pointer_v<B>, int> = 0> \
    auto operator op(const tile<A, SA>& a, const tile<B, SB>& b) {                                                     \
        using P = detail::promote_t<A, B>; (void)sizeof(P);                                                            \
        return detail::binary<RESULT>(a, b, [](A x, B y) { return RESULT(P(x) op P(y)); });                            \
    }                                                                                                                  \
    template <class A, class SA, class V, std::enable_if_t<!std::is_pointer_v<A> && detail::is_number_v<V>, int> = 0>   \
    auto operator op(const tile<A, SA>& a, V v) { return a op detail::one(detail::scalar_t<A, V>(v)); }                \
    template <class A, class SA, class V, std::enable_if_t<!std::is_pointer_v<A> && detail::is_number_v<V>, int> = 0>   \
    auto operator op(V v, const tile<A, SA>& a) { return detail::one(detail::scalar_t<A, V>(v)) op a; }
S2C_TILE_OP(+, P)
S2C_TILE_OP(-, P)
S2C_TILE_OP(*, P)
S2C_TILE_OP(/, P)
S2C_TILE_OP(%, P)
S2C_TILE_OP(&, P)
S2C_TILE_OP(|, P)
S2C_TILE_OP(^, P)
S2C_TILE_OP(<, bool)
S2C_TILE_OP(<=, bool)
S2C_TILE_OP(>, bool)
S2C_TILE_OP(>=, bool)
S2C_TILE_OP(==, bool)
S2C_TILE_OP(!=, bool)
#undef S2C_TILE_OP

/// pointer + tile of indices, and tile of pointers + tile of indices: a tile of pointers.
template <class T, class I, class S, std::enable_if_t<std::is_integral_v<I>, int> = 0>
tile<T*, S> operator+(T* p, const tile<I, S>& i) {
    tile<T*, S> r;
    for (size_t k = 0; k < S::size; ++k) r.data()[k] = p + (long long)i.data()[k];
    return r;
}
template <class T, class SP, class I, class SI, std::enable_if_t<std::is_integral_v<I>, int> = 0>
auto operator+(const tile<T*, SP>& p, const tile<I, SI>& i) {
    return detail::binary<T*>(p, i, [](T* q, I n) { return q + (long long)n; });
}

// MARK: - Making and reshaping tiles

template <class Tile> Tile full(typename Tile::value_type v) {
    Tile r;
    for (size_t i = 0; i < Tile::count; ++i) r.data()[i] = v;
    return r;
}
template <class Tile> Tile zeros() { return Tile(); }
template <class Tile> Tile iota() {
    Tile r;
    for (size_t i = 0; i < Tile::count; ++i) r.data()[i] = typename Tile::value_type(i);
    return r;
}
template <class To, class T, class From> tile<T, To> reshape(const tile<T, From>& x, To = To()) {
    static_assert(To::size == From::size, "reshape must keep the number of elements");
    tile<T, To> r;
    for (size_t i = 0; i < To::size; ++i) r.data()[i] = x.data()[i];
    return r;
}
template <class To, class T, class From> tile<T, To> broadcast(const tile<T, From>& x, To = To()) { return detail::stretch<To>(x); }
template <class U, class T, class S> tile<U, S> element_cast(const tile<T, S>& x) {
    tile<U, S> r;
    for (size_t i = 0; i < S::size; ++i) r.data()[i] = U(x.data()[i]);
    return r;
}
template <class T, int M, int N> tile<T, shape<N, M>> transpose(const tile<T, shape<M, N>>& x) {
    tile<T, shape<N, M>> r;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) r.data()[size_t(j) * M + i] = x.data()[size_t(i) * N + j];
    return r;
}

// MARK: - Arithmetic

template <class T, class S> tile<T, S> rsqrt(const tile<T, S>& x) {
    using W = std::conditional_t<std::is_same_v<T, __half>, float, T>;
    tile<T, S> r;
    for (size_t i = 0; i < S::size; ++i) r.data()[i] = T(W(1) / std::sqrt(W(x.data()[i])));
    return r;
}

namespace detail {
template <class S, int Axis, class Seq> struct reduced;
template <class S, int Axis, int... I> struct reduced<S, Axis, std::integer_sequence<int, I...>> {
    using type = shape<(I == Axis ? 1 : S::dims[size_t(I)])...>;
};
}  // namespace detail
/// Sum along one dimension, which stays with size 1.
template <int Axis, class T, class S> auto sum(const tile<T, S>& x) {
    static_assert(Axis >= 0 && Axis < S::rank, "no such dimension");
    using R = typename detail::reduced<S, Axis, std::make_integer_sequence<int, S::rank>>::type;
    using W = std::conditional_t<std::is_same_v<T, __half>, float, T>;
    tile<T, R> r;
    constexpr size_t inner = detail::strides<S>()[size_t(Axis)], n = size_t(S::dims[size_t(Axis)]);
    for (size_t i = 0; i < R::size; ++i) {
        const size_t base = i / inner * inner * n + i % inner;
        W acc = W(0);
        for (size_t k = 0; k < n; ++k) acc += W(x.data()[base + k * inner]);
        r.data()[i] = T(acc);
    }
    return r;
}
template <class T, class S, int Axis> auto sum(const tile<T, S>& x, std::integral_constant<int, Axis>) { return sum<Axis>(x); }

/// acc + a x b: [M,K] x [K,N], or the same with one batch dimension in front; computed in acc's type.
template <class A, class SA, class B, class SB, class C, class SC>
tile<C, SC> mma(const tile<A, SA>& a, const tile<B, SB>& b, const tile<C, SC>& acc) {
    constexpr int R = SC::rank;
    static_assert((R == 2 || R == 3) && SA::rank == R && SB::rank == R, "mma takes 2-D tiles, or 3-D with a batch dimension");
    constexpr size_t Q = R == 3 ? size_t(SC::dims[0]) : 1, M = size_t(SC::dims[R - 2]), N = size_t(SC::dims[R - 1]), K = size_t(SA::dims[R - 1]);
    static_assert(SA::size == Q * M * K && SB::size == Q * K * N && size_t(SA::dims[R - 2]) == M && size_t(SB::dims[R - 1]) == N, "mma: the shapes do not match");
    const tile<C, SA> fa = element_cast<C>(a);
    const tile<C, SB> fb = element_cast<C>(b);
    tile<C, SC> r(acc);
    for (size_t q = 0; q < Q; ++q)
        for (size_t m = 0; m < M; ++m) {
            C* __restrict__ out = r.data() + (q * M + m) * N;
            for (size_t k = 0; k < K; ++k) {
                const C v = fa.data()[(q * M + m) * K + k];
                const C* __restrict__ row = fb.data() + (q * K + k) * N;
                for (size_t n = 0; n < N; ++n) out[n] += v * row[n];
            }
        }
    return r;
}

// MARK: - Memory

/// A tensor cut into tiles; a tile is named by its place in each dimension. Elements outside the tensor read as 0
/// and are not written (the _masked forms); load and store promise that there are none, and check all the same.
template <class T, class Ext, class Shape> class partition_view {
    static_assert(Ext::rank == Shape::rank, "the tile shape and the tensor must have the same number of dimensions");
    static constexpr int R = Shape::rank;
    tensor_span<T, Ext> s_;

    /// f(position in the tile, address) for each element of the tile that lies in the tensor, row by row.
    template <class F> void visit(const std::array<long long, size_t(R)>& at, F f) const {
        const auto& dims = s_.ext.dims;
        for (size_t i = 0; i < Shape::size; i += size_t(Shape::dims[size_t(R - 1)])) {
            long long off = 0;
            size_t rest = i;
            bool inside = true;
            std::array<long long, size_t(R)> c{};
            for (int d = R - 1; d >= 0; --d) {
                c[size_t(d)] = at[size_t(d)] * Shape::dims[size_t(d)] + (long long)(rest % size_t(Shape::dims[size_t(d)]));
                rest /= size_t(Shape::dims[size_t(d)]);
                if (d < R - 1 && (c[size_t(d)] < 0 || c[size_t(d)] >= dims[size_t(d)])) inside = false;
            }
            if (!inside) continue;
            for (int d = 0; d < R; ++d) off = off * dims[size_t(d)] + c[size_t(d)];
            const long long first = c[size_t(R - 1)], n = dims[size_t(R - 1)];
            for (long long k = 0; k < Shape::dims[size_t(R - 1)]; ++k)
                if (first + k >= 0 && first + k < n) f(i + size_t(k), s_.ptr + off + k);
        }
    }

public:
    using tile_type = tile<std::remove_cv_t<T>, Shape>;
    partition_view(tensor_span<T, Ext> s, Shape) : s_(s) {}
    template <class... I> tile_type load_masked(I... at) const {
        static_assert(sizeof...(I) == size_t(R), "one tile index per dimension");
        tile_type r;
        visit({{(long long)at...}}, [&](size_t i, T* p) { r.data()[i] = *p; });
        return r;
    }
    template <class U, class... I> void store_masked(const tile<U, Shape>& v, I... at) const {
        static_assert(std::is_same_v<U, std::remove_cv_t<T>>, "the tile's element type is not the tensor's (use element_cast)");
        static_assert(sizeof...(I) == size_t(R), "one tile index per dimension");
        visit({{(long long)at...}}, [&](size_t i, T* p) { *p = v.data()[i]; });
    }
    template <class... I> tile_type load(I... at) const { return load_masked(at...); }
    template <class U, class... I> void store(const tile<U, Shape>& v, I... at) const { store_masked(v, at...); }
};

/// Elements at a tile of addresses; `pad` where the mask is false (those addresses are not read).
template <class T, class S, class SM, class V>
auto load_masked(const tile<T*, S>& p, const tile<bool, SM>& mask, V pad) {
    detail::View<S, bool, SM> m(mask);
    tile<std::remove_cv_t<T>, S> r;
    for (size_t i = 0; i < S::size; ++i) r.data()[i] = m.p[i] ? *p.data()[i] : std::remove_cv_t<T>(pad);
    return r;
}
template <class T, class S, class SV, class SM>
void store_masked(const tile<T*, S>& p, const tile<T, SV>& v, const tile<bool, SM>& mask) {
    detail::View<S, T, SV> x(v);
    detail::View<S, bool, SM> m(mask);
    for (size_t i = 0; i < S::size; ++i) if (m.p[i]) *p.data()[i] = x.p[i];
}

// MARK: - Promises about values, the block, and loops

template <class T, int N> constexpr T* assume_aligned(T* p, std::integral_constant<int, N>) { return p; }
template <int N, class T> constexpr T* assume_aligned(T* p) { return p; }
template <class T, int N> constexpr T assume_divisible(T v, std::integral_constant<int, N>) { return v; }
template <int N, class T> constexpr T assume_divisible(T v) { return v; }

struct block_index { int x, y, z; };
inline block_index bid() { const uint3 b = ::s2c::cpu::t->blockIdx; return {int(b.x), int(b.y), int(b.z)}; }
inline block_index num_blocks() { const auto g = ::s2c::cpu::t->gridDim; return {int(g.x), int(g.y), int(g.z)}; }

template <class T> struct irange_t {
    struct iterator {
        T v, step;
        T operator*() const { return v; }
        iterator& operator++() { v = T(v + step); return *this; }
        bool operator!=(const iterator& end) const { return v < end.v; }
    };
    T first, last, step;
    iterator begin() const { return {first, step}; }
    iterator end() const { return {last, step}; }
};
template <class A, class B, class C = int> auto irange(A first, B last, C step = C(1)) {
    using T = std::common_type_t<A, B, C>;
    return irange_t<T>{T(first), T(last), T(step)};
}

}  // namespace tiles
}  // namespace cuda
