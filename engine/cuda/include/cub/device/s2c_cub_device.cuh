// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA w14: CUB's device-wide algorithms used by the cuda-samples (DeviceTransform, DeviceFind,
// DeviceSegmentedScan). Written for SSD2CUDA; not NVIDIA's CUB. They are host calls: they wait for the GPU's work so
// far (cudaDeviceSynchronize) and run on the CPU over memory the CPU and the GPU share, so their results are CUB's but
// they are not GPU-parallel. The temporary storage protocol is kept: a first call with d_temp_storage == nullptr
// asks for the size (1 byte here), and the second call does the work.
#pragma once
#include "s2c_runtime.h"
#include <cuda/std/functional>
#include <cuda/std/tuple>
#include <cstddef>
#include <functional>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cub {
namespace s2c_detail {
inline bool sizeQuery(void* d_temp, std::size_t& bytes) {
    if (d_temp) return false;
    bytes = 1;
    return true;
}
template <class Tup, std::size_t... K> auto derefAt(Tup& t, std::ptrdiff_t i, std::index_sequence<K...>) {
    return std::make_tuple(std::get<K>(t)[i]...);
}
template <class Out, class V, std::size_t... K> void storeAt(Out& out, std::ptrdiff_t i, const V& v, std::index_sequence<K...>) {
    (void)std::initializer_list<int>{((std::get<K>(out)[i] = std::get<K>(v)), 0)...};
}
template <class T> struct isTuple : std::false_type {};
template <class... T> struct isTuple<std::tuple<T...>> : std::true_type {};
}  // namespace s2c_detail

struct DeviceTransform {
    /// out[i] = op(in0[i], in1[i], ...) for a tuple of inputs, into one output or a tuple of outputs.
    template <class... In, class Out, class Num, class Op>
    static cudaError_t Transform(std::tuple<In...> in, Out out, Num n, Op op, cudaStream_t = nullptr) {
        cudaDeviceSynchronize();
        for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)n; ++i) {
            auto args = s2c_detail::derefAt(in, i, std::index_sequence_for<In...>{});
            auto r = std::apply(op, args);
            store(out, i, r);
        }
        return cudaSuccess;
    }
    template <class InIt, class Out, class Num, class Op,
              class = typename std::enable_if<!s2c_detail::isTuple<InIt>::value>::type>
    static cudaError_t Transform(InIt in, Out out, Num n, Op op, cudaStream_t s = nullptr) {
        return Transform(std::make_tuple(in), out, n, op, s);
    }
private:
    template <class... O, class R> static void store(std::tuple<O...>& out, std::ptrdiff_t i, const R& r) {
        s2c_detail::storeAt(out, i, r, std::index_sequence_for<O...>{});
    }
    template <class O, class R> static void store(O& out, std::ptrdiff_t i, const R& r) { out[i] = r; }
};

struct DeviceFind {
    /// The index of the first item for which pred is true (num_items if none), written to *d_out.
    template <class In, class Out, class Pred, class Num>
    static cudaError_t FindIf(void* d_temp, std::size_t& bytes, In in, Out out, Pred pred, Num n, cudaStream_t = nullptr) {
        if (s2c_detail::sizeQuery(d_temp, bytes)) return cudaSuccess;
        cudaDeviceSynchronize();
        Num i = 0;
        for (; i < n; ++i) if (pred(in[i])) break;
        *out = i;
        return cudaSuccess;
    }
    template <class Range, class RN, class Values, class VN, class Out, class Comp>
    static cudaError_t LowerBound(void* d_temp, std::size_t& bytes, Range r, RN rn, Values v, VN vn, Out out, Comp comp, cudaStream_t = nullptr) {
        if (s2c_detail::sizeQuery(d_temp, bytes)) return cudaSuccess;
        cudaDeviceSynchronize();
        for (VN k = 0; k < vn; ++k) {
            RN lo = 0, hi = rn;
            while (lo < hi) { RN mid = lo + (hi - lo) / 2; if (comp(r[mid], v[k])) lo = mid + 1; else hi = mid; }
            out[k] = lo;
        }
        return cudaSuccess;
    }
    template <class Range, class RN, class Values, class VN, class Out, class Comp>
    static cudaError_t UpperBound(void* d_temp, std::size_t& bytes, Range r, RN rn, Values v, VN vn, Out out, Comp comp, cudaStream_t = nullptr) {
        if (s2c_detail::sizeQuery(d_temp, bytes)) return cudaSuccess;
        cudaDeviceSynchronize();
        for (VN k = 0; k < vn; ++k) {
            RN lo = 0, hi = rn;
            while (lo < hi) { RN mid = lo + (hi - lo) / 2; if (!comp(v[k], r[mid])) lo = mid + 1; else hi = mid; }
            out[k] = lo;
        }
        return cudaSuccess;
    }
};

struct DeviceSegmentedScan {
    template <class In, class Out, class Begin, class End, class Num, class Op>
    static cudaError_t InclusiveSegmentedScan(void* d_temp, std::size_t& bytes, In in, Out out, Begin b, End e, Num segs, Op op, cudaStream_t = nullptr) {
        if (s2c_detail::sizeQuery(d_temp, bytes)) return cudaSuccess;
        cudaDeviceSynchronize();
        for (Num s = 0; s < segs; ++s) {
            const std::ptrdiff_t from = (std::ptrdiff_t)b[s], to = (std::ptrdiff_t)e[s];
            if (from >= to) continue;
            auto acc = in[from];
            out[from] = acc;
            for (std::ptrdiff_t i = from + 1; i < to; ++i) { acc = op(acc, in[i]); out[i] = acc; }
        }
        return cudaSuccess;
    }
    template <class In, class Out, class Begin, class End, class Num, class Op, class T>
    static cudaError_t ExclusiveSegmentedScan(void* d_temp, std::size_t& bytes, In in, Out out, Begin b, End e, Num segs, Op op, T init, cudaStream_t = nullptr) {
        if (s2c_detail::sizeQuery(d_temp, bytes)) return cudaSuccess;
        cudaDeviceSynchronize();
        for (Num s = 0; s < segs; ++s) {
            const std::ptrdiff_t from = (std::ptrdiff_t)b[s], to = (std::ptrdiff_t)e[s];
            T acc = init;
            for (std::ptrdiff_t i = from; i < to; ++i) { T v = in[i]; out[i] = acc; acc = op(acc, v); }
        }
        return cudaSuccess;
    }
    template <class In, class Out, class Begin, class End, class Num>
    static cudaError_t InclusiveSegmentedSum(void* d_temp, std::size_t& bytes, In in, Out out, Begin b, End e, Num segs, cudaStream_t s = nullptr) {
        return InclusiveSegmentedScan(d_temp, bytes, in, out, b, e, segs, std::plus<>(), s);
    }
    template <class In, class Out, class Begin, class End, class Num>
    static cudaError_t ExclusiveSegmentedSum(void* d_temp, std::size_t& bytes, In in, Out out, Begin b, End e, Num segs, cudaStream_t s = nullptr) {
        typedef typename std::decay<decltype(in[0])>::type T;
        return ExclusiveSegmentedScan(d_temp, bytes, in, out, b, e, segs, std::plus<>(), T(0), s);
    }
};
}  // namespace cub
