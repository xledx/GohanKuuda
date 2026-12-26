// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: cooperative groups device code is provided by s2cc's Metal prelude.
// w21i: cooperative_groups::memcpy_async and wait for the CPU path (host C++). The threads of the group call it
// together with the same arguments; each copies its share of the bytes at once (CUDA allows a copy to finish any time
// before the wait), and wait / wait_prior sync the group. Written for SSD2CUDA from the CUDA programming guide.
#pragma once
#include "../cooperative_groups.h"
#include <cuda/barrier>   // cuda::aligned_size_t
#include <algorithm>
#include <cstddef>
#include <cstring>

namespace cooperative_groups {
namespace detail {
template <class G> inline void copyShare(const G& g, void* dst, const void* src, ::std::size_t n) {
    const ::std::size_t k = g.size(), r = g.thread_rank(), chunk = (n + k - 1) / k, b = r * chunk;
    if (b < n) ::std::memcpy(static_cast<char*>(dst) + b, static_cast<const char*>(src) + b, ::std::min(chunk, n - b));
}
}  // namespace detail
template <class G> inline void memcpy_async(const G& g, void* dst, const void* src, ::std::size_t bytes) {
    detail::copyShare(g, dst, src, bytes);
}
template <class G, ::std::size_t A> inline void memcpy_async(const G& g, void* dst, const void* src, ::cuda::aligned_size_t<A> bytes) {
    detail::copyShare(g, dst, src, bytes.value);
}
template <class G, class T> inline void memcpy_async(const G& g, T* dst, ::std::size_t dstCount, const T* src, ::std::size_t srcCount) {
    detail::copyShare(g, dst, src, ::std::min(dstCount, srcCount) * sizeof(T));
}
template <class G> inline void wait(const G& g) { g.sync(); }
template <unsigned N, class G> inline void wait_prior(const G& g) { g.sync(); }
}  // namespace cooperative_groups
