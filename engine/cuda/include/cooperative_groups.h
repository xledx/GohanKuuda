// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: cooperative groups. On the GPU, s2cc's Metal prelude implements them. This header is
// the CPU-mode version (kernels compiled as C++, see s2c_cpu.h): block syncs are the block's barrier,
// and warp-level groups (tiles, coalesced groups) meet through s2c::cpu::warpExchange.
#pragma once
#include "s2c_cpu.h"

namespace cooperative_groups {

namespace detail {
inline unsigned rank3(uint3 i, dim3 d) { return (i.z * d.y + i.y) * d.x + i.x; }
inline unsigned popc(unsigned x) { return unsigned(__builtin_popcount(x)); }
inline unsigned nthLane(unsigned mask, unsigned n) {   // the lane of the n-th set bit
    for (unsigned l = 0; l < 32; ++l)
        if (((mask >> l) & 1u) && n-- == 0) return l;
    return 0;
}
/// Lane values of the lanes that met, for groups that do their own arithmetic.
template <class T> unsigned exchange(T v, T* out, unsigned members) {
    static_assert(sizeof(T) <= 64, "SSD2CUDA CPU mode: group values carry at most 64 bytes");
    const void* values[32];
    unsigned mask = s2c::cpu::maskedWarpExchange(members, &v, sizeof v, values);
    for (int l = 0; l < 32; ++l)
        if ((mask >> l) & 1u) std::memcpy(&out[l], values[l], sizeof(T));
    return mask;
}
}  // namespace detail

struct thread_block {
    void sync() const { __syncthreads(); }
    unsigned thread_rank() const { return detail::rank3(s2c::cpu::t->threadIdx, s2c::cpu::t->blockDim); }
    unsigned size() const { const dim3& d = s2c::cpu::t->blockDim; return d.x * d.y * d.z; }
    unsigned num_threads() const { return size(); }
    dim3 group_index() const { return dim3(s2c::cpu::t->blockIdx); }
    dim3 thread_index() const { return dim3(s2c::cpu::t->threadIdx); }
    dim3 group_dim() const { return s2c::cpu::t->blockDim; }
    dim3 dim_threads() const { return s2c::cpu::t->blockDim; }
    bool is_valid() const { return true; }
};
inline thread_block this_thread_block() { return {}; }
template <class G> inline void sync(const G& g) { g.sync(); }

/// Grid-wide numbering and grid.sync() (CPU mode: needs the whole grid running at once, see s2c::cpu::gridSync).
struct grid_group {
    unsigned long long size() const {
        const s2c::cpu::Thread& t = *s2c::cpu::t;
        return (unsigned long long)(t.blockDim.x * t.blockDim.y * t.blockDim.z) * (t.gridDim.x * t.gridDim.y * t.gridDim.z);
    }
    unsigned long long num_threads() const { return size(); }
    unsigned block_rank() const { return detail::rank3(s2c::cpu::t->blockIdx, s2c::cpu::t->gridDim); }
    unsigned num_blocks() const { const dim3& g = s2c::cpu::t->gridDim; return g.x * g.y * g.z; }
    unsigned long long thread_rank() const {
        const s2c::cpu::Thread& t = *s2c::cpu::t;
        return (unsigned long long)block_rank() * (t.blockDim.x * t.blockDim.y * t.blockDim.z) + detail::rank3(t.threadIdx, t.blockDim);
    }
    bool is_valid() const { return true; }
    void sync() const { s2c::cpu::gridSync(); }
};
inline grid_group this_grid() { return {}; }

/// A group of up to 32 consecutive threads of one warp (rank r = linear thread index % n).
struct thread_group {
    unsigned n;
    unsigned parent = 0;   // the size of the tile it was cut from (0: the block), for meta_group_rank/size as in CUDA
    thread_group(unsigned size, unsigned from = 0) : n(size), parent(from) {}
    thread_group(const thread_block& b) : n(b.size()) {}   // the whole block
    unsigned thread_rank() const { return thread_block().thread_rank() % n; }
    unsigned size() const { return n; }
    unsigned num_threads() const { return n; }
    // MacBook 2026-12-09 (warpemu/deep, emu_features item 25): a tile cut from a tile counts within that tile, as the
    // GPU versions do (tiled_partition<4>(tile16): 4 tiles, numbered 0..3 in each tile of 16).
    unsigned meta_group_rank() const { return parent ? (thread_block().thread_rank() % parent) / n : thread_block().thread_rank() / n; }
    unsigned meta_group_size() const { return parent ? parent / n : (thread_block().size() + n - 1) / n; }
    void sync() const {
        if (n > 32) __syncthreads();
        else __syncwarp(mask());
    }
    unsigned mask() const {   // this tile's lanes within the warp
        unsigned lane = s2c::cpu::laneId();
        return (n >= 32 ? 0xffffffffu : ((1u << n) - 1u)) << (lane & ~(n - 1u));
    }
    template <class T> T shfl(T v, int src) const { return __shfl_sync(mask(), v, src, int(n)); }
    template <class T> T shfl_up(T v, unsigned d) const { return __shfl_up_sync(mask(), v, d, int(n)); }
    template <class T> T shfl_down(T v, unsigned d) const { return __shfl_down_sync(mask(), v, d, int(n)); }
    template <class T> T shfl_xor(T v, int m) const { return __shfl_xor_sync(mask(), v, m, int(n)); }
    bool any(int p) const { return (__ballot_sync(mask(), p) & mask()) != 0; }
    bool all(int p) const {
        unsigned active;
        const unsigned yes = s2c::cpu::ballot(p != 0, &active, mask(), true);
        return (yes & mask() & active) == (mask() & active);
    }
    unsigned ballot(int p) const { return (__ballot_sync(mask(), p) & mask()) >> (s2c::cpu::laneId() & ~(n - 1u)); }
};
template <unsigned N> struct thread_block_tile : thread_group {
    static_assert(N <= 32 && (N & (N - 1)) == 0, "SSD2CUDA: tiles larger than a 32-thread warp are not supported");
    thread_block_tile() : thread_group(N) {}
    explicit thread_block_tile(unsigned from) : thread_group(N, from) {}
};
template <unsigned N> inline thread_block_tile<N> tiled_partition(const thread_block&) { return {}; }
template <unsigned N, unsigned M> inline thread_block_tile<N> tiled_partition(const thread_block_tile<M>&) { return thread_block_tile<N>(M); }
inline thread_group tiled_partition(const thread_block&, unsigned n) { return thread_group(n); }
inline thread_group tiled_partition(const thread_group&, unsigned n) { return thread_group(n); }

/// Lanes of a warp that are active together (coalesced_threads(), binary/labeled_partition).
struct coalesced_group {
    unsigned lanes;   // mask of the member lanes
    unsigned thread_rank() const { return detail::popc(lanes & ((1u << s2c::cpu::laneId()) - 1u)); }
    unsigned size() const { return detail::popc(lanes); }
    unsigned num_threads() const { return size(); }
    unsigned meta_group_rank() const { return 0; }
    unsigned meta_group_size() const { return 1; }
    void sync() const { __syncwarp(lanes); }
    template <class T> T shfl(T v, unsigned rank) const { return __shfl_sync(lanes, v, int(detail::nthLane(lanes, rank))); }
    bool any(int p) const { return (__ballot_sync(lanes, p) & lanes) != 0; }
    bool all(int p) const { return (__ballot_sync(lanes, p) & lanes) == lanes; }
    unsigned ballot(int p) const {   // bits in rank order
        unsigned b = __ballot_sync(lanes, p), r = 0, k = 0;
        for (unsigned l = 0; l < 32; ++l)
            if ((lanes >> l) & 1u) r |= ((b >> l) & 1u) << k++;
        return r;
    }
};
inline coalesced_group coalesced_threads() { return {__activemask()}; }
template <class G> inline coalesced_group binary_partition(const G& g, bool pred) {
    unsigned members = g.mask(), b = __ballot_sync(members, pred) & members;
    return {pred ? b : (members & ~b)};
}
inline coalesced_group binary_partition(const coalesced_group& g, bool pred) {
    unsigned b = __ballot_sync(g.lanes, pred) & g.lanes;
    return {pred ? b : (g.lanes & ~b)};
}
template <class G, class L> inline coalesced_group labeled_partition(const G& g, L label) {
    L labels[32];
    unsigned members = g.mask() & detail::exchange(label, labels, g.mask()), m = 0;
    for (unsigned l = 0; l < 32; ++l)
        if (((members >> l) & 1u) && labels[l] == label) m |= 1u << l;
    return {m};
}
template <class L> inline coalesced_group labeled_partition(const coalesced_group& g, L label) {
    L labels[32];
    unsigned members = g.lanes & detail::exchange(label, labels, g.lanes), m = 0;
    for (unsigned l = 0; l < 32; ++l)
        if (((members >> l) & 1u) && labels[l] == label) m |= 1u << l;
    return {m};
}
inline unsigned groupLanes(const coalesced_group& g) { return g.lanes; }
inline unsigned groupLanes(const thread_group& g) { return g.mask(); }

template <class T> struct plus { T operator()(T a, T b) const { return a + b; } };
template <class T> struct less { T operator()(T a, T b) const { return a < b ? a : b; } };
template <class T> struct greater { T operator()(T a, T b) const { return a > b ? a : b; } };
template <class T> struct bit_and { T operator()(T a, T b) const { return a & b; } };
template <class T> struct bit_or { T operator()(T a, T b) const { return a | b; } };
template <class T> struct bit_xor { T operator()(T a, T b) const { return a ^ b; } };

/// cg::reduce: every member gets op over all members' values, in rank order.
template <class G, class T, class Op> inline T reduce(const G& g, T v, Op op) {
    T values[32];
    unsigned members = groupLanes(g) & detail::exchange(v, values, groupLanes(g));
    bool first = true;
    T r = v;
    for (unsigned l = 0; l < 32; ++l) {
        if (!((members >> l) & 1u)) continue;
        r = first ? values[l] : op(r, values[l]);
        first = false;
    }
    return r;
}

}  // namespace cooperative_groups
