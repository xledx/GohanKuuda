// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: a small part of NVIDIA CUB, for CPU mode only (SSD2CUDA_DEVICE=cpu or s2cc -cpu-only).
// GPU (Metal) mode stops with an error when device code uses cub::.
//
// Provided: cub::BlockReduce (Reduce, Sum) and the operators cub::Sum, cub::Max, cub::Min.
// Differences from CUB:
//   - The block's values are combined in thread order (0, 1, 2, ...) by thread 0, not in a tree, so a
//     float or double sum can differ from CUB's in the last bits. The result is valid in thread 0, as in CUB.
//   - Every call waits for the whole block twice (before and after combining), so TempStorage can be
//     reused right away. CUB requires a __syncthreads() before reuse; calling it anyway does no harm.
//   - The algorithm parameter and the PTX architecture are accepted and ignored.
#pragma once

#include "s2c_cpu.h"

namespace cub {

enum BlockReduceAlgorithm {
    BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY,
    BLOCK_REDUCE_RAKING,
    BLOCK_REDUCE_WARP_REDUCTIONS,
};

struct Sum {
    template <class T> T operator()(const T& a, const T& b) const { return a + b; }
};
struct Max {
    template <class T> T operator()(const T& a, const T& b) const { return a < b ? b : a; }
};
struct Min {
    template <class T> T operator()(const T& a, const T& b) const { return b < a ? b : a; }
};

template <class T, int BLOCK_DIM_X, BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockReduce {
    static constexpr int kThreads = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;

public:
    struct TempStorage {
        T slot[kThreads];
    };

    /// Uses storage of its own, shared by the block (CUB's PrivateStorage()).
    BlockReduce() : temp(privateStorage()) {}
    explicit BlockReduce(TempStorage& storage) : temp(storage) {}

    template <class Op> T Reduce(T input, Op op) { return combine(input, op, kThreads); }
    template <class Op> T Reduce(T input, Op op, int num_valid) { return combine(input, op, num_valid); }
    template <int ITEMS, class Op> T Reduce(T (&input)[ITEMS], Op op) { return combine(local(input, op), op, kThreads); }

    T Sum(T input) { return Reduce(input, cub::Sum()); }
    T Sum(T input, int num_valid) { return Reduce(input, cub::Sum(), num_valid); }
    template <int ITEMS> T Sum(T (&input)[ITEMS]) { return Reduce(input, cub::Sum()); }

private:
    TempStorage& temp;

    static TempStorage& privateStorage() {
        // One per worker thread; a worker runs one block at a time (like __shared__ in CPU mode).
        static thread_local TempStorage storage;
        return storage;
    }

    static int rank() {
        const s2c::cpu::Thread* th = s2c::cpu::t;
        return (int)(th->threadIdx.x + th->threadIdx.y * BLOCK_DIM_X + th->threadIdx.z * BLOCK_DIM_X * BLOCK_DIM_Y);
    }

    template <int ITEMS, class Op> static T local(T (&input)[ITEMS], Op op) {
        T r = input[0];
        for (int i = 1; i < ITEMS; ++i) r = op(r, input[i]);
        return r;
    }

    template <class Op> T combine(T input, Op op, int valid) {
        int me = rank();
        if (me < kThreads) temp.slot[me] = input;
        __syncthreads();
        T r = input;
        if (me == 0) {
            int n = valid < kThreads ? valid : kThreads;
            r = temp.slot[0];
            for (int i = 1; i < n; ++i) r = op(r, temp.slot[i]);
        }
        __syncthreads();
        return r;
    }
};

}  // namespace cub
