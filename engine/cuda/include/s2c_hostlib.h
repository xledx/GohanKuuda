// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim (w16): how the host-side library stand-ins (cuBLAS, cuSPARSE, cuFFT) run their work.
// Memory is shared between the CPU and the GPU here, so a library call can read and write the cudaMalloc'ed
// buffers from the host. Outside stream capture a call first waits for all earlier GPU work, then does its
// work at once (stronger ordering than CUDA's, never weaker). While its stream is being captured, the work is
// recorded as a host node (cudaLaunchHostFunc) instead, so it runs each time the graph runs, in graph order.
#pragma once
#include "cuda_runtime.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>

namespace s2c_hostlib {
struct Job {
    std::function<void()> f;
    bool once;
};
inline void trampoline(void* p) {
    Job* j = static_cast<Job*>(p);
    j->f();
    if (j->once) delete j;
}
inline bool capturing(cudaStream_t s) {
    if (!s) return false;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) != cudaSuccess) return false;
    return cs == cudaStreamCaptureStatusActive;
}
// `f` runs now (after the GPU is idle) or, while `s` is captured, as a host node of the graph. A graph may run
// many times, so a recorded job is kept for the life of the program.
inline void run(cudaStream_t s, std::function<void()> f) {
    if (capturing(s)) {
        cudaLaunchHostFunc(s, trampoline, new Job{std::move(f), false});
        return;
    }
    cudaDeviceSynchronize();
    f();
}

// ---- w16c: launching a library's own Metal kernels ----
// A library header registers its Metal source as one more unit (an inline s2c::Program, during static initialization:
// the runtime compiles every unit when it first sets up Metal) and launches its kernels with s2c::Launch on the call's
// stream, so they queue in stream order and are recorded while the stream is captured.
inline uint32_t word(float f) { uint32_t w; std::memcpy(&w, &f, sizeof w); return w; }
inline uint32_t word(int i) { return uint32_t(i); }
inline uint32_t word(unsigned u) { return u; }
// The GPU versions are used in GPU mode unless the environment variable `env` is "host".
inline bool gpuOn(const char* env) {
    const char* e = std::getenv(env);
    if (e && std::string(e) == "host") return false;
    return !s2c::cpu::active();
}
// One launch over `threads` threads in groups of `block`: the pointers first, then the 32-bit values (word()), in the
// kernel's buffer order. False if nothing ran: this GPU could not build the kernel or the launch failed (the caller then
// does the work on the host; a failed launch's error is cleared, as the work still gets done).
inline bool launch(const char* name, const char* sig, cudaStream_t st, unsigned threads, std::initializer_list<const void*> ptrs,
                   std::initializer_list<uint32_t> vals, unsigned block = 256) {
    if (threads == 0) return true;
    s2c::config(dim3((threads + block - 1) / block), dim3(block), 0, st);
    s2c::Launch l(name, sig, nullptr, nullptr);
    for (const void* q : ptrs) l.ptr(q);
    for (const uint32_t& v : vals) l.val(&v, sizeof v);
    const bool clean = cudaPeekAtLastError() == cudaSuccess;
    l.cpuFallback();
    l.run();
    if (l.fallBackToCpu()) return false;
    if (clean && cudaPeekAtLastError() != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}
// Runs `f` on the host after the work queued on `s` so far: now (after waiting for the stream), or as a host node
// while `s` is captured.
inline void after(cudaStream_t s, std::function<void()> f) {
    if (capturing(s)) {
        cudaLaunchHostFunc(s, trampoline, new Job{std::move(f), false});
        return;
    }
    cudaStreamSynchronize(s);
    f();
}
}  // namespace s2c_hostlib
