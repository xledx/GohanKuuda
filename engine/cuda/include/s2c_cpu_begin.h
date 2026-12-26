// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Included by s2cc right before device code compiled for the CPU (CPU mode): CUDA's built-in
// variables for the CUDA thread being run (through __s2c_t, which s2cc declares at the start of each
// kernel and device function: reading the thread_local s2c::cpu::t every time would be slow), and an
// assert that reports like CUDA's. s2c_cpu_end.h takes them away again, so the program's host code
// keeps its own meaning of these names.
#define threadIdx (__s2c_t->threadIdx)
#define blockIdx (__s2c_t->blockIdx)
#define blockDim (__s2c_t->blockDim)
#define gridDim (__s2c_t->gridDim)
#define warpSize 32
#pragma push_macro("assert")
#undef assert
#define assert(e) ((e) ? (void)0 : ::s2c::cpu::assertFail(#e, __FILE__, __LINE__))
