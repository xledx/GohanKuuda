// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA shim: profiler markers do nothing.
#pragma once
#include "s2c_runtime.h"
inline cudaError_t cudaProfilerStart() { return cudaSuccess; }
inline cudaError_t cudaProfilerStop() { return cudaSuccess; }
