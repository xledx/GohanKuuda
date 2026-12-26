// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
#pragma once
#include <cstdlib>
namespace s2c_cc {
inline void claim(int major) {
    static const bool gpu = !std::getenv("SSD2CUDA_GPU_CC");
    static const bool cpu = !std::getenv("SSD2CUDA_CPU_CC");
    static int highest = 0;
    if (major <= highest) return;
    highest = major;
    const char* value = major==8 ? "8.0" : "7.0";
    if (gpu) setenv("SSD2CUDA_GPU_CC",value,1);
    if (cpu) setenv("SSD2CUDA_CPU_CC",value,1);
}
}
