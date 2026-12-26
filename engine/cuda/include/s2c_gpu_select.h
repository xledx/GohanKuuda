// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Chooses the Metal GPU. Default: the system's default GPU. Macs with more than one GPU can pick another:
//   SSD2CUDA_GPU=list        print the available GPUs (to stderr) and use the default
//   SSD2CUDA_GPU=1           the GPU at index 1 of that list
//   SSD2CUDA_GPU=Radeon      the first GPU whose name contains "Radeon" (case-insensitive)
// Include after <Metal/Metal.hpp>.

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace s2c {

inline std::string lowerCase(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

/// Returns a retained device, or nullptr when no Metal GPU exists.
inline MTL::Device* chooseGPU() {
    MTL::Device* fallback = MTL::CreateSystemDefaultDevice();
    NS::Array* all = MTL::CopyAllDevices();
    const char* want = std::getenv("SSD2CUDA_GPU");
    bool any = all && all->count() > 0;
    if (!any || !want || !*want) {
        if (fallback) return fallback;
        return any ? all->object<MTL::Device>(0)->retain() : nullptr;
    }
    std::string w = want;
    if (w == "list") {
        for (NS::UInteger i = 0; i < all->count(); ++i) {
            MTL::Device* d = all->object<MTL::Device>(i);
            std::fprintf(stderr, "[ssd2cuda] GPU %lu: %s%s%s\n", (unsigned long)i, d->name()->utf8String(),
                         d->lowPower() ? " (integrated)" : "", d->removable() ? " (external)" : "");
        }
        return fallback ? fallback : all->object<MTL::Device>(0)->retain();
    }
    MTL::Device* pick = nullptr;
    if (std::all_of(w.begin(), w.end(), [](unsigned char c) { return std::isdigit(c); })) {
        unsigned long i = std::strtoul(w.c_str(), nullptr, 10);
        if (i < all->count()) pick = all->object<MTL::Device>(i);
    } else {
        for (NS::UInteger i = 0; i < all->count() && !pick; ++i) {
            MTL::Device* d = all->object<MTL::Device>(i);
            if (lowerCase(d->name()->utf8String()).find(lowerCase(w)) != std::string::npos) pick = d;
        }
    }
    if (!pick) {
        std::fprintf(stderr, "[ssd2cuda] SSD2CUDA_GPU=%s matches no GPU (use SSD2CUDA_GPU=list to see them); using the default\n", want);
        return fallback ? fallback : all->object<MTL::Device>(0)->retain();
    }
    return pick->retain();
}

}  // namespace s2c
