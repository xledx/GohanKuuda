// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// GohanKuuda memory probe: prints the GPU's own memory limits as key=value lines, for the resident service.
// These are fixed for a device, so the service reads them once at start. No buffer is made, nothing is run on the GPU.
//   gpu_name, gpu_working_set (recommendedMaxWorkingSetSize: what Metal suggests one process keeps on the GPU),
//   gpu_max_buffer (maxBufferLength: the largest single buffer), gpu_unified (1 when the GPU shares the main memory),
//   gpu_low_power, gpu_removable, gpu_allocated (currentAllocatedSize of this probe, normally 0).
#import <Metal/Metal.h>
#include <cstdio>
int main() {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) d = [MTLCopyAllDevices() firstObject];   // v6.23: as the programs do (s2c_gpu_select.h). There may be no default one, without a screen for example
        if (!d) { std::puts("gpu_name=none"); return 0; }   // v6.23: the service reads this too
        std::printf("gpu_name=%s\n", d.name.UTF8String);
        std::printf("gpu_working_set=%llu\n", (unsigned long long)d.recommendedMaxWorkingSetSize);
        NSUInteger most = NSUInteger(1) << 30; if (@available(macOS 10.14, *)) most = d.maxBufferLength;   // v6.23: macOS 10.13 does not say; 1 GiB is its limit
        std::printf("gpu_max_buffer=%llu\n", (unsigned long long)most);
        BOOL unified = NO;
        if (@available(macOS 10.15, *)) unified = d.hasUnifiedMemory;
        std::printf("gpu_unified=%d\ngpu_low_power=%d\ngpu_removable=%d\n", int(unified), int(d.isLowPower), int(d.isRemovable));
        std::printf("gpu_allocated=%llu\n", (unsigned long long)d.currentAllocatedSize);
    }
    return 0;
}
