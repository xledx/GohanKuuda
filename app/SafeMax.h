// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// How much memory may be kept on disk on this Mac without harm, worked out backwards from the Mac itself.
// The service and the menu both use this one rule, so the slider can never offer more than the service gives.
//   kept free on the disk:  a tenth of it, at least 10 GiB and at most 20 GiB
//   on the disk macOS swaps to:  as much again as the main memory, so the system can still swap while a job runs
//   never more than 4 times the main memory: beyond that nearly all of it waits on the disk
// The answer is a round number: whole GiB, or 256 MiB steps under 1 GiB.
#pragma once
#include <algorithm>
#include <cstdint>
#include <sys/param.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
namespace safemax {
static const uint64_t kGiB = 1ull << 30, kStep = 256ull << 20;
inline uint64_t keepFree(uint64_t size) { return std::min(std::max(10 * kGiB, size / 10), 20 * kGiB); }
inline uint64_t limit(uint64_t freeB, uint64_t size, uint64_t ram, bool swapDisk) {
    uint64_t keep = keepFree(size) + (swapDisk ? ram : 0); if (freeB <= keep) return 0;
    uint64_t v = std::min(freeB - keep, 4 * ram); return v >= kGiB ? v / kGiB * kGiB : v / kStep * kStep;
}
// A comfortable amount: half of the limit, and not more than the main memory.
inline uint64_t suggest(uint64_t max, uint64_t ram) { uint64_t v = std::min(max / 2, ram); return v >= kGiB ? v / kGiB * kGiB : v / kStep * kStep; }
inline uint64_t ram() { uint64_t v = 0; size_t n = sizeof v; return sysctlbyname("hw.memsize", &v, &n, nullptr, 0) == 0 ? v : 0; }
// Volumes of one APFS container share their free space, so the disk is the swap disk when size and free space agree.
inline bool isSwapDisk(uint64_t freeB, uint64_t size) {
    struct statfs s; if (statfs("/System/Volumes/VM", &s) != 0 && statfs("/", &s) != 0) return true;   // cannot tell: the careful answer
    uint64_t f = uint64_t(s.f_bavail) * s.f_bsize, z = uint64_t(s.f_blocks) * s.f_bsize; return z == size && (f > freeB ? f - freeB : freeB - f) < kGiB;
}
inline uint64_t limitNow(uint64_t freeB, uint64_t size) { uint64_t r = ram(); return r ? limit(freeB, size, r, isSwapDisk(freeB, size)) : 0; }
} // namespace safemax
