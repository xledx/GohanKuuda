// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
#pragma once
#include <string>
#include <cstdio>
#include <unistd.h>
#include <fcntl.h>
#include <cstdlib>
#include <ctime>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif
namespace s2c::resources {
inline std::string memory() {
    std::string s;
#if defined(__APPLE__)
    uint64_t total = 0; size_t length = sizeof total;
    bool totalOK = sysctlbyname("hw.memsize", &total, &length, nullptr, 0) == 0;
    vm_statistics64_data_t vm{}; mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    bool ok = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    uint64_t page = uint64_t(getpagesize());
    s = "mem_total=" + (totalOK ? std::to_string(total) : "unknown") + "\n";
    auto add = [&](const char* key, uint64_t pages) { s += std::string(key) + "=" + (ok ? std::to_string(pages * page) : "unknown") + "\n"; };
    add("mem_free", vm.free_count); add("mem_active", vm.active_count); add("mem_inactive", vm.inactive_count);
    add("mem_wired", vm.wire_count); add("mem_compressed", vm.compressor_page_count);
    // Counts since boot. A rising count while a disk-backed program runs means pages are being
    // written out and read back: the program slows down, but this is not an error.
    s += "mem_pageouts=" + (ok ? std::to_string(vm.pageouts) : std::string("unknown")) + "\n";
    s += "mem_swapouts=" + (ok ? std::to_string(vm.swapouts) : std::string("unknown")) + "\n";
    // The kernel's own memory pressure level: 1 normal, 2 warning, 4 critical.
    int level = 0; size_t levelLength = sizeof level;
    std::string pressure = "unknown";
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &levelLength, nullptr, 0) == 0)
        pressure = level == 1 ? "normal" : level == 2 ? "warning" : level == 4 ? "critical" : "unknown";
    s += "mem_pressure=" + pressure + "\n";
#else
    for (const char* key : {"mem_total", "mem_free", "mem_active", "mem_inactive", "mem_wired", "mem_compressed",
                            "mem_pageouts", "mem_swapouts", "mem_pressure"}) s += std::string(key) + "=unknown\n";
#endif
    return s;
}
inline bool atomicWrite(const std::string& path, const std::string& text) {
    std::string pattern = path + "." + std::to_string(getpid()) + ".XXXXXX";
    std::string name = pattern; int fd = mkstemp(name.data());
    if (fd < 0) return false;
    fcntl(fd, F_SETFD, FD_CLOEXEC);
    size_t n = 0;
    while (n < text.size()) { ssize_t k = write(fd, text.data() + n, text.size() - n); if (k <= 0) break; n += size_t(k); }
    bool ok = n == text.size();
    if (close(fd) != 0) ok = false;
    if (ok) ok = rename(name.c_str(), path.c_str()) == 0;
    if (!ok) unlink(name.c_str());
    return ok;
}
} // namespace s2c::resources
