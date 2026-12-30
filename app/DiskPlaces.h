// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// The places disk-backed storage can live on, and choosing one.
// Listing reads only mount facts and Disk Arbitration: no volume is opened, so listing never asks for access to a disk.
// Choosing saves the runtime's own selection record through the runtime's own code (s2c_disk.h), so both agree on it.
#pragma once
#import <Foundation/Foundation.h>
#include "s2c_disk.h"
#include "SafeMax.h"
#include <ctime>
#include <sys/param.h>
#include <sys/ucred.h>
#include <sys/mount.h>
#include <sys/stat.h>
namespace places {
static const char* const kData = "/System/Volumes/Data";
struct Place { std::string name, mount, dir, kind, protocol; uint64_t free = 0, size = 0, room = 0; bool current = false, present = true; };
static std::string support() { return std::string(NSHomeDirectory().fileSystemRepresentation) + "/Library/Application Support/GohanKuuda"; }
// The system disk's own top folder belongs to the system, so its scratch folder is in the user's Application Support.
static std::string folder(const std::string& mount) { return mount == kData ? mount + support() + "/gohankuuda_scratch" : mount + "/gohankuuda_smoke_1107"; }
static std::string saved(const char* key, const std::string& root) {
    std::ifstream f(root + "/disk_selection"); std::string line, k = std::string(key) + "=";
    while (std::getline(f, line)) if (!line.compare(0, k.size(), k)) return line.substr(k.size());
    return {};
}
static std::vector<Place> list(const std::string& root = support()) {
    std::vector<Place> out; std::string now = saved("mount", root); struct statfs* m = nullptr; int n = getmntinfo_r_np(&m, MNT_NOWAIT);
    DASessionRef session = DASessionCreate(kCFAllocatorDefault);
    for (int i = 0; i < n; ++i) {
        std::string mount = m[i].f_mntonname, type = m[i].f_fstypename; bool data = mount == kData;
        if (!data && (mount.compare(0, 9, "/Volumes/") || (m[i].f_flags & MNT_DONTBROWSE))) continue;
        if (!(m[i].f_flags & MNT_LOCAL) || (m[i].f_flags & MNT_RDONLY) || (type != "apfs" && type != "hfs")) continue;
        Place p; p.mount = mount; p.dir = folder(mount); p.name = mount.substr(mount.rfind('/') + 1); p.current = mount == now;
        p.free = uint64_t(m[i].f_bavail) * m[i].f_bsize; p.size = uint64_t(m[i].f_blocks) * m[i].f_bsize; p.room = safemax::limitNow(p.free, p.size);
        DADiskRef disk = session ? DADiskCreateFromBSDName(kCFAllocatorDefault, session, m[i].f_mntfromname) : nullptr;
        if (CFDictionaryRef d = disk ? DADiskCopyDescription(disk) : nullptr) {
            p.protocol = s2c::disk::cfText(CFDictionaryGetValue(d, kDADiskDescriptionDeviceProtocolKey));
            CFTypeRef in = CFDictionaryGetValue(d, kDADiskDescriptionDeviceInternalKey);
            if (in && CFGetTypeID(in) == CFBooleanGetTypeID()) p.kind = CFBooleanGetValue((CFBooleanRef)in) ? "internal" : "external";
            CFRelease(d);
        }
        if (disk) CFRelease(disk);
        if (p.protocol == "Disk Image" || p.protocol == "Virtual Interface" || p.kind.empty()) continue;   // an opened .dmg is not a disk to keep memory on
        out.push_back(p);
    }
    if (session) CFRelease(session);
    free(m);
    if (!now.empty() && std::none_of(out.begin(), out.end(), [](const Place& p) { return p.current; })) {
        Place p; p.mount = now; p.name = saved("name", root); p.kind = saved("kind", root); p.current = true; p.present = false; out.push_back(p);
    }
    return out;
}
// Returns an empty string, or why it could not be chosen; then the earlier choice is still in place.
static std::string choose(const Place& p, const std::string& root = support()) {
    if (!p.present) return "missing";
    if (p.room < (256ull << 20)) return "room";
    if (mkdir(p.dir.c_str(), 0700) != 0 && errno != EEXIST) return "folder: " + std::string(strerror(errno));
    s2c::disk::MacBackend os(root); s2c::disk::Volume v; int fd = os.directory(p.dir);
    if (fd < 0) return "open: " + std::string(strerror(errno));
    bool ok = os.facts(fd, v) && v.mount == p.mount && !v.uuid.empty() && !v.cloud && !v.readOnly && access(p.dir.c_str(), W_OK) == 0; close(fd);
    if (!ok) return "volume";
    std::string rec = root + "/disk_selection", old = root + "/disk_selection.before", why;
    bool had = access(rec.c_str(), F_OK) == 0;
    if (had && rename(rec.c_str(), old.c_str()) != 0) return "record: " + std::string(strerror(errno));
    if (os.selection(v, why)) return {};
    if (had) rename(old.c_str(), rec.c_str());
    return "record: " + why;
}
// v6.22: the folder of the chosen disk is made again when somebody has removed it. Without it the service runs jobs with no pseudo VRAM while the menu
// bar goes on showing "0 / 4 G". Only the folder that choose() makes, and only on the disk that is on record; mkdir does not make a missing disk's place.
static void again(const std::string& dir, const std::string& root = support()) { const std::string m = saved("mount", root); if (!m.empty() && dir == folder(m)) mkdir(dir.c_str(), 0700); }
// Write speed of a folder's disk in bytes per second (0 = not known): up to 128 MiB past the file cache, at most about 2 s.
static double writeSpeed(const std::string& dir) {
    std::string t = dir + "/.speed-" + std::to_string(getpid()); int fd = open(t.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600); if (fd < 0) return 0;
    unlink(t.c_str()); fcntl(fd, F_NOCACHE, 1); std::vector<char> b(8 << 20); arc4random_buf(b.data(), b.size());
    auto now = [] { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }; double t0 = now(), total = 0; bool ok = true;
    for (int i = 0; i < 16 && ok && now() - t0 < 2; ++i) { ok = ::write(fd, b.data(), b.size()) == ssize_t(b.size()); total += b.size(); }
    ok = ok && fcntl(fd, F_FULLFSYNC) == 0; double s = now() - t0; close(fd); return ok && s > 0 ? total / s : 0;
}
} // namespace places
