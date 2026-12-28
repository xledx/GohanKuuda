// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Local scratch mappings. The caller must finish dependent work before release.
#pragma once
#include <cstdint>
#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <cstdlib>
#include <functional>
#include <atomic>
#include <vector>

namespace s2c::disk {
struct Config {
    std::string path;
    uint64_t minimum = 268435456, reserve = 10737418240ull;
    bool allowInternal = false, valid = true;
    // Upper limit for the page-rounded sum of this process's live mappings. The free-space reserve alone
    // lets the sum grow when another program frees space on the volume; this limit does not move.
    bool capped = false;
    uint64_t cap = 0;
};
inline bool number(const char* s, uint64_t& v, bool zero = false) {
    if (!s || !*s) return false;
    uint64_t n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9' || n > (UINT64_MAX - unsigned(*s - '0')) / 10) return false;
        n = n * 10 + unsigned(*s - '0');
    }
    if (!n && !zero) return false;
    v = n; return true;
}
inline Config environment() {
    Config c;
    if (const char* p = std::getenv("SSD2CUDA_DISK")) c.path = p;
    if (const char* p = std::getenv("SSD2CUDA_DISK_MIN")) c.valid &= number(p, c.minimum);
    if (const char* p = std::getenv("SSD2CUDA_DISK_RESERVE")) c.valid &= number(p, c.reserve, true);
    // SSD2CUDA_DISK_CAP wins; GOHANKUUDA_DISK_CAP is what the GohanKuuda resident passes to each job.
    const char* cap = std::getenv("SSD2CUDA_DISK_CAP");
    if (!cap) cap = std::getenv("GOHANKUUDA_DISK_CAP");
    if (cap) { c.capped = true; c.valid &= number(cap, c.cap, true); }
    const char* allow = std::getenv("SSD2CUDA_DISK_ALLOW_INTERNAL");
    c.allowInternal = allow && std::string(allow) == "1";
    return c;
}
inline bool rounded(uint64_t n, uint64_t page, uint64_t limit, uint64_t& out) {
    if (!n || !page || n > limit) return false;
    uint64_t remainder = n % page, padding = remainder ? page - remainder : 0;
    if (padding > limit - n) return false;
    out = n + padding; return true;
}
struct Volume {
    std::string uuid, mount, device, instance, name, kind = "unknown", type;
    bool local = false, readOnly = false, cloud = false;
    uint64_t free = 0, size = 0;
    std::string protocol, removable = "unknown";
};
struct Mapping { void* pointer = nullptr; uint64_t requested = 0, length = 0; int fd = -1; };
// Address ranges of live mappings, readable from a signal handler without locks.
// Writers hold the Store mutex. A zero start marks a free slot. If the table is full, the fault
// handler can no longer tell disk faults apart, so it reports them as possible disk faults.
namespace ranges {
constexpr int kSlots = 256;
inline std::atomic<uintptr_t>* starts() { static std::atomic<uintptr_t> v[kSlots]; return v; }
inline std::atomic<uintptr_t>* ends() { static std::atomic<uintptr_t> v[kSlots]; return v; }
inline std::atomic<bool>& overflow() { static std::atomic<bool> v{false}; return v; }
inline void add(void* p, uint64_t n) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (int i = 0; i < kSlots; ++i) {
        if (starts()[i].load() == 0) { ends()[i].store(a + uintptr_t(n)); starts()[i].store(a); return; }
    }
    overflow().store(true);
}
inline void remove(void* p) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (int i = 0; i < kSlots; ++i) if (starts()[i].load() == a) { starts()[i].store(0); ends()[i].store(0); return; }
}
/// 1 = inside a live mapping, 0 = outside all recorded mappings, -1 = cannot tell (table overflowed).
inline int contains(const void* p) {
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (int i = 0; i < kSlots; ++i) {
        uintptr_t s = starts()[i].load();
        if (s && a >= s && a < ends()[i].load()) return 1;
    }
    return overflow().load() ? -1 : 0;
}
} // namespace ranges
struct Backend {
    virtual ~Backend() = default;
    virtual uint64_t page() = 0;
    virtual int directory(const std::string&) = 0;
    virtual bool facts(int, Volume&) = 0;
    virtual bool pathMatches(const std::string&, int) = 0;
    virtual bool selection(const Volume&, std::string&) = 0;
    virtual int scratch(int) = 0; // Must return an unlinked file, created only in this directory.
    virtual std::string reserve(int, uint64_t) = 0;
    virtual bool length(int, uint64_t) = 0;
    virtual void* map(int, uint64_t) = 0;
    virtual void unmap(void*, uint64_t) = 0;
    virtual void close(int) = 0;
};
class Store {
    Backend& os;
    Config config;
    int dir = -1;
    Volume selected;
    std::map<void*, Mapping> live;
    std::recursive_mutex mutex;
    bool same(const Volume& a, const Volume& b) const {
        return a.uuid == b.uuid && a.mount == b.mount && a.instance == b.instance && a.device == b.device;
    }
    bool reject(const std::string& state, const std::string& why) {
        state_ = state; error_ = why; return false;
    }
    bool acceptable(const Volume& v) {
        if (v.readOnly) return reject("read-only", "volume is read-only");
        if (!v.local || v.cloud || v.uuid.empty() || v.mount.empty() || v.instance.empty() || v.device.empty())
            return reject("unknown", "local volume identity is unavailable or the path is cloud-backed");
        if (v.kind != "external" && !(v.kind == "internal" && config.allowInternal))
            return reject("unknown", "volume kind is unknown or internal storage is not enabled");
        return true;
    }
public:
    std::string state_ = "disabled", error_;
    Store(Backend& backend, Config c): os(backend), config(std::move(c)) {}
    ~Store() { // Process shutdown: runtime owns work synchronization and calls release first.
        for (auto& p : live) { os.unmap(p.first, p.second.length); os.close(p.second.fd); }
        if (dir >= 0) os.close(dir);
    }
    bool enabledFor(uint64_t n) const { return !config.path.empty() && (!config.valid || n >= config.minimum); }
    bool check() {
        std::lock_guard<std::recursive_mutex> guard(mutex);
        if (config.path.empty()) { state_ = "disabled"; return true; }
        if (!config.valid) return reject("unknown", "invalid disk environment value");
        if (state_ == "io-error") return false;
        if (dir < 0) {
            dir = os.directory(config.path);
            if (dir < 0) return reject("missing", "selected directory cannot be opened");
            if (!os.facts(dir, selected) || !acceptable(selected)) {
                os.close(dir); dir = -1;
                if (error_.empty()) reject("unknown", "volume facts are unavailable");
                return false;
            }
            if (!os.pathMatches(config.path, dir)) {
                os.close(dir); dir = -1; return reject("missing", "selected path changed during identification");
            }
            if (!os.selection(selected, error_)) {
                os.close(dir); dir = -1; return reject("changed", error_);
            }
        }
        Volume v;
        if (!os.pathMatches(config.path, dir)) return reject("missing", "selected path no longer names the held directory");
        if (!os.facts(dir, v)) return reject("missing", "held volume is unavailable");
        if (!same(selected, v)) return reject("changed", "volume or mount instance changed");
        if (!acceptable(v)) return false;
        selected.free = v.free; selected.size = v.size;
        state_ = "ok"; error_.clear(); return true;
    }
    bool allocate(uint64_t n, uint64_t deviceLimit, void*& p,
                  const std::function<bool(void*, uint64_t)>& wrap = {}) {
        std::lock_guard<std::recursive_mutex> guard(mutex);
        p = nullptr;
        uint64_t size;
        uint64_t limit = std::min<uint64_t>(SIZE_MAX, INT64_MAX);
        if (deviceLimit) limit = std::min(limit, deviceLimit);
        if (!rounded(n, os.page(), limit, size)) return reject("unknown", "allocation length overflows or exceeds the device limit");
        if (!check()) return false;
        // Both limits must hold: the live sum stays within the cap (counted here, under the same lock, so it does
        // not depend on what other programs do to the volume), and the free-space reserve below.
        if (config.capped) {
            uint64_t held = used();
            if (held > config.cap || size > config.cap - held)
                return reject("low-space", "allocation would cross the disk cap for this program");
        }
        // This lock spans free-space measurement and reservation. Live reservations are already
        // reflected in free space, so they are not subtracted a second time.
        if (size > selected.free || config.reserve > selected.free - size)
            return reject("low-space", "allocation would cross the free-space reserve");
        int fd = os.scratch(dir);
        if (fd < 0) return reject("io-error", "scratch creation or unlink failed");
        auto rollback = [&] { os.close(fd); };
        Volume v;
        if (!os.facts(fd, v) || !same(selected, v) || !acceptable(v)) {
            rollback(); return reject("changed", "scratch file belongs to a different or unavailable mount");
        }
        std::string failure = os.reserve(fd, size);
        if (!failure.empty()) { rollback(); return reject("io-error", failure); }
        if (!os.length(fd, size)) { rollback(); return reject("io-error", "scratch file length could not be set and verified"); }
        void* mapped = os.map(fd, size);
        if (!mapped) { rollback(); return reject("io-error", "scratch mapping failed"); }
        if (wrap && !wrap(mapped, size)) {
            os.unmap(mapped, size); rollback(); return reject("io-error", "GPU buffer could not wrap the scratch mapping");
        }
        live[mapped] = {mapped, n, size, fd}; ranges::add(mapped, size);
        p = mapped; state_ = "ok"; error_.clear(); return true;
    }
    bool owns(void* p) { std::lock_guard<std::recursive_mutex> guard(mutex); return live.count(p); }
    std::vector<void*> livePointers() {
        std::lock_guard<std::recursive_mutex> guard(mutex);
        std::vector<void*> pointers;
        for (const auto& entry : live) pointers.push_back(entry.first);
        return pointers;
    }
    bool release(void* p) {
        std::lock_guard<std::recursive_mutex> guard(mutex);
        auto it = live.find(p); if (it == live.end()) return false;
        ranges::remove(p);
        // The contents are over with: cutting the file to nothing first drops the unwritten pages. Without it the system wrote
        // them all to the disk before giving the room back (8 s against 0.2 s for 1 GiB on a USB disk, iMac 2026-12-26).
        os.length(it->second.fd, 0);
        os.unmap(p, it->second.length); os.close(it->second.fd); live.erase(it); return true;
    }
    void ioError(const std::string& message) {
        std::lock_guard<std::recursive_mutex> guard(mutex); reject("io-error", message);
    }
    uint64_t used() { std::lock_guard<std::recursive_mutex> guard(mutex); uint64_t n = 0; for (auto& p : live) n += p.second.length; return n; }
    std::string status() {
        std::lock_guard<std::recursive_mutex> guard(mutex);
        bool counters = false;
        if (dir >= 0) {
            Volume current;
            if (os.facts(dir, current) && same(selected, current)) {
                selected.free = current.free; selected.size = current.size; counters = true;
            }
        }
        auto clean = [](std::string s) { for (char& c : s) if (c == '\n' || c == '\r') c = ' '; return s; };
        return "disk_state=" + state_ + "\ndisk_path=" + clean(config.path) + "\ndisk_name=" + clean(selected.name) +
            "\ndisk_kind=" + selected.kind + "\ndisk_used_by_us=" + std::to_string(used()) +
            "\ndisk_cap=" + (config.capped ? std::to_string(config.cap) : "none") +
            "\ndisk_free=" + (counters ? std::to_string(selected.free) : "unknown") +
            "\ndisk_size=" + (counters ? std::to_string(selected.size) : "unknown") + "\ndisk_reason=" + clean(error_) + "\n";
    }
};
} // namespace s2c::disk

#if defined(__APPLE__)
#include <DiskArbitration/DiskArbitration.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <pwd.h>
#include <fstream>

namespace s2c::disk {
inline std::string cfText(CFTypeRef value) {
    if (!value || CFGetTypeID(value) != CFStringGetTypeID()) return {};
    char s[4096];
    return CFStringGetCString((CFStringRef)value, s, sizeof s, kCFStringEncodingUTF8) ? s : "";
}
class MacBackend : public Backend {
    std::string home, selectionRoot;
    static bool prefix(const std::string& p, const std::string& root) {
        return p == root || (p.size() > root.size() && p.compare(0, root.size(), root) == 0 && p[root.size()] == '/');
    }
    static bool writeAll(int fd, const std::string& s) {
        size_t n = 0;
        while (n < s.size()) { ssize_t k = ::write(fd, s.data() + n, s.size() - n); if (k <= 0) return false; n += k; }
        return true;
    }
    std::string chosenAtStart;   // "uuid mount", or empty
    static std::string line(const std::string& text, const char* key) {
        const std::string k = std::string(key) + "="; size_t a = text.rfind(k, 0) == 0 ? 0 : text.find("\n" + k);
        if (a == std::string::npos) return {};
        a += (a ? 1 : 0) + k.size(); return text.substr(a, text.find('\n', a) - a);
    }
public:
    // The disk a program keeps its memory on is the one that was chosen when it started. The user may choose another disk while
    // it runs; that choice is for the next program. (Compared with the record at the first use only, such a change made every
    // allocation of a program that had started but not yet used CUDA fail as "out of memory", 2026-12-28.)
    void startedWith(const char* chosen) { chosenAtStart = chosen ? chosen : ""; }
    /// "uuid mount" from the saved record, or empty: no record, or one that is not this user's private file.
    std::string recorded() {
        int d = directory(selectionRoot); if (d < 0) return {};
        struct stat st{}, s{}; int f = -1; std::string out; char buf[16385];
        if (!fstat(d, &st) && st.st_uid == getuid() && !(st.st_mode & 077)) f = openat(d, "disk_selection", O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (f >= 0 && !fstat(f, &s) && S_ISREG(s.st_mode) && s.st_uid == getuid() && !(s.st_mode & 077)) {
            ssize_t n = read(f, buf, sizeof buf - 1); std::string text = n > 0 && n < ssize_t(sizeof buf - 1) ? std::string(buf, size_t(n)) : "";
            std::string uuid = line(text, "uuid"), mount = line(text, "mount"); if (!uuid.empty() && !mount.empty()) out = uuid + " " + mount;
        }
        if (f >= 0) ::close(f);
        ::close(d); return out;
    }
    explicit MacBackend(std::string root = {}) {
        if (passwd* p = getpwuid(getuid())) home = p->pw_dir;
        selectionRoot = root.empty() ? home + "/Library/Application Support/GohanKuuda" : std::move(root);
    }
    uint64_t page() override { return uint64_t(getpagesize()); }
    int directory(const std::string& p) override { return ::open(p.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC); }
    bool pathMatches(const std::string& path, int fd) override {
        struct stat a{}, b{};
        int other = directory(path);
        bool ok = other >= 0 && fstat(fd, &a) == 0 && fstat(other, &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
        if (other >= 0) ::close(other);
        return ok;
    }
    bool facts(int fd, Volume& v) override {
        v = Volume{};
        struct statfs fs{};
        if (fstatfs(fd, &fs) != 0) return false;
        v.mount = fs.f_mntonname; v.device = fs.f_mntfromname; v.type = fs.f_fstypename;
        v.instance = std::to_string(fs.f_fsid.val[0]) + ":" + std::to_string(fs.f_fsid.val[1]);
        v.local = fs.f_flags & MNT_LOCAL; v.readOnly = fs.f_flags & MNT_RDONLY;
        if (fs.f_bsize <= 0 || uint64_t(fs.f_bavail) > UINT64_MAX / uint64_t(fs.f_bsize) || uint64_t(fs.f_blocks) > UINT64_MAX / uint64_t(fs.f_bsize)) return false;
        v.free = uint64_t(fs.f_bavail) * uint64_t(fs.f_bsize); v.size = uint64_t(fs.f_blocks) * uint64_t(fs.f_bsize);
        char path[PATH_MAX]{};
        if (fcntl(fd, F_GETPATH, path) != 0) return false;
        std::string p = path;
        v.cloud = prefix(p, home + "/Library/CloudStorage") || prefix(p, home + "/Library/Mobile Documents") || prefix(p, home + "/Dropbox");
        DASessionRef session = DASessionCreate(kCFAllocatorDefault);
        if (!session) return false;
        DADiskRef disk = DADiskCreateFromBSDName(kCFAllocatorDefault, session, fs.f_mntfromname);
        CFDictionaryRef desc = disk ? DADiskCopyDescription(disk) : nullptr;
        if (desc) {
            CFTypeRef uuid = CFDictionaryGetValue(desc, kDADiskDescriptionVolumeUUIDKey);
            if (uuid && CFGetTypeID(uuid) == CFUUIDGetTypeID()) {
                CFStringRef text = CFUUIDCreateString(kCFAllocatorDefault, (CFUUIDRef)uuid); v.uuid = cfText(text); if (text) CFRelease(text);
            }
            v.name = cfText(CFDictionaryGetValue(desc, kDADiskDescriptionVolumeNameKey));
            v.protocol = cfText(CFDictionaryGetValue(desc, kDADiskDescriptionDeviceProtocolKey));
            CFTypeRef removable = CFDictionaryGetValue(desc, kDADiskDescriptionMediaRemovableKey);
            if (removable && CFGetTypeID(removable) == CFBooleanGetTypeID()) v.removable = CFBooleanGetValue((CFBooleanRef)removable) ? "yes" : "no";
            CFTypeRef internal = CFDictionaryGetValue(desc, kDADiskDescriptionDeviceInternalKey);
            if (internal && CFGetTypeID(internal) == CFBooleanGetTypeID()) v.kind = CFBooleanGetValue((CFBooleanRef)internal) ? "internal" : "external";
            CFRelease(desc);
        }
        if (disk) CFRelease(disk);
        CFRelease(session); return desc != nullptr;
    }
    bool selection(const Volume& v, std::string& error) override {
        for (const auto& field : {v.uuid, v.mount, v.name, v.kind, v.type, v.protocol, v.removable})
            if (field.find_first_of("\n\r") != std::string::npos) { error = "invalid selection metadata"; return false; }
        if (!chosenAtStart.empty() && !v.uuid.empty() && chosenAtStart == v.uuid + " " + v.mount) return true;
        // Only this application directory is created, never the selected scratch directory.
        if (mkdir(selectionRoot.c_str(), 0700) != 0 && errno != EEXIST) { error = "selection directory is unavailable"; return false; }
        int d = directory(selectionRoot);
        struct stat st{};
        if (d < 0 || fstat(d, &st) || st.st_uid != getuid() || (st.st_mode & 077) || flock(d, LOCK_EX)) {
            if (d >= 0) ::close(d); error = "selection directory must be private and owned by this user"; return false;
        }
        auto finish = [&](bool ok) { flock(d, LOCK_UN); ::close(d); return ok; };
        int old = openat(d, "disk_selection", O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (old >= 0) {
            char buf[16385]; ssize_t n = read(old, buf, sizeof buf - 1);
            struct stat metadata{};
            bool safe = !fstat(old, &metadata) && S_ISREG(metadata.st_mode) && metadata.st_uid == getuid() && !(metadata.st_mode & 077);
            ::close(old);
            std::string text = n > 0 ? std::string(buf, size_t(n)) : "";
            bool match = safe && n < ssize_t(sizeof buf - 1) && text.rfind("uuid=" + v.uuid + "\nmount=" + v.mount + "\n", 0) == 0;
            if (!match) error = "saved disk selection conflicts with this volume or has unsafe metadata";
            return finish(match);
        }
        if (errno != ENOENT) { error = "saved disk selection cannot be opened"; return finish(false); }
        std::string temp = ".disk_selection." + std::to_string(getpid()) + "." + std::to_string(arc4random());
        int out = openat(d, temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (out < 0) { error = "selection temporary file cannot be created"; return finish(false); }
        std::string text = "uuid=" + v.uuid + "\nmount=" + v.mount + "\nname=" + v.name + "\nkind=" + v.kind + "\ntype=" + v.type + "\nprotocol=" + v.protocol + "\nremovable=" + v.removable + "\ntime=" + std::to_string(time(nullptr)) + "\n";
        bool ok = writeAll(out, text) && fsync(out) == 0;
        ::close(out);
        if (ok) ok = renameat(d, temp.c_str(), d, "disk_selection") == 0;
        if (!ok) { unlinkat(d, temp.c_str(), 0); error = "selection could not be saved"; }
        return finish(ok);
    }
    int scratch(int dir) override {
        for (unsigned i = 0; i < 8; ++i) {
            std::string name = ".s2c-scratch-" + std::to_string(getpid()) + "-" + std::to_string(arc4random());
            int fd = openat(dir, name.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd < 0) { if (errno == EEXIST) continue; return -1; }
            if (unlinkat(dir, name.c_str(), 0)) { ::close(fd); return -1; }
            return fd;
        }
        return -1;
    }
    std::string reserve(int fd, uint64_t n) override {
        // One request can succeed and still give less than asked: APFS returned 485 of 512 MiB on a fragmented internal
        // disk with 70 GiB free (iMac 2026-12-26). The rest is asked for again until all of it is held; no progress is an error,
        // and closing the unlinked file gives back what was held.
        for (uint64_t held = 0; held < n;) {
            fstore_t request{}; request.fst_flags = held ? F_ALLOCATEALL : F_ALLOCATECONTIG; request.fst_posmode = F_PEOFPOSMODE; request.fst_length = off_t(n - held);
            if (fcntl(fd, F_PREALLOCATE, &request) != 0) {
                if (request.fst_bytesalloc > 0) return "space reservation was short";
                request = {}; request.fst_flags = F_ALLOCATEALL; request.fst_posmode = F_PEOFPOSMODE; request.fst_length = off_t(n - held);
                if (fcntl(fd, F_PREALLOCATE, &request) != 0)
                    return errno == ENOTSUP || errno == EOPNOTSUPP ? "space reservation is unsupported" : "space reservation failed";
            }
            if (request.fst_bytesalloc <= 0) return "space reservation was short";
            held += uint64_t(request.fst_bytesalloc);
        }
        return "";
    }
    virtual bool truncateFile(int fd, uint64_t n) { return ftruncate(fd, off_t(n)) == 0; }
    virtual bool verifyLength(int fd, uint64_t n) {
        struct stat s{}; return fstat(fd, &s) == 0 && s.st_size == off_t(n);
    }
    bool length(int fd, uint64_t n) override { return truncateFile(fd, n) && verifyLength(fd, n); }
    void* map(int fd, uint64_t n) override { void* p = mmap(nullptr, size_t(n), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); return p == MAP_FAILED ? nullptr : p; }
    void unmap(void* p, uint64_t n) override { munmap(p, size_t(n)); }
    void close(int fd) override { ::close(fd); }
};
#if defined(S2C_DISK_TESTING)
inline Store*& injectedStore() { static Store* value = nullptr; return value; }
#endif
/// Called once before main: keeps the choice this program starts with, also for the programs it starts itself.
/// The GohanKuuda resident gives the same line to each job.
inline bool rememberChoice() {
    const char* path = std::getenv("SSD2CUDA_DISK");
    if (!path || !*path || std::getenv("SSD2CUDA_DISK_CHOSEN")) return false;
    std::string chosen = MacBackend().recorded();
    return !chosen.empty() && setenv("SSD2CUDA_DISK_CHOSEN", chosen.c_str(), 0) == 0;
}
inline Store& store() {
#if defined(S2C_DISK_TESTING)
    if (injectedStore()) return *injectedStore();
#endif
    // Intentionally process-lifetime: no static destructor may unmap memory still used by a worker.
    static auto* backend = [] { auto* b = new MacBackend; b->startedWith(std::getenv("SSD2CUDA_DISK_CHOSEN")); return b; }();
    static auto* value = new Store(*backend, environment());
    return *value;
}
} // namespace s2c::disk
#endif
