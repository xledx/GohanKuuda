// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Memory and events shared between processes (see s2c_ipc.h). Part of s2c_runtime.cpp, after everything else in it.
//
// cudaMalloc's memory (CPU mode) is ordinary memory until its handle is asked for. Then its pages are replaced, at the same
// address, by a POSIX shared memory object with the same contents, which another process opens by the name in the handle.
// Names are removed when the memory is freed and when the process ends; those of a process that crashed are removed by the
// next process that shares something (sweep). Objects: the data, then one page with a mark and a random number, so that a
// handle that is old, damaged or of another kind is refused.

#if defined(__APPLE__)
#define S2C_SHARE 1
#else
#define S2C_SHARE 0
#endif

#if S2C_SHARE
#include <dirent.h>
#include <sched.h>
#include <sys/mman.h>
#endif

namespace {

[[maybe_unused]] cudaError_t shareUnsupported(const char* api) {
#if S2C_SHARE
    return fail(cudaErrorNotSupported, "%s: sharing between processes works in CPU mode only (SSD2CUDA_DEVICE=cpu)", api);
#else
    return fail(cudaErrorNotSupported, "%s: sharing between processes is not supported on this system", api);
#endif
}

#if S2C_SHARE

/// What is in the 64 bytes of a cudaIpcMemHandle_t, a cudaIpcEventHandle_t or a cudaMemPoolPtrExportData.
struct ShareHandle {
    char magic[8];
    uint64_t size;    // as it was asked for
    char name[32];    // of the shared memory object
    uint64_t nonce;   // equal to the one in the object
    uint64_t pool;    // exported pointers: the pool's number
};
static_assert(sizeof(ShareHandle) == 64 && sizeof(cudaIpcMemHandle_t) == 64 && sizeof(cudaIpcEventHandle_t) == 64 &&
              sizeof(cudaMemPoolPtrExportData) == 64, "handles are 64 bytes");
constexpr char kMemMagic[8] = "S2CMEM1", kEventMagic[8] = "S2CEVT1", kPtrMagic[8] = "S2CPTR1", kVmMagic[8] = "S2CVM_1",
               kPoolMagic[8] = "S2CPOL1";

/// The last page of every object.
struct ShareMark { char magic[8]; uint64_t size, nonce; };

uint64_t randomNumber() {
    uint64_t v = 0;
    while (!v) arc4random_buf(&v, sizeof v);
    return v;
}
size_t roundPage(size_t n) {   // 0 if it does not fit
    const size_t p = pageSize();
    return n > SIZE_MAX / 2 ? 0 : (n + p - 1) / p * p;
}

// The names this process made. They have a lock of their own: an event's last user can be the CPU queue's thread, which must
// not wait for State::lock (its holder may be waiting for that queue).
std::mutex& namesLock() { static auto* m = new std::mutex; return *m; }
std::map<std::string, pid_t>& names() { static auto* n = new std::map<std::string, pid_t>; return *n; }

/// Where each name has an empty file "<pid>.<number>", so that the names of a crashed process can be found ("" if none).
const std::string& markerDir() {
    static const std::string* dir = [] {
        char tmp[PATH_MAX] = "";
        const size_t n = confstr(_CS_DARWIN_USER_TEMP_DIR, tmp, sizeof tmp);
        std::string d = n > 0 && n <= sizeof tmp ? std::string(tmp) + "s2c_ipc" : std::string();
        if (!d.empty() && mkdir(d.c_str(), 0700) != 0 && errno != EEXIST) d.clear();
        return new std::string(d);
    }();
    return *dir;
}
void removeName(const std::string& name) {
    shm_unlink(name.c_str());
    if (!markerDir().empty()) unlink((markerDir() + "/" + name.substr(5)).c_str());
}
void sweep() {   // the names of processes that no longer exist
    if (markerDir().empty()) return;
    DIR* d = opendir(markerDir().c_str());
    if (!d) return;
    while (dirent* e = readdir(d)) {
        int pid = 0, used = 0;
        unsigned number = 0;
        if (std::sscanf(e->d_name, "%d.%u%n", &pid, &number, &used) != 2 || e->d_name[used] || pid <= 0) continue;
        if (kill(pid, 0) != 0 && errno == ESRCH) removeName("/s2c." + std::string(e->d_name));
    }
    closedir(d);
}
void forgetName(const std::string& name) {
    std::lock_guard<std::mutex> g(namesLock());
    auto it = names().find(name);
    if (it == names().end()) return;
    if (it->second == getpid()) removeName(name);   // a fork()ed child must not remove its parent's
    names().erase(it);
}
void forgetAllNames() {
    std::lock_guard<std::mutex> g(namesLock());
    for (const auto& [name, pid] : names()) if (pid == getpid()) removeName(name);
    names().clear();
}

/// A new object of `bytes` (whole pages) and its mark, open for reading and writing; -1 with errno if there is none.
/// With `name`, it keeps a name until forgetName(); without, only the descriptor leads to it.
int newObject(const char (&magic)[8], size_t size, size_t bytes, uint64_t nonce, std::string* name) {
    static std::once_flag once;
    std::call_once(once, [] { sweep(); std::atexit(forgetAllNames); });
    static std::atomic<unsigned> number{0};
    int fd = -1;
    char s[32] = "";
    for (int tries = 0; fd < 0; ++tries) {
        std::snprintf(s, sizeof s, "/s2c.%d.%u", int(getpid()), ++number);
        fd = shm_open(s, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST || tries > 1000) return -1;
        shm_unlink(s);   // left by a process that had this number before and crashed
    }
    const size_t page = pageSize();
    void* m = MAP_FAILED;
    if (ftruncate(fd, off_t(bytes + page)) == 0) m = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED, fd, off_t(bytes));
    if (m == MAP_FAILED) {
        const int e = errno;
        shm_unlink(s);
        close(fd);
        errno = e;
        return -1;
    }
    ShareMark mark{{}, size, nonce};
    std::memcpy(mark.magic, magic, 8);
    std::memcpy(m, &mark, sizeof mark);
    munmap(m, page);
    if (!name) { shm_unlink(s); return fd; }
    *name = s;
    std::lock_guard<std::mutex> g(namesLock());
    names()[*name] = getpid();
    if (!markerDir().empty()) {
        const int marker = open((markerDir() + "/" + name->substr(5)).c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
        if (marker >= 0) close(marker);
    }
    return fd;
}

/// Reads the mark of the object behind fd: its size, if it is of this kind (and has this nonce, unless that is 0).
bool checkObject(int fd, const char (&magic)[8], uint64_t nonce, ShareMark* out) {
    struct stat s;
    const size_t page = pageSize();
    if (fd < 0 || fstat(fd, &s) != 0 || s.st_size < off_t(2 * page) || size_t(s.st_size) % page) return false;
    void* m = mmap(nullptr, page, PROT_READ, MAP_SHARED, fd, off_t(size_t(s.st_size) - page));
    if (m == MAP_FAILED) return false;
    std::memcpy(out, m, sizeof *out);
    munmap(m, page);
    return std::memcmp(out->magic, magic, 8) == 0 && (nonce == 0 || out->nonce == nonce) &&
           roundPage(out->size) + page == size_t(s.st_size);
}

}  // namespace
struct S2CMemPool {   // a pool that can be exported, or an imported one
    uint64_t id;
    bool imported;
    int fd;   // -1 for an imported pool
    size_t maxSize, used;
    std::atomic<uint64_t> releaseThreshold{0};
};
namespace {

struct Share {   // guarded by State::lock
    struct Mine { std::string name; uint64_t nonce; };
    std::map<uintptr_t, Mine> mine;   // cudaMalloc'd memory that is shared, by base address
    struct Opened { std::string name; uint64_t nonce; size_t size, bytes; int count; bool pointer; };
    std::map<uintptr_t, Opened> opened;   // other processes' memory (pointer: from cudaMemPoolImportPointer)
    std::set<cudaMemPool_t> pools;
    struct FromPool { cudaMemPool_t pool; size_t size; };   // pool: null once it is destroyed
    std::map<uintptr_t, FromPool> fromPool;
    std::map<uintptr_t, size_t> reserved, mapped;   // s2c::vm
};
Share& share() { static auto* s = new Share; return *s; }

/// The entry of `m` (base address -> something with a size) that holds p.
template <class Map, class Size> auto holding(Map& m, uintptr_t p, Size size) {
    auto it = m.upper_bound(p);
    if (it == m.begin()) return m.end();
    --it;
    return p - it->first < size(it->second) ? it : m.end();
}

/// Replaces the pages of cudaMalloc'd memory by a shared memory object with the same contents, at the same address.
cudaError_t shareInPlace(const char* api, uintptr_t base, size_t size, Share::Mine* out) {
    auto it = share().mine.find(base);
    if (it == share().mine.end()) {
        const size_t bytes = roundPage(size);
        void* const at = reinterpret_cast<void*>(base);
        Share::Mine m{"", randomNumber()};
        const int fd = newObject(kMemMagic, size, bytes, m.nonce, &m.name);
        if (fd < 0) return fail(cudaErrorMemoryAllocation, "%s: no shared memory of %zu bytes: %s", api, size, std::strerror(errno));
        void* copy = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        bool ok = copy != MAP_FAILED;
        if (ok) {
            std::memcpy(copy, at, bytes);
            ok = mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == at;
            if (!ok) {   // the old pages may be gone: ordinary ones again, with the same contents
                if (mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) != at) {
                    std::fprintf(stderr, "[ssd2cuda] %s: the memory could not be put back: %s\n", api, std::strerror(errno));
                    std::abort();
                }
                std::memcpy(at, copy, bytes);
            }
            munmap(copy, bytes);
        }
        close(fd);
        if (!ok) {
            forgetName(m.name);
            return fail(cudaErrorMemoryAllocation, "%s: %zu bytes of shared memory could not be mapped", api, size);
        }
        it = share().mine.emplace(base, m).first;
    }
    *out = it->second;
    return cudaSuccess;
}

/// Opens the memory in a handle that has been checked to be of the right kind; the same memory again: the same address.
cudaError_t openShared(const char* api, const ShareHandle& h, bool pointer, void** out) {
    if (std::memchr(h.name, 0, sizeof h.name) == nullptr || std::strncmp(h.name, "/s2c.", 5) != 0 || !h.nonce)
        return fail(cudaErrorInvalidValue, "%s: not a handle", api);
    for (auto& [base, o] : share().opened)
        if (o.name == h.name && o.nonce == h.nonce && o.pointer == pointer) {
            ++o.count;
            *out = reinterpret_cast<void*>(base);
            return cudaSuccess;
        }
    const int fd = shm_open(h.name, O_RDWR);
    if (fd < 0) return fail(cudaErrorInvalidResourceHandle, "%s: the memory no longer exists (%s)", api, std::strerror(errno));
    ShareMark mark;
    if (!checkObject(fd, kMemMagic, h.nonce, &mark) || mark.size != h.size) {
        close(fd);
        return fail(cudaErrorInvalidResourceHandle, "%s: the handle does not belong to this memory", api);
    }
    const size_t bytes = roundPage(h.size);
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int e = errno;
    close(fd);
    if (p == MAP_FAILED) return fail(cudaErrorMemoryAllocation, "%s: %zu bytes could not be mapped: %s", api, h.size, std::strerror(e));
    share().opened[reinterpret_cast<uintptr_t>(p)] = {h.name, h.nonce, h.size, bytes, 1, pointer};
    *out = p;
    return cudaSuccess;
}

/// Called before cudaMalloc'd memory goes back to malloc: ordinary pages again. False: they could not be had (keep the address).
bool shareRelease(uintptr_t base, size_t size) {
    if (auto f = share().fromPool.find(base); f != share().fromPool.end()) {
        if (f->second.pool) f->second.pool->used -= f->second.size;
        share().fromPool.erase(f);
    }
    auto it = share().mine.find(base);
    if (it == share().mine.end()) return true;
    void* const at = reinterpret_cast<void*>(base);
    const bool ok = mmap(at, roundPage(size), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == at;
    forgetName(it->second.name);
    share().mine.erase(it);
    return ok;
}
bool closeOpened(uintptr_t base, bool pointer) {
    auto it = share().opened.find(base);
    if (it == share().opened.end() || it->second.pointer != pointer) return false;
    if (--it->second.count == 0) {
        munmap(reinterpret_cast<void*>(base), it->second.bytes);
        share().opened.erase(it);
    }
    return true;
}
/// cudaFree of an imported pointer.
bool shareFreeImported(void* p) { return closeOpened(reinterpret_cast<uintptr_t>(p), true); }
/// cudaPointerGetAttributes: memory that cudaMalloc does not know.
bool shareKnows(uintptr_t p) {
    return holding(share().opened, p, [](const Share::Opened& o) { return o.size; }) != share().opened.end() ||
           holding(share().mapped, p, [](size_t n) { return n; }) != share().mapped.end();
}
void shareReset() {   // cudaDeviceReset
    Share& s = share();
    for (auto& [base, o] : s.opened) munmap(reinterpret_cast<void*>(base), o.bytes);
    for (auto& [base, n] : s.reserved) munmap(reinterpret_cast<void*>(base), n);
    for (cudaMemPool_t p : s.pools) { if (p->fd >= 0) close(p->fd); delete p; }
    s.opened.clear();
    s.reserved.clear();
    s.mapped.clear();
    s.pools.clear();
    s.fromPool.clear();
}
S2CMemPool* sharePool(cudaMemPool_t pool) { return share().pools.count(pool) ? pool : nullptr; }
bool sharedPool(cudaMemPool_t pool) {
    std::lock_guard<std::recursive_mutex> g(st().lock);
    return sharePool(pool) != nullptr;
}
std::atomic<uint64_t>* sharedPoolThreshold(cudaMemPool_t pool) {
    std::lock_guard<std::recursive_mutex> g(st().lock);
    S2CMemPool* p = sharePool(pool);
    return p ? &p->releaseThreshold : nullptr;
}

// MARK: - Events
// An event's object holds the number of times it was recorded, and for each of the last kSlots records whether its work is
// done and which process made it. Waiting means: for the record that is the last one now, as in CUDA.

struct EventPage {
    static constexpr unsigned kSlots = 128;
    std::atomic<uint64_t> recorded;
    std::atomic<uint64_t> done[kSlots];   // the newest finished record of this slot
    std::atomic<uint64_t> who[kSlots];    // record << 24 | process
    bool finished(uint64_t r) const { return r == 0 || done[r % kSlots].load(std::memory_order_acquire) >= r; }
};
static_assert(sizeof(EventPage) <= 4096 && std::atomic<uint64_t>::is_always_lock_free, "one page, usable between processes");

}  // namespace
struct S2CSharedEvent {
    EventPage* page = nullptr;
    std::string name;
    uint64_t nonce = 0;
    bool mine = false;
    ~S2CSharedEvent() {
        if (page) munmap(page, pageSize());
        if (mine) forgetName(name);
    }
};
namespace {

cudaError_t newSharedEvent(std::shared_ptr<S2CSharedEvent>* out) {
    auto e = std::make_shared<S2CSharedEvent>();
    e->nonce = randomNumber();
    const int fd = newObject(kEventMagic, sizeof(EventPage), pageSize(), e->nonce, &e->name);
    if (fd < 0) return fail(cudaErrorMemoryAllocation, "cudaEventCreateWithFlags: no shared memory for the event: %s", std::strerror(errno));
    e->mine = true;
    void* p = mmap(nullptr, pageSize(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return fail(cudaErrorMemoryAllocation, "cudaEventCreateWithFlags: the event could not be mapped");
    e->page = static_cast<EventPage*>(p);   // new shared memory is zero: never recorded
    *out = e;
    return cudaSuccess;
}

/// Waits until record r is done; false if the process that made it has ended without finishing it.
bool waitRecord(const EventPage& p, uint64_t r) {
    const double start = nowSeconds();
    bool told = false;
    for (unsigned n = 0; !p.finished(r); ++n) {
        if (n < 1000) { sched_yield(); continue; }
        usleep(n < 3000 ? 50 : 500);
        if (n % 200) continue;
        const uint64_t who = p.who[r % EventPage::kSlots].load();
        const pid_t pid = pid_t(who & 0xffffff);
        if (who >> 24 == (r & 0xffffffffffu) && kill(pid, 0) != 0 && errno == ESRCH && !p.finished(r)) return false;
        if (!told && nowSeconds() - start > 30) {
            told = true;
            std::fprintf(stderr, "[ssd2cuda] still waiting for an event of process %d after 30 s\n", int(pid));
        }
    }
    return true;
}
const char* const kRecorderGone = "the process that recorded the event ended before its work was done";

/// cudaEventRecord (State::lock is held, so that a wait made after this record is also queued after it).
cudaError_t recordShared(const std::shared_ptr<S2CSharedEvent>& e, int device) {
    EventPage& p = *e->page;
    const uint64_t r = p.recorded.fetch_add(1) + 1;
    if (r > EventPage::kSlots && !waitRecord(p, r - EventPage::kSlots))   // the slot is still in use
        return fail(cudaErrorLaunchFailure, "cudaEventRecord: %s", kRecorderGone);
    p.who[r % EventPage::kSlots].store(r << 24 | uint64_t(getpid()));
    struct Job { std::shared_ptr<S2CSharedEvent> e; uint64_t r; };
    auto finish = [](void* a) {
        Job* j = static_cast<Job*>(a);
        j->e->page->done[j->r % EventPage::kSlots].store(j->r, std::memory_order_release);
    };
    Job* j = new Job{e, r};
    if (!gpuIdle()) s2c::cpu::runInQueue("cudaEventRecord", finish, j, [](void* a) { delete static_cast<Job*>(a); }, device);
    else { finish(j); delete j; }
    return cudaSuccess;
}
/// cudaStreamWaitEvent (State::lock is held): the work queued after this waits, the caller does not.
cudaError_t waitSharedInQueue(const std::shared_ptr<S2CSharedEvent>& e, int device) {
    const uint64_t r = e->page->recorded.load();
    if (e->page->finished(r)) return cudaSuccess;
    struct Job { std::shared_ptr<S2CSharedEvent> e; uint64_t r; };
    s2c::cpu::runInQueue("cudaStreamWaitEvent", [](void* a) {
        Job* j = static_cast<Job*>(a);
        if (waitRecord(*j->e->page, j->r)) return;
        std::fprintf(stderr, "[ssd2cuda] cudaStreamWaitEvent: %s\n", kRecorderGone);
        s2c::cpu::setSticky(cudaErrorLaunchFailure);
    }, new Job{e, r}, [](void* a) { delete static_cast<Job*>(a); }, device);
    return cudaSuccess;
}

cudaError_t waitShared(const std::shared_ptr<S2CSharedEvent>& e) {   // cudaEventSynchronize: the caller waits
    if (!waitRecord(*e->page, e->page->recorded.load())) return fail(cudaErrorLaunchFailure, "cudaEventSynchronize: %s", kRecorderGone);
    return st().sticky;
}
bool sharedDone(const std::shared_ptr<S2CSharedEvent>& e) { return e->page->finished(e->page->recorded.load()); }

#endif  // S2C_SHARE
}  // namespace

// MARK: - The CUDA functions

#if S2C_SHARE
#define S2C_SHARE_ENTRY(api)                                                                                      \
    if (::s2c::cpu::t) return deviceSideRefusal(api);                                                             \
    if (!ensureDevice()) return cudaErrorNoDevice;                                                                \
    if (!::s2c::cpu::active()) return shareUnsupported(api);                                                      \
    std::lock_guard<std::recursive_mutex> guard(st().lock)
#else
#define S2C_SHARE_ENTRY(api) if (true) return shareUnsupported(api)
#endif

cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr) {
    if (!handle || !devPtr) return fail(cudaErrorInvalidValue, "cudaIpcGetMemHandle: null argument");
    S2C_SHARE_ENTRY("cudaIpcGetMemHandle");
#if S2C_SHARE
    const uintptr_t base = reinterpret_cast<uintptr_t>(devPtr);
    auto it = st().cpuAllocs.find(base);
    if (it == st().cpuAllocs.end() || st().hostAllocs.count(base))
        return fail(cudaErrorInvalidValue, "cudaIpcGetMemHandle: not the start of memory from cudaMalloc");
    waitAll();   // the pages are about to change
    Share::Mine m;
    if (cudaError_t e = shareInPlace("cudaIpcGetMemHandle", base, it->second, &m)) return e;
    ShareHandle h{{}, it->second, {}, m.nonce, 0};
    std::memcpy(h.magic, kMemMagic, 8);
    std::memcpy(h.name, m.name.c_str(), m.name.size() + 1);
    std::memcpy(handle, &h, sizeof h);
    return cudaSuccess;
#endif
}

cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
    if (!devPtr || (flags & ~unsigned(cudaIpcMemLazyEnablePeerAccess)))
        return fail(cudaErrorInvalidValue, "cudaIpcOpenMemHandle: devPtr is null or the flags are unknown");
    (void)handle;
    S2C_SHARE_ENTRY("cudaIpcOpenMemHandle");
#if S2C_SHARE
    ShareHandle h;
    std::memcpy(&h, &handle, sizeof h);
    if (std::memcmp(h.magic, kMemMagic, 8) != 0) return fail(cudaErrorInvalidValue, "cudaIpcOpenMemHandle: not a memory handle");
    return openShared("cudaIpcOpenMemHandle", h, false, devPtr);
#endif
}

cudaError_t cudaIpcCloseMemHandle(void* devPtr) {
    S2C_SHARE_ENTRY("cudaIpcCloseMemHandle");
#if S2C_SHARE
    waitAll();   // a kernel may still be using it
    if (!devPtr || !closeOpened(reinterpret_cast<uintptr_t>(devPtr), false))
        return fail(cudaErrorInvalidValue, "cudaIpcCloseMemHandle: the pointer did not come from cudaIpcOpenMemHandle");
    return cudaSuccess;
#endif
}

cudaError_t cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event) {
    if (!handle || !event) return fail(cudaErrorInvalidValue, "cudaIpcGetEventHandle: null argument");
    S2C_SHARE_ENTRY("cudaIpcGetEventHandle");
#if S2C_SHARE
    if (!event->shared || !event->shared->mine)
        return fail(cudaErrorInvalidResourceHandle, "cudaIpcGetEventHandle: the event was not made with cudaEventInterprocess");
    ShareHandle h{{}, sizeof(EventPage), {}, event->shared->nonce, 0};
    std::memcpy(h.magic, kEventMagic, 8);
    std::memcpy(h.name, event->shared->name.c_str(), event->shared->name.size() + 1);
    std::memcpy(handle, &h, sizeof h);
    return cudaSuccess;
#endif
}

cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle) {
    if (!event) return fail(cudaErrorInvalidValue, "cudaIpcOpenEventHandle: event is null");
    (void)handle;
    S2C_SHARE_ENTRY("cudaIpcOpenEventHandle");
#if S2C_SHARE
    ShareHandle h;
    std::memcpy(&h, &handle, sizeof h);
    if (std::memcmp(h.magic, kEventMagic, 8) != 0 || std::memchr(h.name, 0, sizeof h.name) == nullptr ||
        std::strncmp(h.name, "/s2c.", 5) != 0 || !h.nonce)
        return fail(cudaErrorInvalidValue, "cudaIpcOpenEventHandle: not an event handle");
    const int fd = shm_open(h.name, O_RDWR);
    if (fd < 0) return fail(cudaErrorInvalidResourceHandle, "cudaIpcOpenEventHandle: the event no longer exists (%s)", std::strerror(errno));
    ShareMark mark;
    void* p = checkObject(fd, kEventMagic, h.nonce, &mark) && mark.size == sizeof(EventPage)
                  ? mmap(nullptr, pageSize(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (p == MAP_FAILED) return fail(cudaErrorInvalidResourceHandle, "cudaIpcOpenEventHandle: the handle does not belong to this event");
    auto e = std::make_shared<S2CSharedEvent>();
    e->page = static_cast<EventPage*>(p);
    e->name = h.name;
    e->nonce = h.nonce;
    *event = new S2CEvent;
    (*event)->shared = e;
    return cudaSuccess;
#endif
}

cudaError_t cudaMemPoolCreate(cudaMemPool_t* pool, const cudaMemPoolProps* props) {
    if (!pool || !props) return fail(cudaErrorInvalidValue, "cudaMemPoolCreate: null argument");
    if (props->handleTypes == cudaMemHandleTypeNone) return cudaDeviceGetDefaultMemPool(pool, deviceTotal() == 1 ? 0 : props->location.id);   // w15, w31gy
    S2C_SHARE_ENTRY("cudaMemPoolCreate (with handleTypes)");
#if S2C_SHARE
    if (props->handleTypes != cudaMemHandleTypePosixFileDescriptor)
        return fail(cudaErrorNotSupported, "cudaMemPoolCreate: handle type %d is not supported here", int(props->handleTypes));
    if (props->allocType != cudaMemAllocationTypePinned || props->location.type != cudaMemLocationTypeDevice || props->location.id != 0)
        return fail(cudaErrorInvalidValue, "cudaMemPoolCreate: an exportable pool needs pinned memory on device 0");
    const uint64_t id = randomNumber();
    const int fd = newObject(kPoolMagic, pageSize(), pageSize(), id, nullptr);
    if (fd < 0) return fail(cudaErrorMemoryAllocation, "cudaMemPoolCreate: no shared memory: %s", std::strerror(errno));
    *pool = new S2CMemPool{id, false, fd, props->maxSize, 0};
    share().pools.insert(*pool);
    return cudaSuccess;
#endif
}

cudaError_t cudaMemPoolDestroy(cudaMemPool_t pool) {
    if (::s2c::cpu::t) return deviceSideRefusal("cudaMemPoolDestroy");
    if (!pool) return fail(cudaErrorInvalidValue, "cudaMemPoolDestroy: pool is null");
    if (defaultPoolDevice(pool) >= 0) return cudaSuccess;   // w15
    std::lock_guard<std::recursive_mutex> guard(st().lock);
#if S2C_SHARE
    if (!sharePool(pool)) return fail(cudaErrorInvalidValue, "cudaMemPoolDestroy: not a pool");
    for (auto& [base, f] : share().fromPool) if (f.pool == pool) f.pool = nullptr;   // its memory lives until it is freed
    if (pool->fd >= 0) close(pool->fd);
    share().pools.erase(pool);
    delete pool;
    return cudaSuccess;
#else
    return fail(cudaErrorInvalidValue, "cudaMemPoolDestroy: not a pool");
#endif
}

cudaError_t cudaMallocFromPoolAsync(void** ptr, size_t size, cudaMemPool_t pool, cudaStream_t stream) {
    if (::s2c::cpu::t) return deviceSideRefusal("cudaMallocFromPoolAsync");
    if (!ptr) return fail(cudaErrorInvalidValue, "cudaMallocFromPoolAsync: ptr is null");
    if (const int owner = defaultPoolDevice(pool); owner >= 0) {   // w15
        const cudaError_t e = cudaMallocAsync(ptr, size, stream);
        if (!e) tagDevice(*ptr, owner);   // w31gy
        return e;
    }
    std::lock_guard<std::recursive_mutex> guard(st().lock);
#if S2C_SHARE
    if (S2CMemPool* p = sharePool(pool)) {
        if (p->imported) return fail(cudaErrorInvalidValue, "cudaMallocFromPoolAsync: an imported pool cannot make new memory");
        if (p->maxSize && (size > p->maxSize || p->used > p->maxSize - size))
            return fail(cudaErrorMemoryAllocation, "cudaMallocFromPoolAsync: the pool's %zu bytes are used up", p->maxSize);
        if (captureUnsupported(stream, "cudaMallocFromPoolAsync from an exportable pool")) return cudaErrorStreamCaptureUnsupported;
        if (cudaError_t e = cudaMallocAsync(ptr, size, stream)) return e;
        if (*ptr) {
            share().fromPool[reinterpret_cast<uintptr_t>(*ptr)] = {pool, size};
            p->used += size;
        }
        return cudaSuccess;
    }
#endif
    return fail(cudaErrorInvalidValue, "cudaMallocFromPoolAsync: not a pool");
}

cudaError_t cudaMemPoolExportToShareableHandle(void* out, cudaMemPool_t pool, cudaMemAllocationHandleType type, unsigned int flags) {
    if (!out || flags) return fail(cudaErrorInvalidValue, "cudaMemPoolExportToShareableHandle: the place for the handle is null or the flags are not 0");
    (void)pool, (void)type;
    S2C_SHARE_ENTRY("cudaMemPoolExportToShareableHandle");
#if S2C_SHARE
    S2CMemPool* p = sharePool(pool);
    if (!p || p->imported || type != cudaMemHandleTypePosixFileDescriptor)
        return fail(cudaErrorInvalidValue, "cudaMemPoolExportToShareableHandle: the pool was not made for this kind of handle");
    const int fd = fcntl(p->fd, F_DUPFD_CLOEXEC, 0);
    if (fd < 0) return fail(cudaErrorMemoryAllocation, "cudaMemPoolExportToShareableHandle: no file descriptor: %s", std::strerror(errno));
    *static_cast<int*>(out) = fd;
    return cudaSuccess;
#endif
}

cudaError_t cudaMemPoolImportFromShareableHandle(cudaMemPool_t* pool, void* handle, cudaMemAllocationHandleType type, unsigned int flags) {
    if (!pool || flags) return fail(cudaErrorInvalidValue, "cudaMemPoolImportFromShareableHandle: pool is null or the flags are not 0");
    (void)handle, (void)type;
    S2C_SHARE_ENTRY("cudaMemPoolImportFromShareableHandle");
#if S2C_SHARE
    if (type != cudaMemHandleTypePosixFileDescriptor)
        return fail(cudaErrorNotSupported, "cudaMemPoolImportFromShareableHandle: handle type %d is not supported here", int(type));
    ShareMark mark;
    if (!checkObject(int(reinterpret_cast<intptr_t>(handle)), kPoolMagic, 0, &mark))
        return fail(cudaErrorInvalidValue, "cudaMemPoolImportFromShareableHandle: not a pool's file descriptor");
    *pool = new S2CMemPool{mark.nonce, true, -1, 0, 0};
    share().pools.insert(*pool);
    return cudaSuccess;
#endif
}

cudaError_t cudaMemPoolExportPointer(cudaMemPoolPtrExportData* data, void* ptr) {
    if (!data || !ptr) return fail(cudaErrorInvalidValue, "cudaMemPoolExportPointer: null argument");
    S2C_SHARE_ENTRY("cudaMemPoolExportPointer");
#if S2C_SHARE
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    auto f = share().fromPool.find(base);
    if (f == share().fromPool.end() || !f->second.pool)
        return fail(cudaErrorInvalidValue, "cudaMemPoolExportPointer: not the start of memory from an exportable pool");
    waitAll();   // the pages are about to change
    Share::Mine m;
    if (cudaError_t e = shareInPlace("cudaMemPoolExportPointer", base, f->second.size, &m)) return e;
    ShareHandle h{{}, f->second.size, {}, m.nonce, f->second.pool->id};
    std::memcpy(h.magic, kPtrMagic, 8);
    std::memcpy(h.name, m.name.c_str(), m.name.size() + 1);
    std::memcpy(data, &h, sizeof h);
    return cudaSuccess;
#endif
}

cudaError_t cudaMemPoolImportPointer(void** ptr, cudaMemPool_t pool, cudaMemPoolPtrExportData* data) {
    if (!ptr || !data) return fail(cudaErrorInvalidValue, "cudaMemPoolImportPointer: null argument");
    (void)pool;
    S2C_SHARE_ENTRY("cudaMemPoolImportPointer");
#if S2C_SHARE
    S2CMemPool* p = sharePool(pool);
    if (!p || !p->imported) return fail(cudaErrorInvalidValue, "cudaMemPoolImportPointer: not an imported pool");
    ShareHandle h;
    std::memcpy(&h, data, sizeof h);
    if (std::memcmp(h.magic, kPtrMagic, 8) != 0 || h.pool != p->id)
        return fail(cudaErrorInvalidValue, "cudaMemPoolImportPointer: the pointer does not belong to this pool");
    return openShared("cudaMemPoolImportPointer", h, true, ptr);
#endif
}

// MARK: - Virtual memory (for cuda.h)

namespace s2c {
namespace vm {
#if S2C_SHARE
bool real() { return ensureDevice() && cpu::active(); }
cudaError_t reserve(void** out, size_t size, size_t alignment) {
    S2C_SHARE_ENTRY("cuMemAddressReserve");
    if (alignment < kGranularity) alignment = kGranularity;
    if (!out || !size || size % kGranularity || alignment & (alignment - 1) || size > SIZE_MAX / 4 || alignment > SIZE_MAX / 4)
        return fail(cudaErrorInvalidValue, "cuMemAddressReserve: the size must be a multiple of %zu and the alignment a power of 2", kGranularity);
    void* raw = mmap(nullptr, size + alignment, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (raw == MAP_FAILED) return fail(cudaErrorMemoryAllocation, "cuMemAddressReserve: no %zu bytes of addresses", size);
    const uintptr_t r = reinterpret_cast<uintptr_t>(raw), p = (r + alignment - 1) & ~uintptr_t(alignment - 1);
    if (p > r) munmap(raw, p - r);
    if (r + alignment > p) munmap(reinterpret_cast<void*>(p + size), r + alignment - p);
    share().reserved[p] = size;
    *out = reinterpret_cast<void*>(p);
    return cudaSuccess;
}
cudaError_t release(void* ptr, size_t size) {
    S2C_SHARE_ENTRY("cuMemAddressFree");
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    auto it = share().reserved.find(p);
    if (it == share().reserved.end() || it->second != size)
        return fail(cudaErrorInvalidValue, "cuMemAddressFree: not a range from cuMemAddressReserve, or another size");
    waitAll();
    share().mapped.erase(share().mapped.lower_bound(p), share().mapped.lower_bound(p + size));
    share().reserved.erase(it);
    munmap(ptr, size);
    return cudaSuccess;
}
cudaError_t create(int* fd, size_t size) {
    S2C_SHARE_ENTRY("cuMemCreate");
    if (!fd || !size || size % kGranularity || size > SIZE_MAX / 4)
        return fail(cudaErrorInvalidValue, "cuMemCreate: the size must be a multiple of %zu", kGranularity);
    *fd = newObject(kVmMagic, size, size, randomNumber(), nullptr);
    return *fd >= 0 ? cudaSuccess : fail(cudaErrorMemoryAllocation, "cuMemCreate: no shared memory of %zu bytes: %s", size, std::strerror(errno));
}
cudaError_t exportFd(int* out, int fd) {
    S2C_SHARE_ENTRY("cuMemExportToShareableHandle");
    const int copy = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (copy < 0) return fail(cudaErrorMemoryAllocation, "cuMemExportToShareableHandle: no file descriptor: %s", std::strerror(errno));
    *out = copy;
    return cudaSuccess;
}
cudaError_t importFd(int* fd, size_t* size, int from) {
    S2C_SHARE_ENTRY("cuMemImportFromShareableHandle");
    ShareMark mark;
    if (!checkObject(from, kVmMagic, 0, &mark))
        return fail(cudaErrorInvalidValue, "cuMemImportFromShareableHandle: not a file descriptor of cuMemCreate's memory");
    *size = mark.size;
    *fd = fcntl(from, F_DUPFD_CLOEXEC, 0);
    return *fd >= 0 ? cudaSuccess : fail(cudaErrorMemoryAllocation, "cuMemImportFromShareableHandle: no file descriptor: %s", std::strerror(errno));
}
void closeFd(int fd) { if (fd >= 0) close(fd); }
cudaError_t map(void* ptr, size_t size, int fd, size_t offset, size_t allocation) {
    S2C_SHARE_ENTRY("cuMemMap");
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    auto& m = share().mapped;
    auto r = holding(share().reserved, p, [](size_t n) { return n; });
    if (!size || (p | size | offset) % kGranularity || offset > allocation || size > allocation - offset ||
        r == share().reserved.end() || size > r->second - (p - r->first))
        return fail(cudaErrorInvalidValue, "cuMemMap: outside the reserved addresses or the memory, or not a multiple of %zu", kGranularity);
    auto next = m.lower_bound(p);
    if ((next != m.end() && next->first < p + size) || holding(m, p, [](size_t n) { return n; }) != m.end())
        return fail(cudaErrorInvalidValue, "cuMemMap: something is already mapped there");
    if (mmap(ptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, off_t(offset)) != ptr)
        return fail(cudaErrorMemoryAllocation, "cuMemMap: %s", std::strerror(errno));
    m[p] = size;
    return cudaSuccess;
}
bool mapped(const void* ptr, size_t size) {
    std::lock_guard<std::recursive_mutex> guard(st().lock);
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    auto& m = share().mapped;
    auto it = holding(m, p, [](size_t n) { return n; });
    uintptr_t at = p;
    while (at - p < size) {
        if (it == m.end() || it->first > at) return false;
        at = it->first + it->second;
        ++it;
    }
    return true;
}
cudaError_t unmap(void* ptr, size_t size) {
    S2C_SHARE_ENTRY("cuMemUnmap");
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    auto& m = share().mapped;
    const auto first = m.find(p), last = m.lower_bound(p + size);
    if (!size || first == m.end() || !mapped(ptr, size) || std::prev(last)->first + std::prev(last)->second != p + size)
        return fail(cudaErrorInvalidValue, "cuMemUnmap: the range does not start and end with mapped memory");
    waitAll();   // a kernel may still be using it
    if (mmap(ptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) != ptr)
        return fail(cudaErrorUnknown, "cuMemUnmap: %s", std::strerror(errno));
    m.erase(first, last);
    return cudaSuccess;
}
#else
bool real() { return false; }
cudaError_t reserve(void**, size_t, size_t) { return shareUnsupported("cuMemAddressReserve"); }
cudaError_t release(void*, size_t) { return shareUnsupported("cuMemAddressFree"); }
cudaError_t create(int*, size_t) { return shareUnsupported("cuMemCreate"); }
cudaError_t exportFd(int*, int) { return shareUnsupported("cuMemExportToShareableHandle"); }
cudaError_t importFd(int*, size_t*, int) { return shareUnsupported("cuMemImportFromShareableHandle"); }
void closeFd(int) {}
cudaError_t map(void*, size_t, int, size_t, size_t) { return shareUnsupported("cuMemMap"); }
cudaError_t unmap(void*, size_t) { return shareUnsupported("cuMemUnmap"); }
bool mapped(const void*, size_t) { return false; }
#endif
}  // namespace vm
}  // namespace s2c
