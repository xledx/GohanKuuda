// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA runtime — CUDA runtime API on Metal (see s2c_runtime.h), and the host side of CPU mode.
//
// Built with -DS2C_METAL=0 it has no Metal at all and runs every kernel in CPU mode (s2c_cpu.cpp): for
// computers without Metal (Linux, Windows, old Macs), and to check that build on a Mac (s2cc -cpu-only).

#ifndef S2C_METAL
#define S2C_METAL 1
#endif

#if S2C_METAL
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#else
namespace MTL {   // only pointers to these remain in the state (always null)
struct Device;
struct CommandQueue;
struct CommandBuffer;
struct Buffer;
struct Library;
struct ComputePipelineState;
}  // namespace MTL
#endif

#if S2C_METAL
// macOS 10.13 and 10.14 lack some properties of Metal's objects; asking for one that is not there would end the program.
static bool hasProperty(const void* object, const char* name) {
    return object && reinterpret_cast<bool (*)(const void*, SEL, SEL)>(&objc_msgSend)(object, sel_registerName("respondsToSelector:"), sel_registerName(name));
}
static size_t largestBuffer(MTL::Device* d) { return hasProperty(d, "maxBufferLength") ? d->maxBufferLength() : size_t(1) << 30; }
#endif

#include "s2c_runtime.h"
#include "s2c_cpu.h"
#if defined(__APPLE__)
#include "s2c_disk.h"
#include "s2c_resources.h"
namespace { [[maybe_unused]] const bool gDiskChoiceKept = s2c::disk::rememberChoice(); }   // before main
#endif
#if S2C_METAL
#include "s2c_gpu_select.h"
#endif

#include <errno.h>   // program_invocation_short_name (glibc)
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>   // MinGW's also has getpid, open, write and close
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define NOGDI
#include <malloc.h>   // _aligned_malloc
#include <windows.h>
#endif

#include <atomic>
#include <sys/stat.h>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace {

/// When a piece of queued GPU work finished (host clock, seconds); 0 while it runs. Events point at one.
struct Completion { std::atomic<double> doneAt{0}; };

/// GPU work that has been committed but not yet finished on the host side (errors checked, printf
/// output printed, temporary buffers released). Finished in submission order.
struct Pending {
    uint64_t seq;
    MTL::CommandBuffer* cb;   // retained
    std::shared_ptr<Completion> done;
    std::string what;         // for error messages
    MTL::Buffer* printfBuffer = nullptr;
    const char* const* formats = nullptr;
    std::vector<MTL::Buffer*> temporary;
    bool held = false;   // w15i: held until the next wait (not yet committed)
    int device = 0;      // w31gy
};

struct State {
    MTL::Device* device = nullptr;
    MTL::CommandQueue* queue = nullptr;
    bool initTried = false;
    bool holding = false;   // w15i: a kernel waits for the host: queued work is not committed until the next wait
    bool processHooks = false;   // status, fault handlers and atexit hooks belong to the process, not a device context
    uint64_t generation = 1;   // invalidates graph objects that retain pre-reset device pointers
    struct Unit {
        const char* source;   // Metal code translated from one .cu file
        const char* cuFile;
        MTL::Library* library;
        const char* const* formats;   // device printf format strings, by id
    };
    std::vector<Unit> units;
    std::map<std::string, MTL::ComputePipelineState*> pipelines;    // by Metal function name
    // MacBook 2026-12-09: pipelines this GPU's compiler refused (same key as pipelines), with the error and message.
    // A refusal does not change on a second try, and on the MacBook's Intel GPU each later try waits about 30 s.
    std::map<std::string, std::pair<cudaError_t, std::string>> refusedPipelines;
    int warpOps = -1;        // whether this GPU builds the SIMD-group functions warp code needs (-1: not asked yet)
    int warpWidth = 0;       // the SIMD width of that test kernel (64 on the MacBook's AMD GPU)
    std::string warpOpsWhy;  // the compiler's answer when it does not
    std::map<uintptr_t, std::pair<MTL::Buffer*, size_t>> buffers;   // base address -> (buffer, size)
    std::vector<std::pair<void*, size_t>> pendingGlobals;   // __device__ variables made before the GPU was opened
    struct Global { void* ptr; size_t length; std::vector<uint8_t> initial; int copies = 1; };   // copies: w31gy, one for each device
    std::vector<Global> globals;   // host addresses held by static __device__ symbols; never free these on reset
    std::map<uintptr_t, size_t> cpuAllocs;   // CPU mode: cudaMalloc'd memory (base address -> size)
    std::map<uintptr_t, int> deviceOf;       // w31gy: the memory of devices other than 0 (base address -> device)
    std::set<std::pair<int, int>> peers;     // w31gy: (device, peer) with cudaDeviceEnablePeerAccess
    std::set<uintptr_t> hostAllocs;   // allocations returned by cudaMallocHost/cudaHostAlloc
    std::set<uintptr_t> registeredHost;   // caller-owned memory wrapped by cudaHostRegister
    cudaError_t lastError = cudaSuccess;
    cudaError_t sticky = cudaSuccess;   // a device-side assert: reported by every synchronization until cudaDeviceReset
    std::string lastKernel;
    // Launches and async copies are queued on one Metal command queue, which runs them in order
    // (so all CUDA streams behave like one stream). `lock` guards the queue for multithreaded hosts.
    std::deque<Pending> pending;
    uint64_t nextSeq = 1;
    std::recursive_mutex lock;
};

State& st() {
    static State s;
    return s;
}

/// w31gy: how many devices the program sees (s2cc -devices=N; 1 without it). Set while the program's variables are made.
int& deviceTotal() {
    static int n = 1;
    return n;
}

cudaError_t fail(cudaError_t e, const char* fmt, ...) {
    std::fprintf(stderr, "[ssd2cuda] ");
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
    // called from device code, the error belongs to that CUDA thread (as in CUDA), not to the host.
    if (int* lane = ::s2c::cpu::deviceLastError()) *lane = e;
    else st().lastError = e;
    return e;
}

#if S2C_METAL
NS::String* nsstr(const char* s) { return NS::String::string(s, NS::UTF8StringEncoding); }
#endif

size_t pageSize() {
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    return size_t(getpagesize());
#endif
}

/// Page-aligned memory (cudaMalloc in CPU mode, __device__ variables); nullptr if there is not enough.
void* alignedAlloc(size_t size) {
#if defined(_WIN32)
    return _aligned_malloc(size ? size : 1, pageSize());
#else
    void* p = nullptr;
    return posix_memalign(&p, pageSize(), size) == 0 ? p : nullptr;
#endif
}

void alignedFree(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

/// The program's name, for the status file.
const char* programName() {
#if defined(__APPLE__)
    return getprogname();
#elif defined(__GLIBC__)
    return program_invocation_short_name;
#elif defined(_WIN32)
    static char name[MAX_PATH] = "";
    if (!*name) {
        char path[MAX_PATH];
        DWORD n = GetModuleFileNameA(nullptr, path, MAX_PATH);
        const char* base = path;
        for (DWORD i = 0; i < n; ++i)
            if (path[i] == '\\' || path[i] == '/') base = path + i + 1;
        std::snprintf(name, sizeof name, "%s", n ? base : "program");
    }
    return name;
#else
    return "program";
#endif
}

// MARK: Status file for the menu bar monitor (same format as ssd2cuda's; see monitor/Monitor.mm)

char gStatusPath[1024];
char gIdleStatus[256];
char gPidLine[32];   // "\npid=N\n" of this process

#if defined(__APPLE__)
// The last snapshot, kept in two fixed buffers so that exit and signal handlers can write it again
// without allocating or locking. writeStatus fills the unused buffer, then publishes its index.
// A later key in the file replaces an earlier one, so the handlers append only the lines that change.
constexpr size_t kSnapshotBytes = 8192;
char gSnapshot[2][kSnapshotBytes];
std::atomic<int> gSnapshotLength[2];
std::atomic<int> gSnapshotIndex{-1};
std::mutex gSnapshotLock;
char gFinalTemp[1100];   // status path + ".PID.final": written, then renamed over the status file

void keepSnapshot(const std::string& text) {
    std::lock_guard<std::mutex> g(gSnapshotLock);
    int next = gSnapshotIndex.load() == 0 ? 1 : 0;
    size_t n = std::min(text.size(), kSnapshotBytes);
    std::memcpy(gSnapshot[next], text.data(), n);
    gSnapshotLength[next].store(int(n));
    gSnapshotIndex.store(next);
}

/// True if the status file was last written by this process. Uses only open/read/close.
bool statusIsOurs() {
    char current[kSnapshotBytes];
    int rfd = open(gStatusPath, O_RDONLY);
    if (rfd < 0) return true;
    ssize_t n = read(rfd, current, sizeof current);
    close(rfd);
    size_t m = std::strlen(gPidLine);
    for (ssize_t i = 0; n > 0 && i + ssize_t(m) <= n; ++i) {
        size_t k = 0;
        while (k < m && current[i + ssize_t(k)] == gPidLine[k]) ++k;
        if (k == m) return true;
    }
    return false;
}

/// Writes the last snapshot followed by `tail`, then renames it over the status file.
/// Async-signal-safe: only open, write, close, rename and plain loops.
void writeFinal(const char* tail) {
    if (!gStatusPath[0] || !statusIsOurs()) return;
    unlink(gFinalTemp);   // /tmp is shared: a new file of our own, never one (or a link) that somebody else put there
    int fd = open(gFinalTemp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return;
    bool ok = true;
    auto put = [&](const char* p, size_t n) {
        while (ok && n) { ssize_t k = write(fd, p, n); if (k <= 0) { ok = false; break; } p += k; n -= size_t(k); }
    };
    int i = gSnapshotIndex.load();
    if (i >= 0) put(gSnapshot[i], size_t(gSnapshotLength[i].load()));
    put(tail, std::strlen(tail));
    if (close(fd) != 0) ok = false;
    if (ok) rename(gFinalTemp, gStatusPath); else unlink(gFinalTemp);
}
#endif

void writeStatus(const char* state, const std::string& task) {
#if defined(__APPLE__)
    std::string text = "state=" + std::string(state) + "\ntask=" + task +
        "\nmode=cuda\nreason=.cu program via SSD2CUDA (s2cc)\npid=" + std::to_string(getpid()) +
        "\ntime=" + std::to_string(std::time(nullptr)) + "\n";
    text += s2c::disk::store().status() + s2c::resources::memory();
#if S2C_METAL
    if (st().device) text += "gpu_allocated=" + std::to_string(st().device->currentAllocatedSize()) +
        "\ngpu_working_set=" + std::to_string(st().device->recommendedMaxWorkingSetSize()) + "\n";
    else
#endif
        text += "gpu_allocated=n/a\ngpu_working_set=n/a\n";
    // "running" until the process ends. If the process disappears while this is still the last
    // line, the monitor reports an abnormal end (for example SIGKILL or a crash).
    text += "exit=running\n";
    keepSnapshot(text);
    s2c::resources::atomicWrite(gStatusPath, text);
#else
    std::string tmp = std::string(gStatusPath) + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "w")) {
        std::fprintf(f, "state=%s\ntask=%s\nmode=cuda\nreason=.cu program via SSD2CUDA (s2cc)\npid=%d\ntime=%ld\n",
                     state, task.c_str(), int(getpid()), long(std::time(nullptr)));
        std::fclose(f);
        std::rename(tmp.c_str(), gStatusPath);
    }
#endif
}

/// Marks the status idle, unless another SSD2CUDA program wrote the file after us (it is still running).
/// Async-signal-safe enough for onSignal: only open/read/write/close and a string search.
void writeIdle() {
#if defined(__APPLE__)
    // Keep the last snapshot and mark the end as normal. The monitor shows a dead writer as stale and
    // keeps its gauges. Runs after the waitAll handlers (atexit order), so queued work has finished.
    if (gSnapshotIndex.load() >= 0) writeFinal("exit=normal\n");
    return;
#endif
    char current[512];
    int rfd = open(gStatusPath, O_RDONLY);
    if (rfd >= 0) {
        ssize_t n = read(rfd, current, sizeof current - 1);
        close(rfd);
        current[n > 0 ? n : 0] = '\0';
        if (!std::strstr(current, gPidLine)) return;
    }
    int fd = open(gStatusPath, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        ssize_t ignored = write(fd, gIdleStatus, std::strlen(gIdleStatus));
        (void)ignored;
        close(fd);
    }
}

[[maybe_unused]] void onSignal(int sig) {
#if defined(__APPLE__)
    if (gSnapshotIndex.load() >= 0) writeFinal("exit=signal\n");
#else
    writeIdle();
#endif
    signal(sig, SIG_DFL);
    raise(sig);
}

#if defined(__APPLE__)
// Memory faults inside disk-backed allocations (SIGBUS, and SIGSEGV for completeness). There is no
// recovery: the handler leaves a short message and a final status, then lets the fault end the
// process as it would without the handler. Faults outside these allocations go to the previous handler.
struct sigaction gOldBus, gOldSegv;
const char kFaultMessage[] =
    "[ssd2cuda] memory access to disk-backed storage failed. The results of this run are not valid.\n"
    "[ssd2cuda] Check that the selected disk is still connected and working, then run the program again.\n";
const char kFaultTail[] =
    "exit=fault\ndisk_state=io-error\n"
    "disk_reason=memory access to disk-backed storage failed; results of this run are not valid\n";
const char kMaybeFaultTail[] =
    "exit=fault\ndisk_state=io-error\n"
    "disk_reason=memory fault while disk-backed storage was in use; results of this run are not valid\n";

void onMemoryFault(int sig, siginfo_t* info, void* context) {
    int where = s2c::disk::ranges::contains(info ? info->si_addr : nullptr);
    struct sigaction* old = sig == SIGBUS ? &gOldBus : &gOldSegv;
    if (where == 0) {   // not ours: hand the fault back unchanged
        sigaction(sig, old, nullptr);
        if (!(old->sa_flags & SA_SIGINFO) && old->sa_handler != SIG_DFL && old->sa_handler != SIG_IGN)
            old->sa_handler(sig);
        else if ((old->sa_flags & SA_SIGINFO) && old->sa_sigaction)
            old->sa_sigaction(sig, info, context);
        return;   // SIG_DFL: the faulting instruction runs again and ends the process
    }
    ssize_t ignored = write(2, kFaultMessage, sizeof kFaultMessage - 1);
    (void)ignored;
    writeFinal(where == 1 ? kFaultTail : kMaybeFaultTail);
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(sig, &dfl, nullptr);
}

void installFaultHandlers() {
    struct sigaction a{};
    a.sa_sigaction = onMemoryFault;
    a.sa_flags = SA_SIGINFO;
    sigemptyset(&a.sa_mask);
    sigaction(SIGBUS, &a, &gOldBus);
    sigaction(SIGSEGV, &a, &gOldSegv);
}
#endif

void initStatus() {
    const char* env = std::getenv("SSD2CUDA_STATUS");
#if defined(_WIN32)
    const char* temp = std::getenv("TEMP");
    std::string fallback = std::string(temp && *temp ? temp : ".") + "\\ssd2cuda.status";
#else
    std::string fallback = "/tmp/ssd2cuda.status";
#endif
    std::snprintf(gStatusPath, sizeof gStatusPath, "%s", env && *env ? env : fallback.c_str());
    std::snprintf(gIdleStatus, sizeof gIdleStatus, "state=idle\npid=%d\n", int(getpid()));
    std::snprintf(gPidLine, sizeof gPidLine, "\npid=%d\n", int(getpid()));
#if defined(__APPLE__)
    std::snprintf(gFinalTemp, sizeof gFinalTemp, "%s.%d.final", gStatusPath, int(getpid()));
    // Only programs that use disk-backed storage get the fault handlers.
    if (const char* disk = std::getenv("SSD2CUDA_DISK"); disk && *disk) installFaultHandlers();
#endif
    std::atexit(writeIdle);
    signal(SIGINT, onSignal);
    signal(SIGTERM, onSignal);
#ifdef SIGHUP   // not on Windows
    signal(SIGHUP, onSignal);
#endif
}

// MARK: Device

/// S2C_LOOP_LIMIT=N in the environment changes how often a loop in device code may run per GPU thread
/// before it is stopped (0 = practically no limit; see s2cc's kMetalPrelude). Prefixed to the Metal source.
[[maybe_unused]] const std::string& loopLimitDefine() {
    static const std::string define = [] {
        std::string cas;   // w25lim: S2C_CAS_LIMIT=N, the tries of a 64-bit atomicCAS for its turn (0 = practically no limit)
        if (const char* c = std::getenv("S2C_CAS_LIMIT"); c && *c) {
            unsigned long long n = std::strtoull(c, nullptr, 10);
            const std::string m = std::to_string(n == 0 || n > 0xFFFFFFFFull ? 0xFFFFFFFFull : n) + "u\n";
            cas = "#define S2C_CLIMIT " + m + "#define S2C_DLIMIT " + m;   // w26: also atomicAdd on doubles
        }
        const char* e = std::getenv("S2C_LOOP_LIMIT");
        if (!e || !*e) return cas;
        unsigned long long n = std::strtoull(e, nullptr, 10);
        // A limit asked for applies to every loop, also to those that always end (S2C_GUARD_ALL in s2cc's prelude).
        const std::string all = n == 0 ? "" : "#define S2C_LOOP_LIMIT_ALL 1\n";
        if (n == 0 || n > 0xFFFFFFFFull) n = 0xFFFFFFFFull;
        return "#define S2C_LOOP_LIMIT " + std::to_string(n) + "u\n" + all + cas;
    }();
    return define;
}

#if S2C_METAL
// w17e: with `why`, a failure is told to the caller (who runs the CPU version) instead of being the program's error.
MTL::Library* compileLibrary(const std::string& source, const char* what, std::string* why = nullptr) {
    NS::Error* err = nullptr;
    // CUDA keeps IEEE float behaviour unless --use_fast_math is asked for; Metal's default is fast math, which
    // made NaN != NaN false, flushed denormals, lost -0, reassociated sums and rounded 1/x differently, all silently
    // (cuda/tests fastmath probe). SSD2CUDA_FAST_MATH=1 keeps Metal's fast math for those who want the speed.
    MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
    const char* fm = std::getenv("SSD2CUDA_FAST_MATH");
    opts->setFastMathEnabled(fm && std::strcmp(fm, "1") == 0);
    MTL::Library* lib = st().device->newLibrary(nsstr(source.c_str()), opts, &err);
    opts->release();
    if (!lib && why) {
        const std::string all = err ? err->localizedDescription()->utf8String() : "unknown error";
        const size_t at = all.find("error: ");   // the first error; warnings come before it
        *why = "its Metal code did not compile: " + (at == std::string::npos ? all.substr(0, 200) : all.substr(at + 7, all.find('\n', at) - at - 7));
    } else if (!lib)
        fail(cudaErrorInitializationError, "the kernels translated from %s failed to compile for Metal:\n%s",
             what, err ? err->localizedDescription()->utf8String() : "unknown error");
    return lib;
}
#endif

void waitAll();

bool ensureDevice() {
    State& s = st();
    if (s.device) return true;
    if (s2c::cpu::active()) {   // kernels run on the CPU (s2c_cpu.cpp); no Metal at all
        if (!s.initTried) {
            s.initTried = true;
            if (!s.processHooks) {
                initStatus();
                std::atexit(waitAll);   // let queued kernels finish (and print) before the program ends
                s.processHooks = true;
            }
        }
        return true;
    }
#if !S2C_METAL
    return false;   // not reached: without Metal, CPU mode is always active
#else
    if (s.initTried) return false;
    s.initTried = true;

    s.device = s2c::chooseGPU();   // SSD2CUDA_GPU picks one on Macs with several GPUs
    if (!s.device) {
        fail(cudaErrorNoDevice, "no Metal GPU found");
        return false;
    }
    // For the records of a test: which GPU this program really opened.
    if (std::getenv("SSD2CUDA_REPORT_DEVICE")) std::fprintf(stderr, "[ssd2cuda] device: %s\n", s.device->name()->utf8String());
    s.queue = s.device->newCommandQueue();
    if (!s.processHooks) {
        initStatus();
        std::atexit(waitAll);   // print the output of kernels the program never waited for
        s.processHooks = true;
    }

    // __device__ variables were allocated during static initialization, when Metal could not be used yet
    // (metal-cpp sets itself up in static initializers too, in an unspecified order). Wrap them now.
    for (auto [p, len] : s.pendingGlobals)
        if (MTL::Buffer* b = s.device->newBuffer(p, len, MTL::ResourceStorageModeShared, nullptr))
            s.buffers[reinterpret_cast<uintptr_t>(p)] = {b, len};
    s.pendingGlobals.clear();

    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    for (State::Unit& u : s.units) u.library = compileLibrary(loopLimitDefine() + u.source, u.cuFile);
    pool->release();
    return true;
#endif
}

#if S2C_METAL
MTL::Buffer* registerBuffer(MTL::Buffer* b, size_t size) {
    st().buffers[reinterpret_cast<uintptr_t>(b->contents())] = {b, size};
    return b;
}
#endif

/// Finds the Metal buffer that contains `p`; returns false if `p` is not GPU-visible memory.
[[maybe_unused]] bool findBuffer(const void* p, MTL::Buffer** buf, size_t* offset) {
    auto& buffers = st().buffers;
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    auto it = buffers.upper_bound(a);
    if (it == buffers.begin()) return false;
    --it;
    if (a >= it->first + it->second.second) return false;
    *buf = it->second.first;
    *offset = a - it->first;
    return true;
}

#if defined(__APPLE__)   // memory shared between processes: s2c_share.inc
bool shareRelease(uintptr_t base, size_t size);
bool shareFreeImported(void* p);
bool shareKnows(uintptr_t p);
void shareReset();
#endif

bool releaseBuffer(void* p) {
    if (!st().deviceOf.empty()) st().deviceOf.erase(reinterpret_cast<uintptr_t>(p));   // w31gy
#if defined(__APPLE__)
    if (s2c::disk::store().owns(p)) {
        auto it = st().buffers.find(reinterpret_cast<uintptr_t>(p));
#if S2C_METAL
        if (it != st().buffers.end()) it->second.first->release();
#endif
        if (it != st().buffers.end()) st().buffers.erase(it);
        s2c::disk::store().release(p);
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return true;
    }
#endif
    if (auto c = st().cpuAllocs.find(reinterpret_cast<uintptr_t>(p)); c != st().cpuAllocs.end()) {
#if defined(__APPLE__)
        const bool ordinary = shareRelease(c->first, c->second);
#else
        const bool ordinary = true;
#endif
        st().cpuAllocs.erase(c);
        if (ordinary) alignedFree(p);
        return true;
    }
#if defined(__APPLE__)
    if (shareFreeImported(p)) return true;
#endif
    auto& buffers = st().buffers;
    auto it = buffers.find(reinterpret_cast<uintptr_t>(p));
    if (it == buffers.end()) return false;
#if S2C_METAL
    it->second.first->release();
#endif
    buffers.erase(it);
    return true;
}

size_t cpuMemoryBytes() {
#if defined(__APPLE__)
    uint64_t bytes = 0;
    size_t len = sizeof bytes;
    if (sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) != 0) bytes = 4ull << 30;
    return size_t(bytes);
#elif defined(_WIN32)
    MEMORYSTATUSEX m;
    m.dwLength = sizeof m;
    return GlobalMemoryStatusEx(&m) ? size_t(m.ullTotalPhys) : size_t(4) << 30;
#else
    long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? size_t(pages) * size_t(page) : size_t(4) << 30;
#endif
}

// CPU mode: launches finish on the CPU runner's threads, which signal here (s2c::cpu::finished).
std::mutex gCpuMutex;
std::condition_variable gCpuDone;

double nowSeconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct PendingConfig {
    bool set = false;
    dim3 grid, block;
    size_t sharedMem = 0;
    bool cooperative = false;   // cudaLaunchCooperativeKernel
    cudaStream_t stream = nullptr;
};
thread_local PendingConfig gConfig;

// Stream capture (CUDA Graphs, at the end of this file): when `stream` is capturing, records `run` as the
// next node of its graph and returns true.
using NodeRun = std::function<cudaError_t(cudaStream_t)>;
bool captured(cudaStream_t stream, cudaGraphNodeType type, NodeRun run);
/// Ends a capture with cudaErrorStreamCaptureUnsupported (something that cannot be recorded); false when
/// the stream is not capturing.
bool captureUnsupported(cudaStream_t stream, const char* what);
void resetCaptures();
bool captureMark(cudaStream_t stream, void** graph, void** node);   // w14
cudaError_t captureJoin(cudaStream_t stream, void* graph, void* node);   // w14

void retire(uint64_t upTo);
void enqueue(Pending&& p);
void flushHeld();

// w31gy (s2cc -devices=N): the devices' queues run side by side, so work does not finish in the order it was queued. These wait
// without holding State::lock: another host thread may have to launch the kernel that this one's kernel waits for.
void waitDone(const std::shared_ptr<Completion>& c) {
    std::unique_lock<std::mutex> l(gCpuMutex);
    gCpuDone.wait(l, [&] { return c->doneAt != 0; });
}
void sweepDone() {
    State& s = st();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    for (auto it = s.pending.begin(); it != s.pending.end();) it = it->done->doneAt != 0 ? s.pending.erase(it) : it + 1;
}
/// Waits for the work queued so far on `device` (-1: on all of them).
void waitDevice(int device, uint64_t upTo = UINT64_MAX) {
    std::vector<std::shared_ptr<Completion>> todo;
    {
        std::lock_guard<std::recursive_mutex> g(st().lock);
        for (const Pending& p : st().pending)
            if ((device < 0 || p.device == device) && p.seq <= upTo) todo.push_back(p.done);
    }
    for (const auto& c : todo) waitDone(c);
    sweepDone();
}
bool deviceIdle(int device) {
    sweepDone();
    std::lock_guard<std::recursive_mutex> g(st().lock);
    for (const Pending& p : st().pending) if (p.device == device) return false;
    return true;
}
void tagDevice(void* p, int device) {   // `p`: the start of new device memory
    if (deviceTotal() == 1 || !p) return;
    std::lock_guard<std::recursive_mutex> g(st().lock);
    if (device) st().deviceOf[reinterpret_cast<uintptr_t>(p)] = device;
    else st().deviceOf.erase(reinterpret_cast<uintptr_t>(p));
}

/// Waits for all queued GPU work and finishes it.
void waitAll() { retire(UINT64_MAX); }

/// Finishes the work that has already completed; true if nothing is left running.
bool gpuIdle() {
    retire(0);
    std::lock_guard<std::recursive_mutex> g(st().lock);
    return st().pending.empty();
}

/// The Metal buffer holding all of [p, p + n), if there is one.
[[maybe_unused]] bool bufferRange(const void* p, size_t n, MTL::Buffer** buf, size_t* offset) {
    auto& buffers = st().buffers;
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    auto it = buffers.upper_bound(a);
    if (it == buffers.begin()) return false;
    --it;
    if (a + n > it->first + it->second.second) return false;
    *buf = it->second.first;
    *offset = a - it->first;
    return true;
}

/// CPU mode: queues a copy (src != nullptr) or fill behind the queued launches. False in GPU mode.
bool cpuCopyAsync(void* dst, const void* src, int value, size_t n, int device) {
    if (!s2c::cpu::active()) return false;
    struct Copy { void* dst; const void* src; int value; size_t n; };
    s2c::cpu::runInQueue(src ? "cudaMemcpyAsync" : "cudaMemsetAsync", [](void* p) {
        Copy* c = static_cast<Copy*>(p);
        if (c->src) std::memmove(c->dst, c->src, c->n);
        else std::memset(c->dst, c->value, c->n);
    }, new Copy{dst, src, value, n}, [](void* p) { delete static_cast<Copy*>(p); }, device);
    return true;
}

/// Queues a copy (src != nullptr) or fill behind the pending GPU work. False if Metal can't do it
/// (memory outside Metal buffers, or offsets/sizes that are not multiples of 4 as macOS requires).
bool enqueueBlit(void* dst, const void* src, int value, size_t n) {
#if !S2C_METAL
    (void)dst, (void)src, (void)value, (void)n;
    return false;
#else
    MTL::Buffer *db, *sb = nullptr;
    size_t doff, soff = 0;
    if (!bufferRange(dst, n, &db, &doff) || (src && !bufferRange(src, n, &sb, &soff))) return false;
    if ((doff | soff | n) % 4 || (sb == db && soff < doff + n && doff < soff + n)) return false;
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    MTL::CommandBuffer* cb = st().queue->commandBuffer();
    MTL::BlitCommandEncoder* enc = cb->blitCommandEncoder();
    if (src) enc->copyFromBuffer(sb, soff, db, doff, n);
    else enc->fillBuffer(db, NS::Range(doff, n), uint8_t(value));
    enc->endEncoding();
    enqueue({0, cb->retain(), nullptr, src ? "cudaMemcpyAsync" : "cudaMemsetAsync"});
    pool->release();
    return true;
#endif
}

}  // namespace

/// Recorded with GPU work pending, an event completes when that work does (`done`, up to `seq`).
struct S2CEvent {
    double t = 0;
    uint64_t seq = 0;
    std::shared_ptr<Completion> done;
    void* capGraph = nullptr;   // w14: recorded in a stream capture: its graph and the node it follows
    void* capNode = nullptr;
    std::shared_ptr<struct S2CSharedEvent> shared;   // cudaEventInterprocess (CPU mode): s2c_share.inc
    int device = 0;   // w31gy: the one it was made on
};
struct S2CStream { int device = 0; };   // w31gy: the one it was made on

namespace s2c {
thread_local int deviceNow = 0;
Devices::Devices(int n) {
    int& total = deviceTotal();
    if (total != 1 && total != n) {
        std::fprintf(stderr, "[ssd2cuda] parts of this program were built with different -devices= values (%d and %d)\n", total, n);
        std::abort();
    }
    total = n;
}
}
/// w31gy: the device a stream belongs to (no stream: the current device's).
static int streamDevice(cudaStream_t stream) {
    return deviceTotal() == 1 ? 0 : stream ? stream->device : ::s2c::deviceNow;
}
/// w31gy: waits for the work before this point in the stream (with one device: for everything, as streams share one queue).
static void waitStream(cudaStream_t stream) {
    if (deviceTotal() == 1) waitAll();
    else waitDevice(streamDevice(stream));
}
static cudaError_t noDevice(const char* what, int device) {
    if (deviceTotal() == 1) return fail(cudaErrorInvalidDevice, "%s: only device 0 exists", what);
    return fail(cudaErrorInvalidDevice, "%s: no device %d (this program was built with -devices=%d)", what, device, deviceTotal());
}
static bool isDevice(int device) { return device >= 0 && device < deviceTotal(); }


// CUDA API calls from device code. A kernel's CPU version calls the host functions
// below directly, from a worker thread while its grid runs. Their locks and waits (State::lock, waitAll) can belong to
// a host thread that waits for that very grid, so such a call could never return. Every cudaError_t function here
// first checks s2c::cpu::t (set only inside a CPU kernel): cudaMalloc and cudaFree use a heap of their own (CUDA's
// device heap: memory from device-side cudaMalloc is freed by device-side cudaFree, and is not the host's), the error
// queries answer as on the host, and every other call fails at once with cudaErrorNotSupported, without waiting.
namespace {
std::atomic<size_t> cpuHeapLimit{8u << 20};
std::mutex& deviceHeapLock() { static std::mutex* m = new std::mutex; return *m; }
std::unordered_map<uintptr_t, size_t>& deviceHeap() { static auto* h = new std::unordered_map<uintptr_t, size_t>; return *h; }
size_t& deviceHeapBytes() { static size_t bytes = 0; return bytes; }  // guarded by deviceHeapLock
bool& deviceHeapUsed() { static bool used = false; return used; }  // guarded by deviceHeapLock
cudaError_t deviceHeapMalloc(void** devPtr, size_t size) {
    if (!devPtr) return fail(cudaErrorInvalidValue, "cudaMalloc (device code): devPtr is null");
    *devPtr = nullptr;
    std::lock_guard<std::mutex> l(deviceHeapLock());
    deviceHeapUsed() = true;
    if (size == 0) return cudaSuccess;
    const size_t limit = cpuHeapLimit.load();
    if (size > limit || deviceHeapBytes() > limit - size)
        return fail(cudaErrorMemoryAllocation, "cudaMalloc (device code): %zu bytes exceed the %zu-byte device heap limit", size, limit);
    void* p = alignedAlloc(size);
    if (!p) return fail(cudaErrorMemoryAllocation, "cudaMalloc (device code): could not allocate %zu bytes", size);
    deviceHeap()[reinterpret_cast<uintptr_t>(p)] = size;
    deviceHeapBytes() += size;
    *devPtr = p;
    return cudaSuccess;
}
cudaError_t deviceHeapFree(void* devPtr) {
    if (!devPtr) return cudaSuccess;
    {
        std::lock_guard<std::mutex> l(deviceHeapLock());
        deviceHeapUsed() = true;
        auto it = deviceHeap().find(reinterpret_cast<uintptr_t>(devPtr));
        if (it == deviceHeap().end())
            return fail(cudaErrorInvalidDevicePointer, "cudaFree (device code): only memory from cudaMalloc in device code can be freed there");
        deviceHeapBytes() -= it->second;
        deviceHeap().erase(it);
    }
    alignedFree(devPtr);
    return cudaSuccess;
}
void resetDeviceHeap() {
    // waitAll() has finished every CPU kernel before reset reaches this point.
    // Device-side allocations belong to the context, even if a kernel did not free them.
    std::lock_guard<std::mutex> l(deviceHeapLock());
    for (const auto& entry : deviceHeap())
        alignedFree(reinterpret_cast<void*>(entry.first));
    deviceHeap().clear();
    deviceHeapBytes() = 0;
    deviceHeapUsed() = false;
}
cudaError_t deviceSideRefusal(const char* api) {
    return fail(cudaErrorNotSupported, "%s from device code is not supported in CPU mode (it would wait for the kernel "
                "that calls it)", api);
}
}  // namespace

// MARK: - Memory

cudaError_t cudaMalloc(void** devPtr, size_t size) { if (::s2c::cpu::t) { return deviceHeapMalloc(devPtr, size); }   /* called from a kernel running on the CPU */
    if (!devPtr) return fail(cudaErrorInvalidValue, "cudaMalloc: devPtr is null");
    *devPtr = nullptr;
    if (size == 0) return cudaSuccess;
    if (!ensureDevice()) return cudaErrorNoDevice;
#if defined(__APPLE__)
    std::lock_guard<std::recursive_mutex> diskGuard(st().lock);
    auto& disk = s2c::disk::store();
    if (!disk.check()) {
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return fail(cudaErrorMemoryAllocation, "cudaMalloc: %s", disk.error_.c_str());
    }
    if (disk.enabledFor(size)) {
        uint64_t limit = 0;
        std::function<bool(void*, uint64_t)> wrap;
#if S2C_METAL
        if (st().device) {
            limit = largestBuffer(st().device);
            wrap = [&](void* pointer, uint64_t length) {
                MTL::Buffer* b = st().device->newBuffer(pointer, size_t(length), MTL::ResourceStorageModeShared, nullptr);
                if (!b) return false;
                registerBuffer(b, size); return true;
            };
        }
#endif
        bool ok = disk.allocate(size, limit, *devPtr, wrap);
        writeStatus(st().device ? "gpu" : "cpu", programName());
        if (!ok) return fail(cudaErrorMemoryAllocation, "cudaMalloc: %s", disk.error_.c_str());
        tagDevice(*devPtr, ::s2c::deviceNow);
        return cudaSuccess;
    }
#endif
    if (!st().device) {   // CPU mode: ordinary page-aligned memory
        const size_t page = pageSize();   // whole pages of its own, so that they can be shared (s2c_share.inc)
        if (size > SIZE_MAX - page || !(*devPtr = alignedAlloc((size + page - 1) / page * page))) {
            return fail(cudaErrorMemoryAllocation, "cudaMalloc: could not allocate %zu bytes", size);
        }
        std::lock_guard<std::recursive_mutex> g(st().lock);
        st().cpuAllocs[reinterpret_cast<uintptr_t>(*devPtr)] = size;
        tagDevice(*devPtr, ::s2c::deviceNow);
        return cudaSuccess;
    }
#if S2C_METAL
    MTL::Buffer* b = st().device->newBuffer(size, MTL::ResourceStorageModeShared);
    if (!b) return fail(cudaErrorMemoryAllocation, "cudaMalloc: could not allocate %zu bytes", size);
    *devPtr = registerBuffer(b, size)->contents();
#endif
    return cudaSuccess;
}

cudaError_t cudaMallocManaged(void** devPtr, size_t size, unsigned int) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMallocManaged"); }   /* called from a kernel running on the CPU */ return cudaMalloc(devPtr, size); }

namespace s2c {   // w14: graph memory, kept until the program ends (see s2c_graph.h)
static std::set<void*>& graphMemPtrs() { static std::set<void*> p; return p; }
static std::mutex& graphMemLock() { static std::mutex m; return m; }
void graphMemKeep(void* p) { std::lock_guard<std::mutex> g(graphMemLock()); graphMemPtrs().insert(p); }
bool graphMemKept(void* p) { std::lock_guard<std::mutex> g(graphMemLock()); return graphMemPtrs().count(p) > 0; }
}
cudaError_t cudaFree(void* devPtr) { if (::s2c::cpu::t) { return deviceHeapFree(devPtr); }   /* called from a kernel running on the CPU */
    if (!devPtr) return cudaSuccess;
    if (::s2c::graphMemKept(devPtr)) return cudaSuccess;   // w14: graph memory stays (a later launch of the graph uses it again)
    waitAll();   // the GPU may still be using it
    std::lock_guard<std::recursive_mutex> g(st().lock);
    if (st().registeredHost.count(reinterpret_cast<uintptr_t>(devPtr)))
        return fail(cudaErrorInvalidDevicePointer, "cudaFree: registered host memory must be unregistered by its caller");
    if (!releaseBuffer(devPtr)) return fail(cudaErrorInvalidDevicePointer, "cudaFree: pointer was not returned by cudaMalloc");
    st().hostAllocs.erase(reinterpret_cast<uintptr_t>(devPtr));
    return cudaSuccess;
}

// Host allocations are Metal buffers too, so "mapped" host memory is directly usable by kernels.
cudaError_t cudaMallocHost(void** ptr, size_t size) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMallocHost"); }   /* called from a kernel running on the CPU */
    cudaError_t e = cudaMalloc(ptr, size);
    if (e == cudaSuccess && ptr && *ptr) {
        std::lock_guard<std::recursive_mutex> g(st().lock);
        st().hostAllocs.insert(reinterpret_cast<uintptr_t>(*ptr));
    }
    return e;
}
cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaHostAlloc"); }   /* called from a kernel running on the CPU */ return cudaMallocHost(ptr, size); }

cudaError_t cudaFreeHost(void* ptr) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaFreeHost"); }   /* called from a kernel running on the CPU */
    if (!ptr) return cudaSuccess;
    waitAll();
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = st().hostAllocs.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == st().hostAllocs.end())
        return fail(cudaErrorInvalidValue, "cudaFreeHost: pointer was not returned by cudaMallocHost/cudaHostAlloc");
    if (!releaseBuffer(ptr))
        return fail(cudaErrorInvalidValue, "cudaFreeHost: tracked host allocation is unavailable");
    st().hostAllocs.erase(it);
    return cudaSuccess;
}

// w15: what a pointer points to (host memory from cudaMallocHost or cudaHostRegister, device memory, or neither)
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* a, const void* ptr) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaPointerGetAttributes"); }
    if (!a) return fail(cudaErrorInvalidValue, "cudaPointerGetAttributes: attributes is null");
    std::lock_guard<std::recursive_mutex> g(st().lock);
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    *a = cudaPointerAttributes{cudaMemoryTypeUnregistered, -1, nullptr, nullptr, -1};
    auto inside = [p](const auto& m) -> uintptr_t {   // the base of the allocation holding p, or 0
        auto it = m.upper_bound(p);
        if (it == m.begin()) return 0;
        --it;
        const size_t n = [](const auto& v) -> size_t {
            if constexpr (std::is_same_v<std::decay_t<decltype(v)>, size_t>) return v; else return v.second;
        }(it->second);
        return p < it->first + (n ? n : 1) ? it->first : 0;
    };
    uintptr_t base = inside(st().buffers);
    if (!base) base = inside(st().cpuAllocs);
    if (base && st().hostAllocs.count(base)) a->type = cudaMemoryTypeHost;
    else if (base) a->type = cudaMemoryTypeDevice;
    else if (st().registeredHost.count(p)) a->type = cudaMemoryTypeHost;
#if defined(__APPLE__)
    else if (shareKnows(p)) a->type = cudaMemoryTypeDevice;
#endif
    if (a->type != cudaMemoryTypeUnregistered) {
        const auto owner = st().deviceOf.find(base ? base : p);   // w31gy
        a->device = owner == st().deviceOf.end() ? 0 : owner->second;
        a->devicePointer = const_cast<void*>(ptr);
        a->hostPointer = const_cast<void*>(ptr);   // one address space: the GPU's memory is the host's
    }
    return cudaSuccess;
}

cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaHostRegister"); }   /* called from a kernel running on the CPU */
    if (!ptr || !size) return fail(cudaErrorInvalidValue, "cudaHostRegister: null pointer or zero size");
    if (!ensureDevice()) return cudaErrorNoDevice;
    std::lock_guard<std::recursive_mutex> g(st().lock);
    uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
    if (st().registeredHost.count(key) || st().cpuAllocs.count(key) || st().buffers.count(key))
        return fail(cudaErrorInvalidValue, "cudaHostRegister: pointer is already tracked by the runtime");
#if defined(__APPLE__)
    if (s2c::disk::store().owns(ptr)) return fail(cudaErrorInvalidValue, "cudaHostRegister: scratch allocation is already owned by the runtime");
#endif
    if (!st().device) { st().registeredHost.insert(key); return cudaSuccess; }   // CPU mode: any memory works
#if S2C_METAL
    size_t page = pageSize();
    if (reinterpret_cast<uintptr_t>(ptr) % page || size % page)
        return fail(cudaErrorInvalidValue, "cudaHostRegister: memory must be page-aligned (%zu bytes) for Metal", page);
    MTL::Buffer* b = st().device->newBuffer(ptr, size, MTL::ResourceStorageModeShared, nullptr);
    if (!b) return fail(cudaErrorMemoryAllocation, "cudaHostRegister: Metal could not wrap this memory");
    registerBuffer(b, size);
#endif
    st().registeredHost.insert(key);
    return cudaSuccess;
}

cudaError_t cudaHostUnregister(void* ptr) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaHostUnregister"); }   /* called from a kernel running on the CPU */
#if defined(__APPLE__)
    if (s2c::disk::store().owns(ptr)) return fail(cudaErrorInvalidValue, "cudaHostUnregister: scratch allocation must be released with cudaFree");
#endif
    waitAll();
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = st().registeredHost.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == st().registeredHost.end())
        return fail(cudaErrorInvalidValue, "cudaHostUnregister: memory was not registered");
    if (st().device && !releaseBuffer(ptr))
        return fail(cudaErrorInvalidValue, "cudaHostUnregister: registered buffer is unavailable");
    st().registeredHost.erase(it);
    return cudaSuccess;
}

cudaError_t cudaHostGetDevicePointer(void** devPtr, void* hostPtr, unsigned int flags) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaHostGetDevicePointer"); }   /* called from a kernel running on the CPU */
    if (!devPtr) return fail(cudaErrorInvalidValue, "cudaHostGetDevicePointer: devPtr is null");
    *devPtr = nullptr;
    if (!hostPtr || flags != 0)
        return fail(cudaErrorInvalidValue, "cudaHostGetDevicePointer: hostPtr is null or flags are nonzero");
    std::lock_guard<std::recursive_mutex> guard(st().lock);
    uintptr_t key = reinterpret_cast<uintptr_t>(hostPtr);
    if (!st().hostAllocs.count(key) && !st().registeredHost.count(key))
        return fail(cudaErrorInvalidValue, "cudaHostGetDevicePointer: memory was not allocated or registered as mapped host memory");
    *devPtr = hostPtr;   // CPU and GPU share the registered buffer's address
    return cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t* freeBytes, size_t* totalBytes) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemGetInfo"); }   /* called from a kernel running on the CPU */
    if (!ensureDevice()) return cudaErrorNoDevice;
    if (!st().device) {   // CPU mode: the computer's memory (nominally half of it free)
        size_t total = cpuMemoryBytes();
        if (totalBytes) *totalBytes = total;
        if (freeBytes) *freeBytes = total / 2;
        return cudaSuccess;
    }
#if S2C_METAL
    size_t total = st().device->recommendedMaxWorkingSetSize(), used = st().device->currentAllocatedSize();
    if (totalBytes) *totalBytes = total;
    if (freeBytes) *freeBytes = used < total ? total - used : 0;
#endif
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemcpy"); }   /* called from a kernel running on the CPU */
    if (count == 0) return cudaSuccess;
#if defined(__APPLE__)
    if (!s2c::disk::store().check()) {
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return fail(cudaErrorLaunchFailure, "memory operation: %s", s2c::disk::store().error_.c_str());
    }
#endif
    if (!dst || !src) return fail(cudaErrorInvalidValue, "cudaMemcpy: null pointer");
    waitAll();
#if defined(__APPLE__)
    // waitAll may have just found a GPU error while disk-backed storage was live. Results from that
    // work are not valid, so the copy is refused instead of returning them as if nothing happened.
    if (!s2c::disk::store().check()) {
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return fail(cudaErrorLaunchFailure, "memory operation: %s", s2c::disk::store().error_.c_str());
    }
#endif
    std::memmove(dst, src, count);   // CPU and GPU share memory
    return cudaSuccess;
}

// Async copies keep their place in the queue: with GPU work pending they become Metal blits, so the
// host doesn't wait (a kernel may be waiting for the host). With nothing pending, the CPU copies.
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemcpyAsync"); }   /* called from a kernel running on the CPU */
    if (captured(stream, cudaGraphNodeTypeMemcpy, [=](cudaStream_t s) { return cudaMemcpyAsync(dst, src, count, kind, s); }))
        return cudaSuccess;
    if (count == 0) return cudaSuccess;
#if defined(__APPLE__)
    if (!s2c::disk::store().check()) {
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return fail(cudaErrorLaunchFailure, "memory operation: %s", s2c::disk::store().error_.c_str());
    }
#endif
    if (!dst || !src) return fail(cudaErrorInvalidValue, "cudaMemcpyAsync: null pointer");
    {
        std::lock_guard<std::recursive_mutex> g(st().lock);
        if (!gpuIdle() && (cpuCopyAsync(dst, src, 0, count, streamDevice(stream)) || enqueueBlit(dst, src, 0, count))) return cudaSuccess;
    }
    return cudaMemcpy(dst, src, count, kind);
}

cudaError_t cudaMemset(void* devPtr, int value, size_t count) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemset"); }   /* called from a kernel running on the CPU */
    if (count == 0) return cudaSuccess;
#if defined(__APPLE__)
    if (!s2c::disk::store().check()) {
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return fail(cudaErrorLaunchFailure, "memory operation: %s", s2c::disk::store().error_.c_str());
    }
#endif
    if (!devPtr) return fail(cudaErrorInvalidValue, "cudaMemset: null pointer");
    waitAll();
#if defined(__APPLE__)
    if (!s2c::disk::store().check()) {   // as in cudaMemcpy: an error found while waiting stops the fill
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return fail(cudaErrorLaunchFailure, "memory operation: %s", s2c::disk::store().error_.c_str());
    }
#endif
    std::memset(devPtr, value, count);
    return cudaSuccess;
}

cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemsetAsync"); }   /* called from a kernel running on the CPU */
    if (captured(stream, cudaGraphNodeTypeMemset, [=](cudaStream_t s) { return cudaMemsetAsync(devPtr, value, count, s); }))
        return cudaSuccess;
    if (count == 0) return cudaSuccess;
#if defined(__APPLE__)
    if (!s2c::disk::store().check()) {
        writeStatus(st().device ? "gpu" : "cpu", programName());
        return fail(cudaErrorLaunchFailure, "memory operation: %s", s2c::disk::store().error_.c_str());
    }
#endif
    if (!devPtr) return fail(cudaErrorInvalidValue, "cudaMemsetAsync: null pointer");
    {
        std::lock_guard<std::recursive_mutex> g(st().lock);
        if (!gpuIdle() && (cpuCopyAsync(devPtr, nullptr, value, count, streamDevice(stream)) || enqueueBlit(devPtr, nullptr, value, count))) return cudaSuccess;
    }
    return cudaMemset(devPtr, value, count);
}

// MARK: - Device and errors

static std::atomic<unsigned int> deviceFlags{0};   // as given to cudaSetDeviceFlags (/300)
static std::atomic<uint64_t> memPoolReleaseThreshold{0};
static std::atomic<uint64_t> memPoolThresholds[::s2c::kMaxDevices];   // w31gy: devices 1 and up

/// w31gy: cudaDeviceReset with several devices: only the current one's memory, variables and peers (State::lock is held).
static cudaError_t resetOneDevice(int device) {
    State& s = st();
    auto mine = [&](uintptr_t p) { const auto it = s.deviceOf.find(p); return (it == s.deviceOf.end() ? 0 : it->second) == device; };
    std::vector<uintptr_t> gone;
    for (const auto& [p, size] : s.cpuAllocs) if (mine(p)) gone.push_back(p);
#if defined(__APPLE__)
    for (void* p : s2c::disk::store().livePointers()) if (mine(reinterpret_cast<uintptr_t>(p))) gone.push_back(reinterpret_cast<uintptr_t>(p));
#endif
    for (uintptr_t p : gone) { s.hostAllocs.erase(p); releaseBuffer(reinterpret_cast<void*>(p)); }
    for (const State::Global& g : s.globals) {
        if (g.copies == 1) continue;   // a __managed__ variable belongs to all of them
        const size_t stride = g.length / size_t(g.copies);
        char* copy = static_cast<char*>(g.ptr) + stride * size_t(device);
        std::memset(copy, 0, stride);
        if (!g.initial.empty()) std::memcpy(copy, g.initial.data(), g.initial.size());
    }
    for (auto it = s.peers.begin(); it != s.peers.end();) it = it->first == device || it->second == device ? s.peers.erase(it) : std::next(it);
    (device ? memPoolThresholds[device] : memPoolReleaseThreshold).store(0);
    s.sticky = s.lastError = cudaSuccess;
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceSynchronize"); }   /* called from a kernel running on the CPU */
    waitStream(nullptr);
    return st().sticky;
}
cudaError_t cudaThreadSynchronize() { if (::s2c::cpu::t) { return deviceSideRefusal("cudaThreadSynchronize"); }   /* called from a kernel running on the CPU */ return cudaDeviceSynchronize(); }
cudaError_t cudaDeviceReset() { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceReset"); }   /* called from a kernel running on the CPU */
    waitAll();
    State& s = st();
    std::lock_guard<std::recursive_mutex> guard(s.lock);
    if (deviceTotal() > 1) return resetOneDevice(::s2c::deviceNow);   // w31gy
    resetCaptures();
#if S2C_METAL
    for (auto& [name, pipeline] : s.pipelines) pipeline->release();
    s.pipelines.clear();
    for (State::Unit& unit : s.units) {
        if (unit.library) unit.library->release();
        unit.library = nullptr;
    }
#endif
    while (!s.buffers.empty()) {
        void* p = reinterpret_cast<void*>(s.buffers.begin()->first);
        releaseBuffer(p);
    }
    while (!s.cpuAllocs.empty()) {
        void* p = reinterpret_cast<void*>(s.cpuAllocs.begin()->first);
        releaseBuffer(p);
    }
    resetDeviceHeap();
#if defined(__APPLE__)
    shareReset();
    for (void* p : s2c::disk::store().livePointers()) releaseBuffer(p);
#endif
    s.hostAllocs.clear();
    s.registeredHost.clear();
    s.pendingGlobals.clear();
    for (const State::Global& global : s.globals) {
        std::memset(global.ptr, 0, global.length);
        if (!global.initial.empty()) std::memcpy(global.ptr, global.initial.data(), global.initial.size());
        s.pendingGlobals.push_back({global.ptr, global.length});
    }
#if S2C_METAL
    if (s.queue) s.queue->release();
    if (s.device) s.device->release();
#endif
    s.queue = nullptr;
    s.device = nullptr;
    s.initTried = false;
    s.lastKernel.clear();
    ++s.generation;
    s.sticky = s.lastError = cudaSuccess;
    cpuHeapLimit.store(8u << 20);
    deviceFlags.store(0);
    memPoolReleaseThreshold.store(0);
    if (s.processHooks) writeStatus("idle", programName());
    return cudaSuccess;
}
cudaError_t cudaThreadExit() { if (::s2c::cpu::t) { return deviceSideRefusal("cudaThreadExit"); }   /* called from a kernel running on the CPU */ return cudaSuccess; }

cudaError_t cudaGetLastError() {
    if (int* lane = ::s2c::cpu::deviceLastError()) {   // this CUDA thread's own
        cudaError_t own = static_cast<cudaError_t>(*lane);
        *lane = 0;
        return own;
    }
    cudaError_t e = st().lastError;
    st().lastError = cudaSuccess;
    return e;
}

cudaError_t cudaPeekAtLastError() {
    if (int* lane = ::s2c::cpu::deviceLastError()) return static_cast<cudaError_t>(*lane);   //
    return st().lastError;
}

const char* cudaGetErrorName(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "cudaSuccess";
        case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
        case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
        case cudaErrorInitializationError: return "cudaErrorInitializationError";
        case cudaErrorLaunchFailure: return "cudaErrorLaunchFailure";
        case cudaErrorInvalidConfiguration: return "cudaErrorInvalidConfiguration";
        case cudaErrorInvalidSymbol: return "cudaErrorInvalidSymbol";
        case cudaErrorInvalidDevicePointer: return "cudaErrorInvalidDevicePointer";
        case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
        case cudaErrorInvalidDeviceFunction: return "cudaErrorInvalidDeviceFunction";
        case cudaErrorInvalidResourceHandle: return "cudaErrorInvalidResourceHandle";
        case cudaErrorGraphExecUpdateFailure: return "cudaErrorGraphExecUpdateFailure";
        case cudaErrorStreamCaptureUnsupported: return "cudaErrorStreamCaptureUnsupported";
        case cudaErrorStreamCaptureInvalidated: return "cudaErrorStreamCaptureInvalidated";
        case cudaErrorStreamCaptureUnmatched: return "cudaErrorStreamCaptureUnmatched";
        case cudaErrorStreamCaptureIsolation: return "cudaErrorStreamCaptureIsolation";   // w14
        case cudaErrorPeerAccessAlreadyEnabled: return "cudaErrorPeerAccessAlreadyEnabled";   // w14
        case cudaErrorNoDevice: return "cudaErrorNoDevice";
        case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
        case cudaErrorPeerAccessNotEnabled: return "cudaErrorPeerAccessNotEnabled";   // w14
        case cudaErrorNotReady: return "cudaErrorNotReady";
        case cudaErrorLaunchTimeout: return "cudaErrorLaunchTimeout";
        case cudaErrorAssert: return "cudaErrorAssert";
        case cudaErrorCooperativeLaunchTooLarge: return "cudaErrorCooperativeLaunchTooLarge";
        case cudaErrorNotSupported: return "cudaErrorNotSupported";
        case cudaErrorUnknown: return "cudaErrorUnknown";
    }
    return "cudaErrorUnknown";
}

const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInitializationError: return "initialization error";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorInvalidSymbol: return "invalid device symbol";
        case cudaErrorInvalidDevicePointer: return "invalid device pointer";
        case cudaErrorInvalidMemcpyDirection: return "invalid copy direction for memcpy";
        case cudaErrorInvalidDeviceFunction: return "invalid device function";
        case cudaErrorInvalidResourceHandle: return "invalid resource handle";
        case cudaErrorGraphExecUpdateFailure: return "the graph update was not performed because it included changes which violated constraints specific to instantiated graph update";
        case cudaErrorStreamCaptureUnsupported: return "operation not permitted when stream is capturing";
        case cudaErrorStreamCaptureInvalidated: return "operation failed due to a previous error during capture";
        case cudaErrorStreamCaptureUnmatched: return "capture was not initiated in this stream";
        case cudaErrorStreamCaptureIsolation: return "operation would make the legacy stream depend on a capturing blocking stream";   // w14
        case cudaErrorPeerAccessAlreadyEnabled: return "peer access is already enabled";   // w14
        case cudaErrorNoDevice: return "no CUDA-capable device is detected";
        case cudaErrorInvalidDevice: return "invalid device ordinal";
        case cudaErrorPeerAccessNotEnabled: return "peer access has not been enabled";   // w14
        case cudaErrorNotReady: return "device not ready";
        case cudaErrorLaunchTimeout: return "the launch timed out and was terminated";
        case cudaErrorAssert: return "device-side assert triggered";
        case cudaErrorCooperativeLaunchTooLarge: return "too many blocks in cooperative launch";
        case cudaErrorNotSupported: return "operation not supported";
        case cudaErrorUnknown: return "unknown error";
    }
    return "unknown error";
}

cudaError_t cudaGetDeviceCount(int* count) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGetDeviceCount"); }   /* called from a kernel running on the CPU */
    if (!count) return fail(cudaErrorInvalidValue, "cudaGetDeviceCount: count is null");
    *count = ensureDevice() ? deviceTotal() : 0;
    return *count ? cudaSuccess : cudaErrorNoDevice;
}

cudaError_t cudaSetDevice(int device) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaSetDevice"); }   /* called from a kernel running on the CPU */
    if (!isDevice(device)) return noDevice("cudaSetDevice", device);
    if (!ensureDevice()) return cudaErrorNoDevice;
    ::s2c::deviceNow = device;
    return cudaSuccess;
}

cudaError_t cudaGetDevice(int* device) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGetDevice"); }   /* called from a kernel running on the CPU */
    if (!device) return fail(cudaErrorInvalidValue, "cudaGetDevice: device is null");
    *device = ::s2c::deviceNow;
    return cudaSuccess;
}

cudaError_t cudaSetDeviceFlags(unsigned int flags) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaSetDeviceFlags"); }   /* called from a kernel running on the CPU */
    // Flags NVIDIA documents: one schedule choice (Auto 0, Spin 1, Yield 2, BlockingSync 4), MapHost 0x08,
    // LmemResizeToMax 0x10 (deprecated, now the default), SyncMemops 0x80. All are true here or only hints:
    // host memory is always mapped, synchronous copies wait for the GPU and then copy (cudaMemcpy), and every
    // wait blocks. Unknown bits and two schedule choices at once are refused.
    const unsigned schedule = flags & 0x07u;
    if ((flags & ~0x9Fu) || (schedule != 0 && schedule != 1 && schedule != 2 && schedule != 4))
        return fail(cudaErrorInvalidValue, "cudaSetDeviceFlags: invalid flags 0x%x", flags);
    deviceFlags.store(flags);
    return cudaSuccess;
}
cudaError_t cudaGetDeviceFlags(unsigned int* flags) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGetDeviceFlags"); }   /* called from a kernel running on the CPU */
    if (!flags) return fail(cudaErrorInvalidValue, "cudaGetDeviceFlags: flags is null");
    *flags = deviceFlags.load() | cudaDeviceMapHost;   // implicit for the CUDA runtime too
    return cudaSuccess;
}
cudaError_t cudaDriverGetVersion(int* v) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDriverGetVersion"); }   /* called from a kernel running on the CPU */ if (v) *v = 12080; return cudaSuccess; }   // w14: conditional graph nodes (12.3), if/else and switch (12.8)
cudaError_t cudaRuntimeGetVersion(int* v) { if (v) *v = CUDART_VERSION; return cudaSuccess; }
cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceSetCacheConfig"); }   /* called from a kernel running on the CPU */ return cudaSuccess; }
cudaError_t cudaDeviceSetSharedMemConfig(cudaSharedMemConfig) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceSetSharedMemConfig"); }   /* called from a kernel running on the CPU */ return cudaSuccess; }

// Values Metal does not report are nominal: compute capability 5.3 (half precision works; 6.0 would claim double atomics), 8 multiprocessors, 1 GHz.
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGetDeviceProperties"); }   /* called from a kernel running on the CPU */
    if (!prop) return fail(cudaErrorInvalidValue, "cudaGetDeviceProperties: prop is null");
    if (!isDevice(device)) return noDevice("cudaGetDeviceProperties", device);
    if (!ensureDevice()) return cudaErrorNoDevice;
    std::memset(prop, 0, sizeof *prop);
#if S2C_METAL
    MTL::Device* d = st().device;   // null in CPU mode
    if (d) {
        std::snprintf(prop->name, sizeof prop->name, "%s (Metal via SSD2CUDA)", d->name()->utf8String());
        prop->cooperativeLaunch = 1;   // s2cc cuts a simple kernel at grid.sync(); others report cudaErrorNotSupported
        prop->totalGlobalMem = d->recommendedMaxWorkingSetSize();
        prop->sharedMemPerBlock = d->maxThreadgroupMemoryLength();
        MTL::Size m = d->maxThreadsPerThreadgroup();
        prop->maxThreadsPerBlock = int(m.width);
        prop->maxThreadsDim[0] = int(m.width);
        prop->maxThreadsDim[1] = int(m.height);
        prop->maxThreadsDim[2] = int(m.depth);
        prop->integrated = d->lowPower() || (hasProperty(d, "hasUnifiedMemory") && d->hasUnifiedMemory());
    } else
#else
    void* d = nullptr;
#endif
    {
        std::snprintf(prop->name, sizeof prop->name, "CPU, %d threads (SSD2CUDA)", s2c::cpu::workerCount());
        if (deviceTotal() > 1) {   // w31gy
            std::snprintf(prop->name, sizeof prop->name, "CPU, %d threads (SSD2CUDA, device %d of %d on one CPU)", s2c::cpu::workerCount(), device, deviceTotal());
            prop->pciBusID = device;
        }
        prop->totalGlobalMem = cpuMemoryBytes();
        prop->sharedMemPerBlock = 48 * 1024;   // CUDA's usual static limit
        prop->maxThreadsPerBlock = 1024;
        prop->maxThreadsDim[0] = prop->maxThreadsDim[1] = 1024;
        prop->maxThreadsDim[2] = 64;
        prop->integrated = 1;
    }
    prop->regsPerBlock = 65536;
    prop->warpSize = 32;
    prop->memPitch = SIZE_MAX;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = prop->maxGridSize[2] = 65535;
    prop->clockRate = 1000000;
    prop->totalConstMem = 65536;
    prop->major = 5;
    prop->minor = 3;
    if (d) {   // w17a: SSD2CUDA_GPU_CC=7.5 claims another value (mma.h sets it for programs that use wmma)
        int maj = 0, min = 0;
        const char* cc = std::getenv("SSD2CUDA_GPU_CC");
        if (cc && std::sscanf(cc, "%d.%d", &maj, &min) >= 1 && maj > 0) prop->major = maj, prop->minor = min;
    }
    // CPU mode answers 6.0: run with 6.0 instead of 5.3, all cuda-samples gave the same results except
    // systemWideAtomics, which then runs and passes (README). 7.0 changes results, because s2cc still
    // reads kernels as __CUDA_ARCH__ 530. SSD2CUDA_CPU_CC=7.0 claims another value, only for tests.
    if (!d) {
        prop->major = 6;
        prop->minor = 0;
        prop->cooperativeLaunch = 1;   // grid.sync() works when the grid fits the worker threads (s2c_cpu.cpp)
        int maj = 0, min = 0;
        const char* cc = std::getenv("SSD2CUDA_CPU_CC");
        if (cc && std::sscanf(cc, "%d.%d", &maj, &min) >= 1 && maj > 0) prop->major = maj, prop->minor = min;
    }
    prop->textureAlignment = 256;
    prop->deviceOverlap = 1;
    prop->multiProcessorCount = d ? 8 : s2c::cpu::workerCount();
    prop->canMapHostMemory = 1;
    prop->computeMode = cudaComputeModeDefault;
    prop->asyncEngineCount = 1;
    prop->unifiedAddressing = 1;
    prop->memoryClockRate = 1000000;
    prop->memoryBusWidth = 128;
    prop->maxThreadsPerMultiProcessor = 2048;
    // w14: Metal's texture limits (MTLTexture: 16384 wide, 2048 deep and 2048 layers)
    prop->maxTexture1D = 16384;
    prop->maxTexture2D[0] = prop->maxTexture2D[1] = 16384;
    prop->maxTexture3D[0] = prop->maxTexture3D[1] = prop->maxTexture3D[2] = 2048;
    prop->maxTexture1DLayered[0] = 16384; prop->maxTexture1DLayered[1] = 2048;
    prop->maxTexture2DLayered[0] = prop->maxTexture2DLayered[1] = 16384; prop->maxTexture2DLayered[2] = 2048;
    prop->surfaceAlignment = 256;
    // w31gz: the CPU path makes whatever dynamic shared memory a launch asks for, so it answers like a data center GPU (cudaFuncSetAttribute
    // raises the 48 KB). With 48 KB the tensor core samples fell back to their simple kernels, and bf16TensorCoreGemm's simple kernel reads B transposed.
    prop->sharedMemPerMultiprocessor = d ? prop->sharedMemPerBlock : 160 * 1024;
    prop->managedMemory = 1;
    prop->concurrentManagedAccess = 1;
    prop->pageableMemoryAccess = d ? 0 : 1; // Metal requires registered buffers, CPU accepts malloc.
    prop->directManagedMemAccessFromHost = 1;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceGetAttribute"); }   /* called from a kernel running on the CPU */
    if (!value) return fail(cudaErrorInvalidValue, "cudaDeviceGetAttribute: value is null");
    cudaDeviceProp p;
    if (cudaError_t e = cudaGetDeviceProperties(&p, device)) return e;
    switch (attr) {
        case cudaDevAttrMaxThreadsPerBlock: *value = p.maxThreadsPerBlock; break;
        case cudaDevAttrMaxBlockDimX: *value = p.maxThreadsDim[0]; break;
        case cudaDevAttrMaxBlockDimY: *value = p.maxThreadsDim[1]; break;
        case cudaDevAttrMaxBlockDimZ: *value = p.maxThreadsDim[2]; break;
        case cudaDevAttrMaxGridDimX: *value = p.maxGridSize[0]; break;
        case cudaDevAttrMaxGridDimY: *value = p.maxGridSize[1]; break;
        case cudaDevAttrMaxGridDimZ: *value = p.maxGridSize[2]; break;
        case cudaDevAttrMaxSharedMemoryPerBlock: *value = int(p.sharedMemPerBlock); break;
        case cudaDevAttrTotalConstantMemory: *value = int(p.totalConstMem); break;
        case cudaDevAttrWarpSize: *value = p.warpSize; break;
        case cudaDevAttrMaxPitch: *value = p.memPitch > size_t(INT_MAX) ? INT_MAX : int(p.memPitch); break;
        case cudaDevAttrMaxRegistersPerBlock: *value = p.regsPerBlock; break;
        case cudaDevAttrClockRate: *value = p.clockRate; break;
        case cudaDevAttrTextureAlignment: *value = int(p.textureAlignment); break;
        case cudaDevAttrGpuOverlap: *value = p.deviceOverlap; break;
        case cudaDevAttrMultiProcessorCount: *value = p.multiProcessorCount; break;
        case cudaDevAttrKernelExecTimeout: *value = p.kernelExecTimeoutEnabled; break;
        case cudaDevAttrIntegrated: *value = p.integrated; break;
        case cudaDevAttrCanMapHostMemory: *value = p.canMapHostMemory; break;
        case cudaDevAttrComputeMode: *value = p.computeMode; break;
        case cudaDevAttrConcurrentKernels: *value = p.concurrentKernels; break;
        case cudaDevAttrEccEnabled: *value = p.ECCEnabled; break;
        case cudaDevAttrPciBusId: *value = p.pciBusID; break;
        case cudaDevAttrPciDeviceId: *value = p.pciDeviceID; break;
        case cudaDevAttrMemoryClockRate: *value = p.memoryClockRate; break;
        case cudaDevAttrGlobalMemoryBusWidth: *value = p.memoryBusWidth; break;
        case cudaDevAttrL2CacheSize: *value = p.l2CacheSize; break;
        case cudaDevAttrMaxThreadsPerMultiProcessor: *value = p.maxThreadsPerMultiProcessor; break;
        case cudaDevAttrUnifiedAddressing: *value = p.unifiedAddressing; break;
        case cudaDevAttrComputeCapabilityMajor: *value = p.major; break;
        case cudaDevAttrComputeCapabilityMinor: *value = p.minor; break;
        case cudaDevAttrManagedMemory: *value = p.managedMemory; break;
        case cudaDevAttrConcurrentManagedAccess: *value = p.concurrentManagedAccess; break;
        case cudaDevAttrMemoryPoolsSupported: *value = 1; break;
#if defined(__APPLE__)
        case cudaDevAttrMemoryPoolSupportedHandleTypes: *value = s2c::cpu::active() ? cudaMemHandleTypePosixFileDescriptor : 0; break;
#else
        case cudaDevAttrMemoryPoolSupportedHandleTypes: *value = 0; break;
#endif
        case cudaDevAttrCooperativeLaunch: *value = p.cooperativeLaunch; break;
        case cudaDevAttrHostNativeAtomicSupported: *value = 0; break;   // w14
        case cudaDevAttrLocalityDomainCount: case cudaDevAttrLocalityDomainMultiprocessorCount: *value = 0; break;   // w15
        default: return fail(cudaErrorInvalidValue, "cudaDeviceGetAttribute: unknown attribute %d", int(attr));
    }
    return cudaSuccess;
}

static size_t& s2cGpuStackLimit() { static size_t v = 1024; return v; }   // w14
static size_t& cpuPendingLaunches() { static size_t n = 2048; return n; }   // w15: only remembered (CPU mode)
cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t requested) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceSetLimit"); }   /* called from a kernel running on the CPU */
    // Report success only for implemented GPU values or CPU mode's host-backed resources.
    if (limit == cudaLimitPrintfFifoSize && requested == (4u << 20)) return cudaSuccess;
    if (limit == cudaLimitDevRuntimePendingLaunchCount && requested) { cpuPendingLaunches() = requested; return cudaSuccess; }   // w15 (w15j: any mode)
    if (limit == cudaLimitMallocHeapSize) {   // w15k: any mode (in GPU mode the kernels that use it run on the CPU)
        std::lock_guard<std::mutex> l(deviceHeapLock());
        if (deviceHeapUsed())
            return fail(cudaErrorInvalidValue, "cudaDeviceSetLimit: device heap was already used in this context");
        cpuHeapLimit.store(requested);
        return cudaSuccess;
    }
    if (s2c::cpu::active()) {
        if (limit == cudaLimitStackSize && requested <= s2c::cpu::kFiberStack) return cudaSuccess;
    }
    if ((limit == cudaLimitMaxL2FetchGranularity || limit == cudaLimitPersistingL2CacheSize) && requested == 0)
        return cudaSuccess;
    // w14: Metal sizes each kernel's stack when it builds it, and s2cc makes no recursion: a GPU stack size is recorded.
    if (!s2c::cpu::active() && limit == cudaLimitStackSize && requested <= (128u << 10)) { s2cGpuStackLimit() = requested; return cudaSuccess; }
    return fail(cudaErrorNotSupported, "cudaDeviceSetLimit: limit %d with value %zu is not supported", int(limit), requested);
}
cudaError_t cudaDeviceGetLimit(size_t* value, cudaLimit limit) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceGetLimit"); }   /* called from a kernel running on the CPU */
    if (!value) return fail(cudaErrorInvalidValue, "cudaDeviceGetLimit: value is null");
    if (limit == cudaLimitPrintfFifoSize) { *value = 4u << 20; return cudaSuccess; }
    if (s2c::cpu::active() && limit == cudaLimitStackSize) {
        *value = s2c::cpu::kFiberStack;
        return cudaSuccess;
    }
    if (limit == cudaLimitStackSize) { *value = s2cGpuStackLimit(); return cudaSuccess; }   // w14
    if (limit == cudaLimitDevRuntimePendingLaunchCount) { *value = cpuPendingLaunches(); return cudaSuccess; }   // w15 (w15j: any mode)
    if (limit == cudaLimitMallocHeapSize) {   // w15k: any mode
        *value = cpuHeapLimit.load();
        return cudaSuccess;
    }
    if (limit == cudaLimitMaxL2FetchGranularity || limit == cudaLimitPersistingL2CacheSize) {
        *value = 0;
        return cudaSuccess;
    }
    return fail(cudaErrorNotSupported, "cudaDeviceGetLimit: limit %d is not supported", int(limit));
}
cudaError_t cudaCtxResetPersistingL2Cache() { if (::s2c::cpu::t) { return deviceSideRefusal("cudaCtxResetPersistingL2Cache"); }   /* called from a kernel running on the CPU */ return cudaSuccess; }
// Stream attributes (/300). The access policy window is an L2 cache hint; this device reports
// persistingL2CacheMaxSize and accessPolicyMaxWindowSize as 0, so only the empty window (no hint) is accepted.
// The synchronization policy is refused both ways: CUDA does not document a default this runtime could report.
cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID attr, const cudaStreamAttrValue* value) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamSetAttribute"); }   /* called from a kernel running on the CPU */
    if (!value) return fail(cudaErrorInvalidValue, "cudaStreamSetAttribute: value is null");
    if (attr == cudaStreamAttributeAccessPolicyWindow) {
        const cudaAccessPolicyWindow& w = value->accessPolicyWindow;
        // NVIDIA: missProp "Must be either NORMAL or STREAMING"
        if (w.missProp == cudaAccessPropertyPersisting || unsigned(w.missProp) > 2 || unsigned(w.hitProp) > 2 ||
            !(w.hitRatio >= 0.f && w.hitRatio <= 1.f))
            return fail(cudaErrorInvalidValue, "cudaStreamSetAttribute: invalid access policy window");
        if (w.num_bytes != 0)
            return fail(cudaErrorNotSupported, "cudaStreamSetAttribute: L2 access policy windows are not supported (accessPolicyMaxWindowSize is 0)");
        return cudaSuccess;
    }
    if (attr == cudaStreamAttributeSynchronizationPolicy)
        return fail(cudaErrorNotSupported, "cudaStreamSetAttribute: stream synchronization policies are not supported (every wait blocks)");
    return fail(cudaErrorInvalidValue, "cudaStreamSetAttribute: attribute %d is not a stream attribute here", int(attr));
}
cudaError_t cudaStreamGetAttribute(cudaStream_t, cudaStreamAttrID attr, cudaStreamAttrValue* value) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamGetAttribute"); }   /* called from a kernel running on the CPU */
    if (!value) return fail(cudaErrorInvalidValue, "cudaStreamGetAttribute: value is null");
    if (attr == cudaStreamAttributeAccessPolicyWindow) {
        std::memset(value, 0, sizeof *value);   // the only window this runtime has: empty
        return cudaSuccess;
    }
    if (attr == cudaStreamAttributeSynchronizationPolicy)
        return fail(cudaErrorNotSupported, "cudaStreamGetAttribute: stream synchronization policies are not supported");
    return fail(cudaErrorInvalidValue, "cudaStreamGetAttribute: attribute %d is not a stream attribute here", int(attr));
}

// Memory pools: cudaFree waits for queued work, so freeing "in stream order" is safe.
cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMallocAsync"); }   /* called from a kernel running on the CPU */
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (stream) cudaStreamIsCapturing(stream, &cs);
    cudaError_t e = cudaMalloc(devPtr, size);
    if (!e) tagDevice(*devPtr, streamDevice(stream));   // w31gy
    if (!e && cs == cudaStreamCaptureStatusActive) {   // w14: an allocation node: graph memory (see cudaFree)
        ::s2c::graphMemKeep(*devPtr);
        ::s2c::graphMemBytes() += size;
    }
    return e;
}
cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaFreeAsync"); }   /* called from a kernel running on the CPU */
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (stream) cudaStreamIsCapturing(stream, &cs);
    if (cs == cudaStreamCaptureStatusActive) return cudaSuccess;   // w14: a free node: the memory stays (see cudaFree)
    return cudaFree(devPtr);
}
static int defaultMemPoolToken[::s2c::kMaxDevices];   // w31gy: one default pool for each device
static int defaultPoolDevice(cudaMemPool_t pool) {   // -1: not a default pool
    for (int i = 0; i < deviceTotal(); ++i) if (pool == reinterpret_cast<cudaMemPool_t>(&defaultMemPoolToken[i])) return i;
    return -1;
}
#if defined(__APPLE__)   // pools that can be exported: s2c_share.inc
namespace { bool sharedPool(cudaMemPool_t pool); std::atomic<uint64_t>* sharedPoolThreshold(cudaMemPool_t pool); }
#endif
static bool validMemPool(cudaMemPool_t pool) {
#if defined(__APPLE__)
    if (sharedPool(pool)) return true;
#endif
    return defaultPoolDevice(pool) >= 0;
}
static std::atomic<uint64_t>& poolThreshold(cudaMemPool_t pool) {
#if defined(__APPLE__)
    if (std::atomic<uint64_t>* t = sharedPoolThreshold(pool)) return *t;
#endif
    const int device = defaultPoolDevice(pool);
    return device > 0 ? memPoolThresholds[device] : memPoolReleaseThreshold;
}
cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int device) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaDeviceGetDefaultMemPool"); }   /* called from a kernel running on the CPU */
    if (!pool) return fail(cudaErrorInvalidValue, "cudaDeviceGetDefaultMemPool: pool is null");
    if (!isDevice(device)) return noDevice("cudaDeviceGetDefaultMemPool", device);
    *pool = reinterpret_cast<cudaMemPool_t>(&defaultMemPoolToken[device]);
    return cudaSuccess;
}
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemPoolSetAttribute"); }   /* called from a kernel running on the CPU */
    if (!validMemPool(pool) || !value) return fail(cudaErrorInvalidValue, "cudaMemPoolSetAttribute: invalid pool or value");
    if (attr == cudaMemPoolAttrReleaseThreshold) {
        // Allocations use cudaMalloc directly; retain the requested hint for honest readback.
        poolThreshold(pool).store(*static_cast<const uint64_t*>(value));
        return cudaSuccess;
    }
    if (attr >= cudaMemPoolReuseFollowEventDependencies && attr <= cudaMemPoolReuseAllowInternalDependencies) {
        if (*static_cast<const int*>(value) == 1) return cudaSuccess;
        return fail(cudaErrorNotSupported, "cudaMemPoolSetAttribute: reuse policy cannot be disabled");
    }
    return fail(cudaErrorNotSupported, "cudaMemPoolSetAttribute: attribute %d cannot be set", int(attr));
}
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, cudaMemPoolAttr attr, void* value) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemPoolGetAttribute"); }   /* called from a kernel running on the CPU */
    if (!validMemPool(pool) || !value) return fail(cudaErrorInvalidValue, "cudaMemPoolGetAttribute: invalid pool or value");
    if (attr == cudaMemPoolAttrReleaseThreshold) {
        *static_cast<uint64_t*>(value) = poolThreshold(pool).load();
        return cudaSuccess;
    }
    if (attr >= cudaMemPoolReuseFollowEventDependencies && attr <= cudaMemPoolReuseAllowInternalDependencies) {
        *static_cast<int*>(value) = 1;
        return cudaSuccess;
    }
    return fail(cudaErrorNotSupported, "cudaMemPoolGetAttribute: attribute %d is not tracked", int(attr));
}
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t, size_t) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemPoolTrimTo"); }   /* called from a kernel running on the CPU */ return cudaSuccess; }

// MARK: - Events and streams (one queue for all streams; events take the time queued work finished)

#if defined(__APPLE__)   // events shared between processes: s2c_share.inc
namespace {
cudaError_t newSharedEvent(std::shared_ptr<S2CSharedEvent>* out);
cudaError_t recordShared(const std::shared_ptr<S2CSharedEvent>& e, int device);
cudaError_t waitSharedInQueue(const std::shared_ptr<S2CSharedEvent>& e, int device);
cudaError_t waitShared(const std::shared_ptr<S2CSharedEvent>& e);
bool sharedDone(const std::shared_ptr<S2CSharedEvent>& e);
}
#endif

cudaError_t cudaEventCreate(cudaEvent_t* event) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaEventCreate"); }   /* called from a kernel running on the CPU */
    if (!event) return fail(cudaErrorInvalidValue, "cudaEventCreate: event is null");
    *event = new S2CEvent;
    (*event)->device = ::s2c::deviceNow;   // w31gy
    return cudaSuccess;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaEventCreateWithFlags"); }   /* called from a kernel running on the CPU */
    if ((flags & cudaEventInterprocess) && !(flags & cudaEventDisableTiming))
        return fail(cudaErrorInvalidValue, "cudaEventCreateWithFlags: cudaEventInterprocess needs cudaEventDisableTiming");
    if (cudaError_t e = cudaEventCreate(event)) return e;
#if defined(__APPLE__)
    if ((flags & cudaEventInterprocess) && ensureDevice() && s2c::cpu::active())   // GPU mode: cudaIpcGetEventHandle refuses it
        if (cudaError_t e = newSharedEvent(&(*event)->shared)) { delete *event; *event = nullptr; return e; }
#endif
    return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaEventRecord"); }   /* called from a kernel running on the CPU */
    if (!event) return fail(cudaErrorInvalidValue, "cudaEventRecord: event is null");
    const int home = event->device, device = streamDevice(stream);   // w31gy
    if (deviceTotal() > 1 && home != device)
        return fail(cudaErrorInvalidResourceHandle, "cudaEventRecord: the event was made on device %d and the stream on device %d", home, device);
    std::lock_guard<std::recursive_mutex> g(st().lock);
#if defined(__APPLE__)
    if (event->shared) {
        if (captureUnsupported(stream, "cudaEventRecord of an interprocess event")) return cudaErrorStreamCaptureUnsupported;
        return recordShared(event->shared, device);
    }
#endif
    if (stream && captureMark(stream, &event->capGraph, &event->capNode)) return cudaSuccess;   // w14: in a capture
    event->capGraph = event->capNode = nullptr;
    if (deviceTotal() > 1) {   // w31gy: the last work of this device's queue
        sweepDone();
        *event = {nowSeconds(), 0, nullptr};
        for (const Pending& p : st().pending) if (p.device == device) *event = {0, p.seq, p.done};
        event->device = home;
        return cudaSuccess;
    }
    if (gpuIdle()) {
        *event = {nowSeconds(), 0, nullptr};
    } else {
        const Pending& last = st().pending.back();
        *event = {0, last.seq, last.done};
    }
    return cudaSuccess;
}

/// Waits for the work the event follows; afterwards event->t holds its time.
static void resolveEvent(cudaEvent_t e) {
    if (!e->done) return;
    if (deviceTotal() > 1) { waitDone(e->done); sweepDone(); }   // w31gy
    else retire(e->seq);
    e->t = e->done->doneAt;
    e->done = nullptr;
}

cudaError_t cudaEventQuery(cudaEvent_t event) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaEventQuery"); }   /* called from a kernel running on the CPU */
    if (!event) return fail(cudaErrorInvalidValue, "cudaEventQuery: event is null");
#if defined(__APPLE__)
    if (event->shared) return sharedDone(event->shared) ? cudaSuccess : cudaErrorNotReady;
#endif
    flushHeld();   // w15i
    if (event->done && event->done->doneAt == 0) return cudaErrorNotReady;
    resolveEvent(event);
    return cudaSuccess;
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaEventSynchronize"); }   /* called from a kernel running on the CPU */
    if (!event) return fail(cudaErrorInvalidValue, "cudaEventSynchronize: event is null");
#if defined(__APPLE__)
    if (event->shared) return waitShared(event->shared);
#endif
    resolveEvent(event);
    return st().sticky;
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaEventElapsedTime"); }   /* called from a kernel running on the CPU */
    if (!ms || !start || !end) return fail(cudaErrorInvalidValue, "cudaEventElapsedTime: null argument");
    if (start->shared || end->shared)
        return fail(cudaErrorInvalidResourceHandle, "cudaEventElapsedTime: an event made with cudaEventDisableTiming has no time");
    if (start->device != end->device)   // w31gy
        return fail(cudaErrorInvalidResourceHandle, "cudaEventElapsedTime: the events belong to devices %d and %d", start->device, end->device);
    resolveEvent(start);
    resolveEvent(end);
    *ms = float((end->t - start->t) * 1000.0);
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaEventDestroy"); }   /* called from a kernel running on the CPU */
    delete event;
    return cudaSuccess;
}

// w15: a stream made in device code (CPU mode): only a mark. Launches from device code run after the kernel that makes
// them, one after another (s2c_cpu.cpp), so a stream there needs nothing else.
static S2CStream* deviceStreamMark() { static S2CStream* m = new S2CStream; return m; }
static cudaError_t deviceSideStream(cudaStream_t* stream) {
    if (!stream) return cudaErrorInvalidValue;
    *stream = deviceStreamMark();
    return cudaSuccess;
}

cudaError_t cudaStreamCreate(cudaStream_t* stream) { if (::s2c::cpu::t) { return deviceSideStream(stream); }   /* called from a kernel running on the CPU */
    if (!stream) return fail(cudaErrorInvalidValue, "cudaStreamCreate: stream is null");
    *stream = new S2CStream;
    (*stream)->device = ::s2c::deviceNow;   // w31gy
    return cudaSuccess;
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int) { if (::s2c::cpu::t) { return deviceSideStream(stream); }   /* called from a kernel running on the CPU */ return cudaStreamCreate(stream); }
cudaError_t cudaStreamQuery(cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamQuery"); }   /* called from a kernel running on the CPU */ return (deviceTotal() == 1 ? gpuIdle() : deviceIdle(streamDevice(stream))) ? cudaSuccess : cudaErrorNotReady; }
cudaError_t cudaStreamSynchronize(cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamSynchronize"); }   /* called from a kernel running on the CPU */ waitStream(stream); return st().sticky; }
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamWaitEvent"); }   /* called from a kernel running on the CPU */
    if (event && event->capGraph) return captureJoin(stream, event->capGraph, event->capNode);   // w14: recorded in a capture
    if (captureUnsupported(stream, "cudaStreamWaitEvent")) return cudaErrorStreamCaptureUnsupported;
#if defined(__APPLE__)
    if (event && event->shared) {
        std::lock_guard<std::recursive_mutex> g(st().lock);
        return waitSharedInQueue(event->shared, streamDevice(stream));
    }
#endif
    if (deviceTotal() > 1 && event && event->done && event->device != streamDevice(stream)) {   // w31gy: this device's queue waits for the other's
        using Done = std::shared_ptr<Completion>;
        s2c::cpu::runInQueue("cudaStreamWaitEvent", [](void* p) { waitDone(*static_cast<Done*>(p)); }, new Done(event->done),
                             [](void* p) { delete static_cast<Done*>(p); }, streamDevice(stream));
    }
    return cudaSuccess;
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) { if (::s2c::cpu::t) { return stream == deviceStreamMark() ? cudaSuccess : deviceSideRefusal("cudaStreamDestroy"); }   /* called from a kernel running on the CPU */
    delete stream;
    return cudaSuccess;
}

cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaLaunchHostFunc"); }   /* called from a kernel running on the CPU */
    if (!fn) return fail(cudaErrorInvalidValue, "cudaLaunchHostFunc: fn is null");
    if (captured(stream, cudaGraphNodeTypeHost, [=](cudaStream_t s) { return cudaLaunchHostFunc(s, fn, userData); }))
        return cudaSuccess;
    waitStream(stream);   // runs after the work queued before it
    fn(userData);
    return cudaSuccess;
}

cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t callback, void* userData, unsigned int) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamAddCallback"); }   /* called from a kernel running on the CPU */
    if (!callback) return fail(cudaErrorInvalidValue, "cudaStreamAddCallback: callback is null");
    if (captured(stream, cudaGraphNodeTypeHost, [=](cudaStream_t s) {
            waitStream(s);
            callback(s, st().sticky, userData);
            return cudaSuccess;
        }))
        return cudaSuccess;
    waitStream(stream);
    callback(stream, st().sticky, userData);
    return cudaSuccess;
}

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaFuncGetAttributes"); }   /* called from a kernel running on the CPU */
    if (!attr || !func) return fail(cudaErrorInvalidValue, "cudaFuncGetAttributes: null argument");
    if (!ensureDevice()) return cudaErrorNoDevice;
    *attr = {};
    attr->maxThreadsPerBlock = 1024;   // CPU mode
    attr->maxDynamicSharedSizeBytes = 48 * 1024;
#if S2C_METAL
    if (st().device) {
        attr->maxThreadsPerBlock = int(st().device->maxThreadsPerThreadgroup().width);
        attr->maxDynamicSharedSizeBytes = int(st().device->maxThreadgroupMemoryLength());
    }
#endif
    attr->ptxVersion = attr->binaryVersion = 53;   // the nominal compute capability
    return cudaSuccess;
}

// MARK: - Kernel launches

namespace s2c {

Program::Program(const char* metalSource, const char* cuFile, const char* const* printfFormats) {
    State& s = st();
    std::lock_guard<std::recursive_mutex> guard(s.lock);
    s.units.push_back({metalSource, cuFile, nullptr, printfFormats});
#if S2C_METAL
    if (s.device) {   // w20n: a module loaded while the program runs (s2c_rtc.h): the other units are compiled already
        NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
        State::Unit& u = s.units.back();
        u.library = compileLibrary(loopLimitDefine() + u.source, u.cuFile);
        pool->release();
    }
#endif
}

void config(dim3 grid, dim3 block, size_t sharedMem, cudaStream_t stream) {
    gConfig = {true, grid, block, sharedMem, false, stream};
}

void configCooperative(dim3 grid, dim3 block, size_t sharedMem, cudaStream_t stream) {
    gConfig = {true, grid, block, sharedMem, true, stream};
}

// The runtime side of CPU mode (the CPU kernel runner is s2c_cpu.cpp).
namespace cpu {

/// SSD2CUDA_DEVICE=cpu runs kernels on the CPU, =gpu on Metal; by default (auto) Metal when this
/// computer has a Metal GPU, otherwise the CPU.
bool active() {
    static const bool on = [] {
        const char* d = std::getenv("SSD2CUDA_DEVICE");
        if (d && std::strcmp(d, "cpu") == 0) return true;
#if !S2C_METAL
        (void)d;
        return true;   // built without Metal
#else
        if (d && std::strcmp(d, "gpu") == 0) return false;
        NS::Array* all = MTL::CopyAllDevices();
        bool gpu = all && all->count() > 0;
        if (all) all->release();
        if (!gpu) std::fprintf(stderr, "[ssd2cuda] no Metal GPU found; running kernels on the CPU\n");
        return !gpu;
#endif
    }();
    return on;
}

// w15j: runOnCpuInstead. GPU mode, a kernel that s2cc left out of the Metal code but that has a CPU version: wait for the
// GPU work before it, keep its launch configuration for the CPU version (which s2cc calls next, then waits for it), and
// say so once for each kernel. SSD2CUDA_NO_CPU_FALLBACK=1 keeps the error (false).
// w15k: markCpuOnly / cpuOnly. The kernels that s2cc left out of the Metal code and that run on the CPU (s2cc registers
// them by address when the program starts), for the occupancy that GPU mode reports for them.
static std::mutex& cpuOnlyLock() { static std::mutex* m = new std::mutex; return *m; }
static std::set<const void*>& cpuOnlySet() { static std::set<const void*>* s = new std::set<const void*>; return *s; }
bool markCpuOnly(const void* f) { std::lock_guard<std::mutex> l(cpuOnlyLock()); cpuOnlySet().insert(f); return true; }
bool cpuOnly(const void* f) { std::lock_guard<std::mutex> l(cpuOnlyLock()); return cpuOnlySet().count(f) != 0; }

bool runOnCpuInstead(const char* kernel, const char* reason) {
    const char* no = std::getenv("SSD2CUDA_NO_CPU_FALLBACK");
    if (no && std::strcmp(no, "1") == 0) return false;
    static std::mutex m;
    static std::set<std::string> told;
    {
        std::lock_guard<std::mutex> l(m);
        if (told.insert(kernel).second)
            std::fprintf(stderr, "[ssd2cuda] %s runs on the CPU: this GPU cannot run it (%s)\n", kernel, reason);
    }
    const PendingConfig saved = gConfig;
    waitAll();
    gConfig = saved;
    return true;
}

bool takeCooperative() { return gConfig.set && gConfig.cooperative; }

int takeDevice() {   // w31gy
    if (deviceTotal() == 1) return 0;
    return gConfig.set && gConfig.stream && gConfig.stream->device != deviceNow ? -1 : deviceNow;
}

bool takeConfig(dim3* grid, dim3* block, size_t* sharedMem) {
    if (!gConfig.set) return false;
    *grid = gConfig.grid;
    *block = gConfig.block;
    *sharedMem = gConfig.sharedMem;
    gConfig.set = false;
    return true;
}

void error(cudaError_t e, const char* message) { fail(e, "%s", message); }

// The CPU runner's threads call these while the program may hold `lock` and wait for them (retire),
// so they must not take it.
void setSticky(cudaError_t e) { st().sticky = st().lastError = e; }

void* enqueued(const char* kernel, int device) {
    State& s = st();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    Pending p{s.nextSeq++, nullptr, std::make_shared<Completion>(), kernel};
    p.device = device;
    void* record = p.done.get();   // kept alive by the queue entry until retire() has seen it finish
    s.pending.push_back(std::move(p));
    return record;
}

void finished(void* record) {
    {
        std::lock_guard<std::mutex> g(gCpuMutex);
        static_cast<Completion*>(record)->doneAt = nowSeconds();
    }
    gCpuDone.notify_all();
}

void markDeviceHeapUseAtLaunch() {
    std::lock_guard<std::mutex> l(deviceHeapLock());
    deviceHeapUsed() = true;
}

bool noteLaunch(const char* kernel, bool mayUseDeviceHeap) {
    State& s = st();
    ensureDevice();
    std::lock_guard<std::recursive_mutex> g(s.lock);
#if defined(__APPLE__)
    if (!s2c::disk::store().check()) {
        writeStatus("cpu", std::string(programName()) + ": " + kernel);
        fail(cudaErrorLaunchFailure, "kernel launch: %s", s2c::disk::store().error_.c_str());
        return false;
    }
#endif
    if (s.lastKernel != kernel) {
        writeStatus("cpu", std::string(programName()) + ": " + kernel);
        s.lastKernel = kernel;
    }
    if (mayUseDeviceHeap) markDeviceHeapUseAtLaunch();
    return true;
}

}  // namespace cpu

// Runs during static initialization, so it must not touch Metal: the memory is page-aligned host memory
// that ensureDevice() later wraps in a Metal buffer without copying (same address for host and kernels).
void* deviceGlobalBytes(size_t size, const void* init) {
    size_t page = pageSize(), len = (size + page - 1) / page * page;
    void* p = alignedAlloc(len);
    if (!p) {
        std::fprintf(stderr, "[ssd2cuda] out of memory for a __device__ variable\n");
        std::abort();
    }
    std::memset(p, 0, len);
    if (init) std::memcpy(p, init, size);
    State& s = st();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    State::Global global{p, len, {}};
    if (init) global.initial.assign(static_cast<const uint8_t*>(init), static_cast<const uint8_t*>(init) + size);
    s.globals.push_back(std::move(global));
#if S2C_METAL
    if (s.device) {
        if (MTL::Buffer* b = s.device->newBuffer(p, len, MTL::ResourceStorageModeShared, nullptr))
            s.buffers[reinterpret_cast<uintptr_t>(p)] = {b, len};
    } else
#endif
    {
        s.pendingGlobals.push_back({p, len});
    }
    return p;
}

void* deviceGlobalCopies(size_t size, const void* init, int devices) {   // w31gy: CPU mode only (s2cc -devices=N)
    const size_t stride = deviceStride(size), len = stride * size_t(devices);
    char* p = static_cast<char*>(alignedAlloc(len));
    if (!p) {
        std::fprintf(stderr, "[ssd2cuda] out of memory for a __device__ variable\n");
        std::abort();
    }
    std::memset(p, 0, len);
    State::Global global{p, len, {}, devices};
    if (init) {
        for (int i = 0; i < devices; ++i) std::memcpy(p + stride * size_t(i), init, size);
        global.initial.assign(static_cast<const uint8_t*>(init), static_cast<const uint8_t*>(init) + size);
    }
    State& s = st();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    s.globals.push_back(std::move(global));
    return p;
}

struct Launch::Impl {
    struct Arg {
        enum Kind { Pointer, Value, Constant, Printf, EmuErr } kind;
        const void* p;
        std::vector<uint8_t> bytes;
    };
    std::string kernel, signature;
    std::string pretty, templateParams;   // empty for non-template kernels
    PendingConfig cfg;
    std::vector<Arg> args;
    bool warp32 = false;
    bool apart = false;      // no thread works with another of its block (s2cc): a big block may be split
    bool coarse = false;     // w15v: s2cc wrote an S2C_COARSEN version (one GPU thread runs several of the block's threads)
    bool launched = false;   // run() got as far as sending the work (or recording it in a capture)
    bool clock = false;      // w12: the kernel reads clock(): one more column of threadgroups for the ticker (s2cc)
    bool hostWait = false;   // w15i: the kernel spins on a value the host writes later (s2cc)
    bool cpuFallback = false;        // w12: s2cc made a CPU version that may stand in when this GPU cannot build the kernel
    mutable bool fellBack = false;   // w12: it could not: run() did nothing, and the CPU version runs (fallBackToCpu)
    mutable std::string fallbackWhy;
    size_t printfWords = 1 << 20;   // 4 MB, like CUDA's default printf FIFO
};

static std::string gpuNamesText(const char* pretty, const char* names) {
    std::string s(pretty);
    const size_t list = s.rfind(" [");
    if (list == std::string::npos) return s;
    auto word = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    std::string out = s.substr(0, list);
    for (size_t i = list; i < s.size();) {
        if (s[i] == '\'') {   // a character
            size_t e = i + 1;
            while (e < s.size() && s[e] != '\'') e += s[e] == '\\' ? 2 : 1;
            e = e < s.size() ? e + 1 : s.size();
            out.append(s, i, e - i);
            i = e;
            continue;
        }
        if (!word(s[i])) { out += s[i++]; continue; }
        size_t e = i;
        while (e < s.size() && word(s[e])) ++e;
        std::string w = s.substr(i, e - i);
        const bool inside = i >= 2 && s[i - 1] == ':' && s[i - 2] == ':', name = s.compare(e, 3, " = ") == 0;   // name: T of "T = "
        for (const char* n = names; !name && *n;) {
            std::string own, gpu;
            while (*n && *n != '=') own += *n++;
            if (*n) ++n;
            while (*n && *n != ';') gpu += *n++;
            if (*n) ++n;
            if (own != w) continue;
            if (gpu[0] != ':' || !inside) w = gpu;
            break;
        }
        out += w;
        i = e;
    }
    return out;
}
const char* gpuNames(const char* pretty, const char* names) {
    static thread_local std::string text;   // Launch copies it at once
    text = gpuNamesText(pretty, names);
    return text.c_str();
}

Launch::Launch(const char* kernel, const char* signature, const char* prettyFunction, const char* templateParams)
    : impl(new Impl{kernel, signature, prettyFunction ? prettyFunction : "", templateParams ? templateParams : "", gConfig, {}}) {
    gConfig.set = false;
}

Launch::~Launch() { delete impl; }

void Launch::ptr(const volatile void* p) { impl->args.push_back({Impl::Arg::Pointer, const_cast<const void*>(p), {}}); }

void Launch::val(const void* data, size_t size) {
    const uint8_t* b = static_cast<const uint8_t*>(data);
    impl->args.push_back({Impl::Arg::Value, nullptr, std::vector<uint8_t>(b, b + size)});
}

void Launch::warp32() { impl->warp32 = true; }
void Launch::threadsApart() { impl->apart = true; }
void Launch::coarsenable() { impl->coarse = true; }   // w15v

bool Launch::configAgain() {
    if (!impl->launched) return false;   // run() reported why
    // A graph would replay the second part even after the first part failed, so a split kernel is not recorded.
    if (captureUnsupported(impl->cfg.stream, "a kernel split at grid.sync")) return false;
    if ((impl->cfg.stream ? cudaStreamSynchronize(impl->cfg.stream) : cudaDeviceSynchronize()) != cudaSuccess)
        return false;   // the first part failed on the GPU: the error stays for the program to see
    gConfig = impl->cfg;
    return true;
}

void Launch::clockTicker() { impl->clock = true; }
void Launch::waitsForHost() { impl->hostWait = true; }
void Launch::cpuFallback() {
    const char* no = std::getenv("SSD2CUDA_NO_CPU_FALLBACK");
    impl->cpuFallback = !(no && std::strcmp(no, "1") == 0);
}
// w12: the kernel could not be built for this GPU: wait for the work before it, give its configuration back to the CPU
// version (which s2cc calls next, then waits for it), and say so once for each kernel.
bool Launch::fallBackToCpu() {
    if (!impl->fellBack) return false;
    static std::set<std::string> told;
    if (told.insert(impl->kernel).second)
        std::fprintf(stderr, "[ssd2cuda] %s runs on the CPU: this GPU could not build it (%s)\n", impl->kernel.c_str(), impl->fallbackWhy.c_str());
    waitAll();
    gConfig = impl->cfg;
    return true;
}
// w12: cycles per tick of the clock() ticker, measured after each launch that has one (1 GHz clock, see clockRate)
static std::atomic<uint32_t> gClockScale{200};

void Launch::printfBuffer(bool output) {
    impl->args.push_back({Impl::Arg::Printf, nullptr, {}});
    if (!output) impl->printfWords = 256;   // only loop-limit messages, each printed once
}
// MacBook 2026-12-09: a kernel with warp operations and no printf buffer of its own. Only a build with the warp
// emulation (S2C_WARP_EMU) has this parameter: there a small printf buffer is bound to it, where a wait that ran out
// is reported (s2cc's format 0); elsewhere nothing is bound.
void Launch::emuErrBuffer() {
    impl->args.push_back({Impl::Arg::EmuErr, nullptr, {}});
    impl->printfWords = 256;
}

void Launch::constant(const void* data, size_t size) {
    const uint8_t* b = static_cast<const uint8_t*>(data);
    impl->args.push_back({Impl::Arg::Constant, nullptr, std::vector<uint8_t>(b, b + size)});
}

/// Template arguments from a __PRETTY_FUNCTION__ such as "void k(float *) [T = float, N = 256]",
/// in the order of `names` ("T,N").
#if S2C_METAL
static std::vector<std::string> templateArgs(const std::string& pretty, const std::string& names) {
    std::vector<std::string> values;
    size_t open = pretty.rfind(" [");
    if (open == std::string::npos) return values;
    std::string list = pretty.substr(open + 2, pretty.size() - open - 3);
    std::map<std::string, std::string> byName;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i <= list.size(); ++i) {
        if (i < list.size() && (list[i] == '<' || list[i] == '(')) ++depth;
        else if (i < list.size() && (list[i] == '>' || list[i] == ')')) --depth;
        else if (i == list.size() || (list[i] == ',' && depth == 0)) {
            std::string item = list.substr(start, i - start);
            size_t eq = item.find(" = ");
            if (eq != std::string::npos) {
                std::string n = item.substr(0, eq);
                n.erase(0, n.find_first_not_of(' '));
                byName[n] = item.substr(eq + 3);
            }
            start = i + 1;
        }
    }
    size_t s = 0;
    while (s <= names.size()) {
        size_t c = names.find(',', s);
        std::string n = names.substr(s, c == std::string::npos ? std::string::npos : c - s);
        std::string v = byName[n];
        // Metal spellings of a few C++ type names
        v = std::regex_replace(v, std::regex(R"(\bunsigned long long\b|\bunsigned long\b)"), "ulong");
        v = std::regex_replace(v, std::regex(R"(\blong long\b)"), "long");
        v = std::regex_replace(v, std::regex(R"(\bunsigned int\b)"), "uint");
        v = std::regex_replace(v, std::regex(R"(\bunsigned char\b)"), "uchar");
        v = std::regex_replace(v, std::regex(R"(\blong double\b|\bdouble\b)"), "s2c_f64");   // w15t: Metal has no double
        v = std::regex_replace(v, std::regex(R"(\bunsigned short\b)"), "ushort");
        // Metal reserves names like uint8 for future vector types; s2cc renames such user types the same way.
        v = std::regex_replace(v, std::regex(R"(\b(bool|char|uchar|short|ushort|int|uint|long|ulong|float)(8|16)\b)"), "s2c_$1$2");
        // MacBook v25: CUDA's 3-element vectors are Metal's packed types in the GPU code (12 bytes, as on the host)
        v = std::regex_replace(v, std::regex(R"((^|[^\w:.])((?:float|int|uint|char|uchar|short|ushort)3)\b)"), "$1packed_$2");
        values.push_back(v);
        if (c == std::string::npos) break;
        s = c + 1;
    }
    return values;
}

#if S2C_METAL
/// MacBook 2026-12-09 (fields_20261209/intel_fail): the Intel Iris Pro of a MacBookPro11,5 under macOS 14 (Metal family
/// Mac1 only) stops with "Compiler encountered an internal error" on simd_ballot, simd_active_threads_mask, simd_any,
/// simd_all and simd_sum, and builds simd_shuffle only for 16-wide SIMD groups. So every warp kernel failed there, the
/// first at once and each later one after about 30 s. Asks once per device, with a small kernel that uses what the
/// prelude's warp functions use, whether this GPU builds them. The width of each warp kernel is still checked at launch.
static bool gpuBuildsWarpOps(std::string& why) {
    State& s = st();
    if (s.warpOps < 0) {
        static const char* src =
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void s2c_warp_probe(device uint* out [[buffer(0)]], uint t [[thread_position_in_threadgroup]],\n"
            "                           uint lane [[thread_index_in_simdgroup]]) {\n"
            "    uint m = uint(static_cast<simd_vote::vote_t>(simd_active_threads_mask()));\n"
            "    uint b = uint(static_cast<simd_vote::vote_t>(simd_ballot((t & 1u) != 0u)));\n"
            "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    out[t] = simd_shuffle(t, ushort(lane ^ 1u)) + m + b;\n"
            "}\n";
        NS::Error* err = nullptr;
        MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
        MTL::Library* lib = s.device->newLibrary(nsstr(src), opts, &err);
        opts->release();
        MTL::Function* fn = lib ? lib->newFunction(nsstr("s2c_warp_probe")) : nullptr;
        MTL::ComputePipelineState* p = fn ? s.device->newComputePipelineState(fn, &err) : nullptr;
        s.warpOps = p ? 1 : 0;
        if (p) s.warpWidth = int(p->threadExecutionWidth());
        if (!p) s.warpOpsWhy = err ? err->localizedDescription()->utf8String() : "the test kernel did not build";
        if (p) p->release();
        if (fn) fn->release();
        if (lib) lib->release();
    }
    why = s.warpOpsWhy;
    return s.warpOps == 1;
}
#endif

/// Returns the pipeline for this launch, instantiating template kernels on first use. With
/// `maxThreads` > 0 the kernel is compiled with [[max_total_threads_per_threadgroup(maxThreads)]],
/// which lets the Metal compiler choose a layout that fits bigger blocks.
/// With `split` > 1 the kernel takes each block as that many threadgroups (S2C_SPLIT; `block` is the block's size). With
/// `quiet`, a kernel the GPU refuses only returns nullptr: the caller has another way.
// w12: kernels this GPU could not build, kept between runs in ~/Library/Caches/ssd2cuda/refused-pipelines.txt
// (one line each: key, a tab, why). Delete the file to try them on the GPU again.
static std::string refusedFile() {
    const char* home = std::getenv("HOME");
    if (!home || !*home) return "/dev/null/refused-pipelines.txt";   // cannot be opened: without a home nothing is kept (/tmp is shared)
    return std::string(home) + "/Library/Caches/ssd2cuda/refused-pipelines.txt";
}
static bool refusedOnDisk(const std::string& key, std::string* why) {
    std::FILE* f = std::fopen(refusedFile().c_str(), "r");
    if (!f) return false;
    char line[4096];
    bool found = false;
    while (!found && std::fgets(line, sizeof line, f)) {
        std::string l(line);
        if (!l.empty() && l.back() == '\n') l.pop_back();
        size_t tab = l.find('\t');
        if (tab != std::string::npos && l.compare(0, tab, key) == 0) { *why = l.substr(tab + 1); found = true; }
    }
    std::fclose(f);
    return found;
}
static void rememberRefused(const std::string& key, const std::string& why) {
    std::string dir = refusedFile();
    dir.resize(dir.rfind('/'));
    std::string parent = dir.substr(0, dir.rfind('/'));
    mkdir(parent.substr(0, parent.rfind('/')).c_str(), 0755);   // w12: Library, for a HOME without one
    mkdir(parent.c_str(), 0755);
    mkdir(dir.c_str(), 0755);
    if (key.empty()) return;   // w12: only the folder (rememberSlow)
    if (std::FILE* f = std::fopen(refusedFile().c_str(), "a")) {
        std::string w = why;
        for (char& c : w) if (c == '\n' || c == '\t') c = ' ';
        std::fprintf(f, "%s\t%s\n", key.c_str(), w.c_str());
        std::fclose(f);
    }
}

// w12: the first line of the Metal code names the .cu file ("// Generated by s2cc from <path>. Do not edit."); the
// app gives every job a place of its own, so the refusals on disk leave it out (MacBook app, Intel, dbl1, 2026-12-10).
static std::string withoutGeneratedLine(const char* src) {
    std::string t(src);
    if (t.compare(0, 25, "// Generated by s2cc from") == 0) {
        size_t nl = t.find('\n');
        t.erase(0, nl == std::string::npos ? t.size() : nl + 1);
    }
    return t;
}
// w12: how long a kernel that can run on the CPU waits for the GPU's compiler (SSD2CUDA_COMPILE_LIMIT seconds; 0 waits
// as long as it takes). By default 30 s when the GohanKuuda app runs the program (it gives every job
// GOHANKUUDA_MEM_BUDGET, and 60 s for the whole run), else 0. A first kernel of doubles took 176 s to build on the iMac's
// Intel GPU (and then Metal kept it), and the MacBook's Intel Iris Pro took about 90 s to give up on one.
static double compileLimitSeconds() {
    const double byDefault = std::getenv("GOHANKUUDA_MEM_BUDGET") ? 30.0 : 0.0;
    const char* v = std::getenv("SSD2CUDA_COMPILE_LIMIT");
    if (!v || !*v) return byDefault;
    char* end = nullptr;
    double d = std::strtod(v, &end);
    return end != v && d >= 0 ? d : byDefault;
}
// Kernels whose build took longer than the limit: looked at only while there is a limit (beside refused-pipelines.txt).
static std::string slowFile() {
    std::string f = refusedFile();
    return f.substr(0, f.rfind('/')) + "/slow-pipelines.txt";
}
static bool slowOnDisk(const std::string& key) {
    std::FILE* f = std::fopen(slowFile().c_str(), "r");
    if (!f) return false;
    char line[4096];
    bool found = false;
    while (!found && std::fgets(line, sizeof line, f)) {
        std::string l(line);
        size_t tab = l.find('\t');
        found = tab != std::string::npos && l.compare(0, tab, key) == 0;
    }
    std::fclose(f);
    return found;
}
static void rememberSlow(const std::string& key, double limit) {
    rememberRefused("", "");   // makes the folder
    if (std::FILE* f = std::fopen(slowFile().c_str(), "a")) {
        std::fprintf(f, "%s\tmore than %g s\n", key.c_str(), limit);
        std::fclose(f);
    }
}

static MTL::ComputePipelineState* pipelineFor(const Launch::Impl& L, std::string& fnName, size_t maxThreads,
                                              const State::Unit** unit, int simdWidth, size_t emuThreads = 0,
                                              size_t split = 0, dim3 block = dim3(1, 1, 1), bool quiet = false,
                                              bool emuDevice = false, size_t coarsen = 0, bool farW31gx = false) {
    State& s = st();
    std::string instantiation, whyNoLibrary;
    fnName = L.kernel;
    if (!L.templateParams.empty()) {
        std::vector<std::string> args = templateArgs(L.pretty, L.templateParams);
        std::string argList, sig = L.signature;
        fnName += "__";
        size_t n0 = 0;
        std::string arrayTypes;
        for (const std::string& written : args) {
            std::string v = written;
            {   // w17s: an array type (curandDirectionVectors32_t is uint[32]): `device uint[32]*` is not C++, so by a name
                static const std::regex arrayType(R"(^(.*[^\s\]])\s*((?:\[\d+\])+)$)");
                std::smatch m;
                if (std::regex_match(written, m, arrayType)) {
                    v = "__s2c_array_";
                    for (char c : written) v += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
                    const std::string decl = "typedef " + m[1].str() + " " + v + m[2].str() + ";\n";
                    if (arrayTypes.find(decl) == std::string::npos) arrayTypes += decl;
                }
            }
            argList += (argList.empty() ? "" : ", ") + v;
            for (char c : written) fnName += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
            fnName += '_';
            size_t n1 = L.templateParams.find(',', n0);
            std::string name = L.templateParams.substr(n0, n1 == std::string::npos ? std::string::npos : n1 - n0);
            sig = std::regex_replace(sig, std::regex("\\b" + name + "\\b"), v);
            n0 = n1 + 1;
        }
        instantiation = "\n" + arrayTypes + "template [[host_name(\"" + fnName + "\")]] kernel void " + L.kernel + "<" + argList + ">(" + sig + ");\n";
    }
    for (const State::Unit& u : s.units)
        if (std::strstr(u.source, ("kernel void " + L.kernel + "(").c_str())) *unit = &u;
    if (!*unit) {
        fail(cudaErrorLaunchFailure, "kernel %s not found in the translated Metal code", L.kernel.c_str());
        return nullptr;
    }
    std::string key = fnName + (maxThreads ? "#" + std::to_string(maxThreads) : "") + (L.warp32 ? "w" : "") + (simdWidth ? "s" + std::to_string(simdWidth) : "") + (emuThreads ? "e" + std::to_string(emuThreads) : "")
        + (split ? "p" + std::to_string(split) + "_" + std::to_string(block.x) + "x" + std::to_string(block.y) + "x" + std::to_string(block.z) : "")
        + (emuDevice ? "d" : "") + (farW31gx ? "f" : "")
        + (coarsen ? "c" + std::to_string(coarsen) + "_" + std::to_string(block.x) + "x" + std::to_string(block.y) + "x" + std::to_string(block.z) : "");
    if (MTL::ComputePipelineState* p = s.pipelines[key]) return p;
    auto refused = s.refusedPipelines.find(key);
    if (refused != s.refusedPipelines.end()) {   // this GPU refused it before: say so again without asking again
        if (L.cpuFallback) { L.fellBack = true; L.fallbackWhy = refused->second.second; return nullptr; }   // w12
        if (!quiet) fail(refused->second.first, "%s", refused->second.second.c_str());
        return nullptr;
    }
    // w12: refusals of earlier runs on this GPU (the MacBook's Intel Iris Pro took 476 s to give up on one kernel)
    const std::string diskKey = std::string(s.device->name()->utf8String()) + "|" + key + "|" +
                                std::to_string(std::hash<std::string>()(withoutGeneratedLine((*unit)->source) + instantiation));
    if (L.cpuFallback) {
        std::string why;
        if (refusedOnDisk(diskKey, &why)) {
            s.refusedPipelines[key] = {cudaErrorLaunchFailure, why};
            L.fellBack = true;
            L.fallbackWhy = why + ", in an earlier run";
            return nullptr;
        }
    }

    const State::Unit& u = **unit;
    MTL::Function* fn = nullptr;
    if (instantiation.empty() && !maxThreads && !L.warp32 && !split && !coarsen && !farW31gx) {
        if (u.library) fn = u.library->newFunction(nsstr(L.kernel.c_str()));
    } else {
        std::string prefix = loopLimitDefine();
        if (farW31gx) prefix += "#define S2C_GUARD_FAR 1\n";
        if (maxThreads) prefix += "#define S2C_MAXTHREADS [[max_total_threads_per_threadgroup(" + std::to_string(maxThreads) + ")]]\n";
        if (L.warp32 && !emuThreads) prefix += "#define S2C_WARP32 1\n";   // tile sync() becomes a SIMD-group barrier
        if (emuThreads) prefix += "#define S2C_WARP_EMU " + std::to_string(emuThreads) + "u\n";   // warp operations without SIMD groups
        if (emuThreads && emuDevice) prefix += "#define S2C_WARP_EMU_DEVICE 1\n";   // ...with their scratch in device memory
        // The emulation on a GPU whose SIMD groups are 64 lanes that run in step (AMD; SSD2CUDA_WARP_EMU=1): a wait may ask
        // whether the lane it waits for runs beside it (s2cc's __s2c_asleep).
        // (Asked here: when SSD2CUDA_WARP_EMU=1 forces the emulation, the launch never asks gpuBuildsWarpOps, and the first
        // w10 never defined it: deep/mb17_first, amdemu still 14 s.)
        std::string whyNot;
        if (emuThreads && gpuBuildsWarpOps(whyNot) && s.warpWidth == 64) prefix += "#define S2C_WARP_EMU_WAVE 64u\n";
        if (simdWidth) prefix += "#define S2C_SIMD_WIDTH " + std::to_string(simdWidth) + "u\n";
        if (coarsen) prefix += "#define S2C_COARSEN " + std::to_string(coarsen) + "u\n#define S2C_CO_BX " + std::to_string(block.x) +
                               "u\n#define S2C_CO_BY " + std::to_string(block.y) + "u\n#define S2C_CO_BZ " + std::to_string(block.z) + "u\n";   // w15v
        if (split) prefix += "#define S2C_SPLIT " + std::to_string(split) + "u\n#define S2C_SPLIT_BX " + std::to_string(block.x) +
                             "u\n#define S2C_SPLIT_BY " + std::to_string(block.y) + "u\n#define S2C_SPLIT_BZ " + std::to_string(block.z) + "u\n";
        if (MTL::Library* lib = compileLibrary(prefix + u.source + instantiation, u.cuFile, L.cpuFallback ? &whyNoLibrary : nullptr)) {
            fn = lib->newFunction(nsstr(fnName.c_str()));
            lib->release();
        }
    }
    if (!fn && L.cpuFallback) {   // w17e: until now the launch was an error, and a program that does not look went on without it
        if (whyNoLibrary.empty()) whyNoLibrary = "it is not in the translated Metal code";
        s.refusedPipelines[key] = {cudaErrorLaunchFailure, whyNoLibrary};
        L.fellBack = true;
        L.fallbackWhy = whyNoLibrary;
        return nullptr;
    }
    if (!fn) {
        fail(cudaErrorLaunchFailure, "kernel %s not found in the translated Metal code", fnName.c_str());
        return nullptr;
    }
    NS::Error* err = nullptr;
    MTL::ComputePipelineState* p = nullptr;
    const char* testRefuse = std::getenv("SSD2CUDA_TEST_REFUSE");   // w12: a test of the CPU fallback
    if (testRefuse && L.kernel == testRefuse) {
        if (L.cpuFallback) { L.fellBack = true; L.fallbackWhy = "SSD2CUDA_TEST_REFUSE"; }
        else fail(cudaErrorLaunchFailure, "could not prepare kernel %s: SSD2CUDA_TEST_REFUSE", fnName.c_str());
        fn->release();
        return nullptr;
    }
    std::string asyncWhy;
    double limit = L.cpuFallback ? compileLimitSeconds() : 0.0;
    // w12: a kernel that built too slowly in an earlier run gets 5 s (Metal may have kept it since: then it is quick)
    bool slowBefore = false;
    if (limit > 5.0 && slowOnDisk(diskKey)) { limit = 5.0; slowBefore = true; }
    if (limit > 0) {   // w12: wait for the compiler at most `limit` seconds
        struct Wait { std::mutex m; std::condition_variable cv; bool done = false; MTL::ComputePipelineState* p = nullptr; std::string why; };
        auto w = std::make_shared<Wait>();
        s.device->newComputePipelineState(fn, [w](MTL::ComputePipelineState* q, NS::Error* e) {
            std::lock_guard<std::mutex> g(w->m);
            if (q) w->p = q->retain();
            else w->why = e ? e->localizedDescription()->utf8String() : "unknown error";
            w->done = true;
            w->cv.notify_all();
        });
        std::unique_lock<std::mutex> g(w->m);
        if (!w->cv.wait_for(g, std::chrono::duration<double>(limit), [&] { return w->done; })) {
            g.unlock();   // the compiler goes on in the background; its answer is dropped (fn stays with it)
            char why[200];
            std::snprintf(why, sizeof why, "the GPU's compiler took more than %g s (SSD2CUDA_COMPILE_LIMIT)%s", limit,
                          slowBefore ? ", as in an earlier run" : "");
            s.refusedPipelines[key] = {cudaErrorLaunchFailure, why};
            L.fellBack = true;
            L.fallbackWhy = why;
            if (!slowBefore) rememberSlow(diskKey, limit);
            return nullptr;
        }
        p = w->p;
        asyncWhy = w->why;
    } else {
        p = s.device->newComputePipelineState(fn, &err);
    }
    fn->release();
    if (!p) {
        std::string why = !asyncWhy.empty() ? asyncWhy : err ? err->localizedDescription()->utf8String() : "unknown error";
        // w31gx: the compiler of the iMac's Intel GPU stops ("Compiler encountered an internal error") where it worked out
        // a loop's sum in 33-bit integers (libigc's PeepholeTypeLegalizer): once more, with loops it leaves alone
        if (!farW31gx && why.find("internal error") != std::string::npos && std::strstr(u.source, "S2C_GUARD_ALL((")) {
            const Launch::Impl before = L;
            const State::Unit* sameUnit = nullptr;
            std::string sameName;
            if (MTL::ComputePipelineState* q = pipelineFor(L, sameName, maxThreads, &sameUnit, simdWidth, emuThreads, split, block, true, emuDevice, coarsen, true))
                return s.pipelines[key] = q;
            L.fellBack = before.fellBack;
            L.fallbackWhy = before.fallbackWhy;
        }
        // The compiler accepted a Metal function that this GPU's driver does not have: atomic_thread_fence on the
        // iMac's Intel GPU (build/probe_fence). Nothing can stand in for it, so the kernel cannot run here.
        char msg[1024];
        cudaError_t e = cudaErrorLaunchFailure;
        if (why.find("AIR builtin function") != std::string::npos) {
            e = cudaErrorNotSupported;
            std::snprintf(msg, sizeof msg, "%s cannot run on this GPU: its driver lacks a Metal function the kernel needs, such as atomic_thread_fence (%s) (it runs on the CPU with SSD2CUDA_DEVICE=cpu)",
                          fnName.c_str(), why.c_str());
        } else if (emuThreads && why.find("internal error") == std::string::npos) {
            // The MacBook's GPUs refuse here a kernel whose threadgroup memory does not fit ("Compilation failed"), before
            // the check in cudaLaunchKernel can say so (fields_20261209/warpemu/deep/mb9, emu_bigblock b2).
            const size_t emuBytes = (size_t(emuThreads) + (emuThreads + 31u) / 32u + 1u) * 24u;
            std::snprintf(msg, sizeof msg, "could not prepare kernel %s: %s (warp operations without SIMD groups take %zu bytes of threadgroup memory for a block of %zu threads, beside the kernel's own __shared__ memory; this GPU has %lu)",
                          fnName.c_str(), why.c_str(), emuBytes, emuThreads, (unsigned long)s.device->maxThreadgroupMemoryLength());
        } else {
            std::snprintf(msg, sizeof msg, "could not prepare kernel %s: %s", fnName.c_str(), why.c_str());
        }
        s.refusedPipelines[key] = {e, msg};
        if (L.cpuFallback) {   // w12
            L.fellBack = true;
            L.fallbackWhy = why;
            rememberRefused(diskKey, why);
            return nullptr;
        }
        if (!quiet) fail(e, "%s", msg);
        return nullptr;
    }
    return s.pipelines[key] = p;
}
#endif

/// Prints the records a kernel wrote to the printf buffer: [format id, values...] (see s2cc's rewritePrintf).
/// Returns cudaErrorAssert if one was a failed device-side assert (s2cc starts its format with
/// S2C_ASSERT), or cudaErrorLaunchTimeout if a loop hit S2C_LOOP_LIMIT (format starts with
/// S2C_LOOPLIMIT; printed once per loop, however many threads hit it). Those messages go to stderr.
cudaError_t printRecords(const uint32_t* w, const char* const* formats) {
    cudaError_t result = cudaSuccess;
    uint32_t used = w[0], cap = w[1], count = 0;
    while (formats && formats[count]) ++count;
    std::set<uint32_t> loopsReported;
    bool onlyLoops = true;
    for (uint32_t i = 0; i < used && i < cap;) {
        uint32_t id = w[2 + i++];
        if (id >= count) break;   // a record that did not fit
        if (id == 0 && (i + 2 > cap || w[2 + i + 1] == 0)) break;   // w25fmt: room that nothing was written to (format 0 ends with a mask, never 0)
        const char* fmt = formats[id];
        static const char kAssert[] = "S2C_ASSERT", kLoop[] = "S2C_LOOPLIMIT";
        bool isLoop = std::strncmp(fmt, kLoop, sizeof kLoop - 1) == 0;
        bool isAssert = isLoop || std::strncmp(fmt, kAssert, sizeof kAssert - 1) == 0;
        onlyLoops &= isLoop;
        bool repeated = isLoop && !loopsReported.insert(id).second;
        if (isLoop) {
            result = cudaErrorLaunchTimeout;
            fmt += sizeof kLoop - 1;
        } else if (isAssert) {
            if (result == cudaSuccess) result = cudaErrorAssert;
            fmt += sizeof kAssert - 1;
        }
        const uint32_t* v = w + 2 + i;
        size_t k = 0;
        std::string out;
        for (const char* p = fmt; *p;) {
            if (*p != '%') { out += *p++; continue; }
            if (p[1] == '%') { out += '%'; p += 2; continue; }
            std::string spec = "%";
            ++p;
            while (*p && std::strchr("-+ #0", *p)) spec += *p++;
            auto number = [&] {
                if (*p == '*') { spec += std::to_string(int(v[k++])); ++p; }
                else while (std::isdigit(static_cast<unsigned char>(*p))) spec += *p++;
            };
            number();
            if (*p == '.') { spec += *p++; number(); }
            std::string len;
            while (*p && std::strchr("hlLzjt", *p)) len += *p++;
            bool wide = len.find('l') != std::string::npos || len == "z" || len == "j" || len == "t";
            char c = *p ? *p++ : 0;
            char buf[512] = "";
            if (c && std::strchr("di", c)) {
                if (wide) { long long x = (long long)(v[k] | (uint64_t)v[k + 1] << 32); k += 2; std::snprintf(buf, sizeof buf, (spec + "ll" + c).c_str(), x); }
                else std::snprintf(buf, sizeof buf, (spec + c).c_str(), int(v[k++]));
            } else if (c && std::strchr("uxXo", c)) {
                if (wide) { unsigned long long x = v[k] | (uint64_t)v[k + 1] << 32; k += 2; std::snprintf(buf, sizeof buf, (spec + "ll" + c).c_str(), x); }
                else std::snprintf(buf, sizeof buf, (spec + c).c_str(), v[k++]);
            } else if (c == 'c') {
                std::snprintf(buf, sizeof buf, (spec + c).c_str(), int(v[k++]));
            } else if (c && std::strchr("fFeEgGaA", c)) {
                if (wide) {   // w12: s2cc marks a double (double mode) with l: two words, low first
                    uint64_t b = v[k] | (uint64_t)v[k + 1] << 32;
                    k += 2;
                    double d;
                    std::memcpy(&d, &b, sizeof d);
                    std::snprintf(buf, sizeof buf, (spec + c).c_str(), d);
                } else {
                    float f;
                    std::memcpy(&f, &v[k++], sizeof f);
                    std::snprintf(buf, sizeof buf, (spec + c).c_str(), double(f));
                }
            }
            out += buf;
        }
        i += uint32_t(k);
        if (repeated) continue;
        if (isAssert) std::fflush(stdout);   // keep assert messages in order with the program's own output
        std::fputs(out.c_str(), isAssert ? stderr : stdout);
    }
    if (w[cap + 2] != 0 && result != cudaErrorLaunchTimeout) {   // w25lim: a wait ran out, and its record did not fit
        std::fprintf(stderr, "[ssd2cuda] a wait on the GPU ran out, so it was stopped; this kernel's results are not right\n");
        result = cudaErrorLaunchTimeout;
    }
    if (w[cap + 7] != 0 && result == cudaSuccess) {   // w27/w29: a failed assert whose record did not fit (a wait that ran out, 702, comes first)
        std::fprintf(stderr, "[ssd2cuda] a device-side assert failed, but its message did not fit in the printf buffer\n");
        result = cudaErrorAssert;
    }
    if (used > cap && !onlyLoops) std::fprintf(stderr, "[ssd2cuda] device printf buffer full; some output was dropped\n");
    std::fflush(stdout);
    return result;
}

void Launch::run() {
    State& s = st();
    std::lock_guard<std::recursive_mutex> guard(s.lock);
    const char* name = impl->kernel.c_str();
    if (!impl->cfg.set) {
        fail(cudaErrorInvalidConfiguration, "%s was called without a <<<grid, block>>> launch configuration", name);
        return;
    }
    // Stream capture: the launch (its configuration and copies of its arguments) is recorded and replayed later.
    if (impl->cfg.stream) {
        Impl copy = *impl;
        if (captured(impl->cfg.stream, cudaGraphNodeTypeKernel, [copy](cudaStream_t to) {
                Launch again(copy.kernel.c_str(), copy.signature.c_str(), nullptr, nullptr);
                *again.impl = copy;
                again.impl->cfg.stream = to;
                again.run();
                return cudaSuccess;
            })) {
            impl->launched = true;
            return;
        }
    }
    if (!ensureDevice()) return;
#if defined(__APPLE__)
    if (!s2c::disk::store().check()) {
        writeStatus("gpu", std::string(programName()) + ": " + name);
        fail(cudaErrorLaunchFailure, "kernel launch: %s", s2c::disk::store().error_.c_str());
        return;
    }
#endif
    if (!s.device) {   // CPU mode, but s2cc made no CPU version of this kernel
        fail(cudaErrorNotSupported, "%s cannot run on the CPU yet (SSD2CUDA_DEVICE=cpu); see the s2cc message when it was built", name);
        return;
    }
#if S2C_METAL
    dim3 g = impl->cfg.grid, b = impl->cfg.block;
    if (!g.x || !g.y || !g.z || !b.x || !b.y || !b.z) {
        fail(cudaErrorInvalidConfiguration, "%s<<<(%u,%u,%u), (%u,%u,%u)>>>: grid and block sizes must be at least 1",
             name, g.x, g.y, g.z, b.x, b.y, b.z);
        return;
    }

    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    std::string fnName;
    const State::Unit* unit = nullptr;
    // Warp-level code needs Metal SIMD groups as wide as a CUDA warp (32), or twice that: a 64-wide group (AMD)
    // holds two warps, and the kernel is built again knowing it. On Intel GPUs the compiler picks 32 when the
    // kernel is declared for 1024-thread threadgroups, so warp kernels are built that way.
    // MacBook 2026-12-09 (fields_20261209/warpemu): a GPU that cannot build the SIMD-group functions (the Intel Iris Pro)
    // runs warp operations through threadgroup memory instead (S2C_WARP_EMU in the prelude), on any SIMD width, and
    // without [[max_total_threads_per_threadgroup]], which that GPU's compiler refuses even on an empty kernel.
    // SSD2CUDA_WARP_EMU=1 uses the emulation on any GPU (to check it).
    size_t threads = size_t(b.x) * b.y * b.z;
    std::string noWarp;
    const char* forceEmu = std::getenv("SSD2CUDA_WARP_EMU");
    const bool emu = impl->warp32 && ((forceEmu && std::strcmp(forceEmu, "1") == 0) || !gpuBuildsWarpOps(noWarp));
    MTL::ComputePipelineState* pipeline =
        pipelineFor(*impl, fnName, impl->warp32 && !emu ? s.device->maxThreadsPerThreadgroup().width : 0, &unit, 0, emu ? threads : 0,
                    0, dim3(1, 1, 1), emu);
    // The warp emulation's scratch (24 bytes for each thread of the block) goes to device memory when threadgroup memory has
    // no room for it beside the kernel's own __shared__ memory and the dynamic shared memory: the MacBook's GPUs refused
    // emu_bigblock b2 (1024 threads, 24 KB of its own; "Compilation failed"), the iMac's ("Thread group memory requested
    // is more than MAX allowed").
    bool emuDevice = false;
    const size_t sharedAsked = (impl->cfg.sharedMem + 15) / 16 * 16;
    if (emu && (!pipeline || pipeline->staticThreadgroupMemoryLength() + sharedAsked > s.device->maxThreadgroupMemoryLength())) {
        if (MTL::ComputePipelineState* p = pipelineFor(*impl, fnName, 0, &unit, 0, threads, 0, dim3(1, 1, 1), true, true)) {
            pipeline = p;
            emuDevice = true;
        } else if (!pipeline) {
            pipeline = pipelineFor(*impl, fnName, 0, &unit, 0, threads);   // says again why the first one was refused
        }
    }
    if (!pipeline) {   // (w12: with impl->fellBack, the CPU version runs instead: fallBackToCpu)
        pool->release();
        return;
    }
    size_t warpMaxThreads = impl->warp32 ? s.device->maxThreadsPerThreadgroup().width : 0;
    int simdWidth = 0;
    if (impl->warp32 && !emu && pipeline->threadExecutionWidth() == 64) {
        simdWidth = 64;
        pipeline = pipelineFor(*impl, fnName, warpMaxThreads, &unit, simdWidth);
        if (!pipeline) {
            pool->release();
            return;
        }
    }
    if (impl->warp32 && !emu && pipeline->threadExecutionWidth() != size_t(simdWidth ? simdWidth : 32)) {
        fail(cudaErrorLaunchFailure, "%s uses warp-level operations, but this GPU runs it with %lu-wide SIMD groups (a CUDA warp is 32)",
             fnName.c_str(), (unsigned long)pipeline->threadExecutionWidth());
        pool->release();
        return;
    }

    // CUDA allows 1024 threads per block; Metal's default limit for a kernel can be lower. Ask the
    // compiler for a version that fits the block before giving up. With the warp emulation too, on a GPU whose compiler
    // takes [[max_total_threads_per_threadgroup]] (SSD2CUDA_WARP_EMU=1 on the iMac: emu_stress's 1000- and 1024-thread
    // blocks were refused, 896 at most); the Intel Iris Pro's refuses it, so there the limit stays.
    // A kernel whose threads never work with one another (s2cc: Launch::threadsApart) has a second way: each block as
    // several threadgroups (S2C_SPLIT), when the compiler gives the kernel fewer threads than the block has. The Intel
    // Iris Pro's compiler stopped with an internal error on the 1024-thread version of a heavy kernel (emu_bigblock b3).
    const bool canSplit = impl->apart && !impl->warp32 && threads <= s.device->maxThreadsPerThreadgroup().width;
    if ((!emu || gpuBuildsWarpOps(noWarp)) && threads > pipeline->maxTotalThreadsPerThreadgroup() &&
        threads <= s.device->maxThreadsPerThreadgroup().width) {
        if (MTL::ComputePipelineState* big = pipelineFor(*impl, fnName, threads, &unit, simdWidth, emu ? threads : 0, 0, dim3(1, 1, 1), canSplit, emuDevice)) pipeline = big;
    }
    size_t split = 1, part = threads;   // threadgroups for each block, threads in each
    if (canSplit && threads > pipeline->maxTotalThreadsPerThreadgroup()) {
        const size_t most = pipeline->maxTotalThreadsPerThreadgroup();
        for (size_t k = (threads + most - 1) / most; k <= 64 && uint64_t(g.x) * k <= 0x7fffffffu; ++k) {
            const size_t each = (threads + k - 1) / k;
            MTL::ComputePipelineState* p = pipelineFor(*impl, fnName, 0, &unit, 0, 0, k, b, true);
            if (!p) break;
            if (each <= p->maxTotalThreadsPerThreadgroup()) { pipeline = p; split = k; part = each; break; }
        }
    }
    size_t coarsen = 0;   // w15v: logical threads for each GPU thread (S2C_COARSEN)
    const char* forceCoarse = std::getenv("SSD2CUDA_COARSEN_TEST");   // a test: use the version with K logical threads each
    const size_t forceK = forceCoarse ? std::strtoul(forceCoarse, nullptr, 10) : 0;
    if (!canSplit && impl->coarse && !impl->warp32 && !impl->clock &&
        (threads > pipeline->maxTotalThreadsPerThreadgroup() || (forceK > 1 && threads > 1)) && !std::getenv("SSD2CUDA_NO_COARSEN")) {
        const size_t most = pipeline->maxTotalThreadsPerThreadgroup();
        for (size_t k = std::max((threads + most - 1) / most, forceK); k <= std::max<size_t>(16, forceK); ++k) {
            const size_t each = (threads + k - 1) / k;
            MTL::ComputePipelineState* p = pipelineFor(*impl, fnName, 0, &unit, 0, 0, 0, b, true, false, k);
            if (!p) break;
            if (each <= p->maxTotalThreadsPerThreadgroup()) { pipeline = p; coarsen = k; part = each; break; }
        }
        if (coarsen && std::getenv("SSD2CUDA_COARSEN_DEBUG"))
            std::fprintf(stderr, "s2c: w15v: %s: %zu threads as %zu GPU threads x %zu\n", fnName.c_str(), threads, part, coarsen);
    }
    if (impl->fellBack && part > pipeline->maxTotalThreadsPerThreadgroup()) {   // w15: the bigger version was refused: the CPU
        pool->release();                                                       // version runs (fallBackToCpu), no error
        return;
    }
    impl->fellBack = false;   // w15: a version fits (S2C_SPLIT): it runs on the GPU, and the CPU version must not run too
    if (part > pipeline->maxTotalThreadsPerThreadgroup()) {
        fail(cudaErrorInvalidConfiguration, "%s: a block of %zu threads is more than this GPU allows for this kernel (%lu)",
             fnName.c_str(), threads, (unsigned long)pipeline->maxTotalThreadsPerThreadgroup());
        pool->release();
        return;
    }
    size_t shared = (impl->cfg.sharedMem + 15) / 16 * 16;
    if (shared > s.device->maxThreadgroupMemoryLength()) {
        fail(cudaErrorInvalidConfiguration, "%s: %zu bytes of dynamic shared memory is more than this GPU has (%lu)",
             fnName.c_str(), impl->cfg.sharedMem, (unsigned long)s.device->maxThreadgroupMemoryLength());
        pool->release();
        return;
    }
    // The kernel's own threadgroup memory (its __shared__ arrays, and with the warp emulation 24 bytes for each thread of
    // the block) and the dynamic shared memory must fit together. The MacBook's GPUs ran a kernel that did not fit without
    // a word, and its results were wrong (fields_20261209/warpemu/deep, emu_bigblock b2: 1024 threads and 24 KB).
    if (size_t own = pipeline->staticThreadgroupMemoryLength(); own + shared > s.device->maxThreadgroupMemoryLength()) {
        const size_t emuBytes = emu && !emuDevice ? (threads + (threads + 31) / 32 + 1) * 24 : 0;
        char emuNote[160] = "";
        if (emu && !emuDevice) std::snprintf(emuNote, sizeof emuNote, ", %zu of them for warp operations without SIMD groups, 24 for each thread of the block", emuBytes);
        fail(cudaErrorInvalidConfiguration, "%s: %zu bytes of shared memory (%zu in the kernel%s, %zu dynamic) is more than this GPU has (%lu)",
             fnName.c_str(), own + shared, own, emuNote, shared, (unsigned long)s.device->maxThreadgroupMemoryLength());
        pool->release();
        return;
    }

    if (s.lastKernel != fnName) {
        writeStatus("gpu", std::string(programName()) + ": " + impl->kernel);
        s.lastKernel = fnName;
    }

    const bool marked = std::strstr(unit->source, ("// S2C_W18:" + impl->kernel + ":independent\n").c_str());
    const unsigned axis = g.x >= g.y && g.x >= g.z ? 0 : g.y >= g.z ? 1 : 2;
    const size_t extent = axis == 0 ? g.x : axis == 1 ? g.y : g.z;
    size_t step = extent ? extent : 1;
    if (marked && !impl->cfg.cooperative && !impl->hostWait && !impl->clock && !s.holding) {
        const char* raw = std::getenv("SSD2CUDA_SLICE_GROUPS");
        if (raw && *raw >= '1' && *raw <= '9') {
            char* end = nullptr;
            const auto n = std::strtoul(raw, &end, 10);
            if (!*end && n && n < step) step = n;
        }
        if (step < extent && std::getenv("SSD2CUDA_SLICE_DEBUG"))
            std::fprintf(stderr,"w18 %s axis=%u buffers=%zu\n",name,axis,1+(extent-1)/step);
    }
    for (size_t base = 0; base < extent || base == 0; base += step) {
    dim3 tile = g;
    const unsigned count = unsigned(std::min(step,extent-base));
    if (axis == 0) tile.x=count;
    else if (axis == 1) tile.y=count;
    else tile.z=count;
    MTL::CommandBuffer* cb = s.queue->commandBuffer();
    MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(pipeline);
    std::vector<MTL::Buffer*> temporary;
    MTL::Buffer* printfBuffer = nullptr;
    for (size_t i = 0; i < impl->args.size(); ++i) {
        const Impl::Arg& a = impl->args[i];
        if (a.kind == Impl::Arg::EmuErr && !emu) continue;   // not a parameter of this build
        if (a.kind == Impl::Arg::Printf || a.kind == Impl::Arg::EmuErr) {
            const size_t words = impl->printfWords;
            printfBuffer = s.device->newBuffer((words + 5) * 4, MTL::ResourceStorageModeShared);   // w29: + the assert word
            uint32_t* w = static_cast<uint32_t*>(printfBuffer->contents());
            w[0] = 0;
            w[1] = uint32_t(words - 3);   // [used, room, records..., the launch's word]: see __s2c_grid_word in s2cc
            w[words - 1] = 0;
            w[words + 4] = 0;   // w29: after the clock() ticker's four words, the assert word (b + 7 + room in s2cc's printf helpers)
            w[words] = w[words + 1] = w[words + 3] = 0;   // w12: the clock() ticker's words (s2cc's prelude)
            w[words + 2] = gClockScale.load();
            enc->setBuffer(printfBuffer, 0, i);
        } else if ((a.kind == Impl::Arg::Value || a.kind == Impl::Arg::Constant) && a.bytes.size() <= 4096) {
            enc->setBytes(a.bytes.data(), a.bytes.size(), i);
        } else if (a.kind == Impl::Arg::Value || a.kind == Impl::Arg::Constant) {   // setBytes takes at most 4 KB
            MTL::Buffer* t = s.device->newBuffer(a.bytes.data(), a.bytes.size(), MTL::ResourceStorageModeShared);
            temporary.push_back(t);
            enc->setBuffer(t, 0, i);
        } else if (!a.p) {
            enc->setBuffer(nullptr, 0, i);
        } else {
            MTL::Buffer* buf;
            size_t offset;
            if (!findBuffer(a.p, &buf, &offset)) {
                enc->endEncoding();
                fail(cudaErrorInvalidDevicePointer, "%s: argument %zu is not device memory from cudaMalloc", name, i + 1);
                pool->release();
                return;
            }
            enc->setBuffer(buf, offset, i);
        }
    }
    if (emuDevice) {   // a part of the scratch for each block of the launch, after every other buffer (s2cc: __s2c_wsdev)
        const size_t blocks = size_t(g.x) * g.y * g.z, bytes = blocks * (threads + (threads + 31) / 32 + 1) * 24;
        if (bytes > largestBuffer(s.device)) {
            enc->endEncoding();
            fail(cudaErrorMemoryAllocation, "%s: warp operations without SIMD groups need %zu bytes of device memory for %zu blocks of %zu threads (threadgroup memory has no room for them), more than one buffer may have (%lu)",
                 name, bytes, blocks, threads, (unsigned long)largestBuffer(s.device));
            for (MTL::Buffer* t : temporary) t->release();
            if (printfBuffer) printfBuffer->release();
            pool->release();
            return;
        }
        MTL::Buffer* ws = s.device->newBuffer(bytes, MTL::ResourceStorageModePrivate);
        temporary.push_back(ws);
        enc->setBuffer(ws, 0, impl->args.size());
    }
    if (shared) enc->setThreadgroupMemoryLength(shared, 0);
    if (marked) {
        const unsigned scale = split > 1 ? unsigned(split) : 1;
        uint32_t v[8]={0,0,0,0,g.x*scale,g.y,g.z,0};
        v[axis]=unsigned(base)*(axis==0 ? scale : 1);
        enc->setBytes(v,sizeof v,30);
    }
    if (split > 1) enc->dispatchThreadgroups(MTL::Size(tile.x * split, tile.y, tile.z), MTL::Size(part, 1, 1));
    else if (coarsen) enc->dispatchThreadgroups(MTL::Size(tile.x, tile.y, tile.z), MTL::Size(part, 1, 1));   // w15v
    else enc->dispatchThreadgroups(MTL::Size(tile.x + (impl->clock ? 1 : 0), tile.y, tile.z), MTL::Size(b.x, b.y, b.z));
    enc->endEncoding();
    if (impl->clock && printfBuffer) {   // w12: how fast the ticker counted, for the next launches' clock()
        printfBuffer->retain();
        const size_t at = impl->printfWords;
        MTL::Buffer* pb = printfBuffer;
        cb->addCompletedHandler([pb, at](MTL::CommandBuffer* c) {
            const uint32_t ticks = static_cast<const uint32_t*>(pb->contents())[at];
            const double seconds = hasProperty(c, "GPUEndTime") ? c->GPUEndTime() - c->GPUStartTime() : 0;
            if (ticks > 1000 && seconds > 0) {
                const double scale = 1e9 / (ticks / seconds);
                gClockScale.store(uint32_t(scale < 1 ? 1 : scale > 100000 ? 100000 : scale + 0.5));
            }
            pb->release();
        });
    }
    // Like CUDA, the launch returns without waiting; errors and printf output come at the next synchronization.
    if (impl->hostWait) { std::lock_guard<std::recursive_mutex> g(s.lock); s.holding = true; }   // w15i
    enqueue({0, cb->retain(), nullptr, fnName, printfBuffer, unit->formats, std::move(temporary)});
    } // w18
    impl->launched = true;
    pool->release();
#endif
}

}  // namespace s2c

namespace {

[[maybe_unused]] void enqueue(Pending&& p) {
    State& s = st();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    p.seq = s.nextSeq++;
    p.done = std::make_shared<Completion>();
#if S2C_METAL
    std::shared_ptr<Completion> done = p.done;
    p.cb->addCompletedHandler([done](MTL::CommandBuffer*) { done->doneAt = nowSeconds(); });
    if (s.holding) p.held = true;   // w15i
    else p.cb->commit();
#endif
    s.pending.push_back(std::move(p));
}

/// w15i: commits the work held since a kernel that waits for the host, in order.
void flushHeld() {
#if S2C_METAL
    State& s = st();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    if (!s.holding) return;
    for (Pending& p : s.pending)
        if (p.held && p.cb) { p.cb->commit(); p.held = false; }
    s.holding = false;
#endif
}

/// Finishes queued work in order: everything up to sequence number `upTo` (waiting for it), then
/// whatever has already completed.
void retire(uint64_t upTo) {
    if (deviceTotal() > 1) return upTo ? waitDevice(-1, upTo) : sweepDone();   // w31gy
    flushHeld();   // w15i
    State& s = st();
    std::lock_guard<std::recursive_mutex> g(s.lock);
    while (!s.pending.empty()) {
        Pending& p = s.pending.front();
        if (!p.cb) {   // a launch in CPU mode (see s2c::cpu::enqueued)
            std::unique_lock<std::mutex> l(gCpuMutex);
            if (p.seq > upTo && p.done->doneAt == 0) break;
            gCpuDone.wait(l, [&] { return p.done->doneAt != 0; });
            l.unlock();
            s.pending.pop_front();
            continue;
        }
#if S2C_METAL
        if (p.seq > upTo && p.cb->status() < MTL::CommandBufferStatusCompleted) break;
        p.cb->waitUntilCompleted();
        double zero = 0;
        p.done->doneAt.compare_exchange_strong(zero, nowSeconds());   // the completed handler may not have run yet
        if (p.cb->error()) {
            s.sticky = cudaErrorLaunchFailure;
#if defined(__APPLE__)
            if (s2c::disk::store().used()) s2c::disk::store().ioError("GPU command failed while scratch mappings were live; dependent results are invalid");
#endif
            fail(cudaErrorLaunchFailure, "%s failed on the GPU: %s", p.what.c_str(), p.cb->error()->localizedDescription()->utf8String());
            writeStatus("gpu", p.what);
        }
        if (p.printfBuffer) {
            if (cudaError_t e = s2c::printRecords(static_cast<const uint32_t*>(p.printfBuffer->contents()), p.formats))
                s.sticky = s.lastError = e;
            p.printfBuffer->release();
        }
        for (MTL::Buffer* t : p.temporary) t->release();
        p.cb->release();
#endif
        s.pending.pop_front();
    }
}

}  // namespace

// MARK: - CUDA Graphs (s2c_graph.h)

struct CUgraphNode_st {
    cudaGraphNodeType type;
    NodeRun run;   // issues the node's work to a stream
    std::vector<CUgraphNode_st*> deps;
    std::vector<cudaGraph_t> bodies = {};   // w14: a conditional node's body graphs (phGraph_out points here)
};
struct CUgraph_st {
    std::vector<std::unique_ptr<CUgraphNode_st>> nodes;   // in the order they were added
    uint64_t generation = st().generation;
    std::vector<std::pair<unsigned int*, unsigned int>> condDefaults = {};   // w14: set at each launch (cudaGraphCondAssignDefault)
};
struct CUgraphExec_st {
    std::vector<NodeRun> steps;   // the nodes in an order that respects every dependency
    std::map<const CUgraphNode_st*, size_t> stepOf = {};   // w15: which step a node of the graph became
    std::vector<cudaGraphNodeType> types = {};             // w15: the steps' node types (cudaGraphExecUpdate)
    std::vector<size_t> depCounts = {};
    uint64_t generation = st().generation;
    std::vector<std::pair<unsigned int*, unsigned int>> condDefaults = {};   // w14
};

namespace {

struct Capture {
    cudaGraph_t graph;
    cudaStreamCaptureMode mode;
    cudaGraphNode_t last = nullptr;   // a capture of one stream is a chain
    bool invalidated = false;
    bool joined = false;              // w14: a stream that joined another stream's capture (cudaStreamWaitEvent)
    bool external = false;            // w14: cudaStreamBeginCaptureToGraph: the graph is the caller's
};
std::map<cudaStream_t, Capture>& captures() {
    static std::map<cudaStream_t, Capture> m;
    return m;
}

void resetCaptures() {
    for (auto& [stream, capture] : captures()) if (!capture.joined && !capture.external) delete capture.graph;   // w14: shared by joined streams; the caller's
    captures().clear();
}

cudaGraphNode_t addNode(cudaGraph_t graph, cudaGraphNodeType type, NodeRun run, const cudaGraphNode_t* deps, size_t numDeps) {
    std::unique_ptr<CUgraphNode_st> n(new CUgraphNode_st{type, std::move(run), {}});
    for (size_t i = 0; i < numDeps; ++i) n->deps.push_back(deps[i]);
    graph->nodes.push_back(std::move(n));
    return graph->nodes.back().get();
}

bool captured(cudaStream_t stream, cudaGraphNodeType type, NodeRun run) {
    if (!stream) return false;
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = captures().find(stream);
    if (it == captures().end()) return false;
    Capture& c = it->second;
    if (!c.invalidated) c.last = addNode(c.graph, type, std::move(run), c.last ? &c.last : nullptr, c.last ? 1 : 0);
    return true;
}

bool captureMark(cudaStream_t stream, void** graph, void** node) {   // w14: cudaEventRecord in a capture
    auto it = captures().find(stream);
    if (it == captures().end()) return false;
    *graph = it->second.graph;
    *node = it->second.last;
    return true;
}

cudaError_t captureJoin(cudaStream_t stream, void* graphPtr, void* node) {   // w14: cudaStreamWaitEvent on such an event
    std::lock_guard<std::recursive_mutex> g(st().lock);
    cudaGraph_t graph = static_cast<cudaGraph_t>(graphPtr);
    Capture* origin = nullptr;
    for (auto& entry : captures()) if (entry.second.graph == graph && !entry.second.joined) origin = &entry.second;
    if (!origin) return fail(cudaErrorStreamCaptureIsolation, "cudaStreamWaitEvent: the event was recorded in a capture that has ended");
    if (!stream) return fail(cudaErrorStreamCaptureIsolation, "cudaStreamWaitEvent: the default stream cannot join a capture");
    auto it = captures().find(stream);
    if (it == captures().end()) {   // a fork: the stream joins the capture after the event's node
        Capture c{graph, origin->mode};
        c.last = static_cast<cudaGraphNode_t>(node);
        c.joined = true;
        captures()[stream] = c;
    } else if (it->second.graph != graph) {
        it->second.invalidated = true;
        return fail(cudaErrorStreamCaptureIsolation, "cudaStreamWaitEvent: the event belongs to another capture");
    }   // a join: the nodes are already in one graph, in the order they were issued
    return cudaSuccess;
}

bool captureUnsupported(cudaStream_t stream, const char* what) {
    if (!stream) return false;
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = captures().find(stream);
    if (it == captures().end()) return false;
    it->second.invalidated = true;
    fail(cudaErrorStreamCaptureUnsupported, "%s cannot be recorded in a stream capture here; the capture is invalidated", what);
    return true;
}

bool knownNode(cudaGraph_t graph, cudaGraphNode_t node) {
    for (const auto& n : graph->nodes)
        if (n.get() == node) return true;
    return false;
}

cudaError_t checkDeps(const char* call, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps) {
    if (!graph) return fail(cudaErrorInvalidValue, "%s: graph is null", call);
    if (numDeps && !deps) return fail(cudaErrorInvalidValue, "%s: dependencies are null", call);
    for (size_t i = 0; i < numDeps; ++i)
        if (!knownNode(graph, deps[i])) return fail(cudaErrorInvalidValue, "%s: a dependency is not a node of this graph", call);
    return cudaSuccess;
}

/// One side of a 3D copy: where row (y, z) starts, and the bytes between rows.
struct Side {
    char* base;
    size_t pitch, rows;   // rows per 2D slice
};
bool side(cudaArray_t array, cudaPos pos, cudaPitchedPtr ptr, Side* out) {
    if (array) {
        size_t row = array->width * array->texel, rows = array->height ? array->height : 1;
        *out = {array->data + (pos.z * rows + pos.y) * row + pos.x * array->texel, row, rows};
        return true;
    }
    if (!ptr.ptr) return false;
    size_t rows = ptr.ysize ? ptr.ysize : 1;
    *out = {static_cast<char*>(ptr.ptr) + (pos.z * rows + pos.y) * ptr.pitch + pos.x, ptr.pitch, rows};
    return true;
}

}  // namespace

std::map<const void*, s2c::KernelBinder>& s2c::kernelRegistry() {
    static std::map<const void*, KernelBinder> m;
    return m;
}

std::function<void()> s2c::bindLaunch(const void* func, void** args) {
    auto it = kernelRegistry().find(func);
    if (it == kernelRegistry().end()) return {};
    return it->second(args);
}

bool s2c::captureLaunch(const char* kernel, std::function<void()> replay) {
    (void)kernel;
    if (!gConfig.set || !gConfig.stream) return false;
    PendingConfig cfg = gConfig;
    bool done = captured(cfg.stream, cudaGraphNodeTypeKernel, [cfg, replay](cudaStream_t s) {
        gConfig = cfg;
        gConfig.stream = s;
        replay();
        return cudaSuccess;
    });
    if (done) gConfig.set = false;
    return done;
}

cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t sharedMem, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaLaunchKernel"); }   /* called from a kernel running on the CPU */
    std::function<void()> launch = s2c::bindLaunch(func, args);
    if (!launch) return fail(cudaErrorInvalidDeviceFunction, "cudaLaunchKernel: not the address of a kernel (template kernels cannot be launched this way)");
    cudaError_t before = st().lastError;
    st().lastError = cudaSuccess;
    s2c::config(grid, block, sharedMem, stream);
    launch();
    cudaError_t e = st().lastError;
    if (e == cudaSuccess) st().lastError = before;
    return e;
}

cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms* p, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemcpy3DAsync"); }   /* called from a kernel running on the CPU */
    if (!p) return fail(cudaErrorInvalidValue, "cudaMemcpy3D: parameters are null");
    if ((p->srcArray && p->srcPtr.ptr) || (p->dstArray && p->dstPtr.ptr))
        return fail(cudaErrorInvalidValue, "cudaMemcpy3D: specify one source and one destination representation");
    if ((!p->srcArray && !p->srcPtr.ptr) || (!p->dstArray && !p->dstPtr.ptr))
        return fail(cudaErrorInvalidValue, "cudaMemcpy3D: a source or destination is missing");
    // With an array on either side, the width counts texels; otherwise bytes.
    cudaArray_t a = p->srcArray ? p->srcArray : p->dstArray;
    if (p->srcArray && p->dstArray && p->srcArray->texel != p->dstArray->texel)
        return fail(cudaErrorInvalidValue, "cudaMemcpy3D: the two arrays have different element sizes");
    size_t height = p->extent.height ? p->extent.height : 1, depth = p->extent.depth ? p->extent.depth : 1;
    if (!p->extent.width) return cudaSuccess;
    size_t width;
    if (__builtin_mul_overflow(p->extent.width, a ? a->texel : 1, &width))
        return fail(cudaErrorInvalidValue, "cudaMemcpy3D: the extent is too large");
    // The region on each side must lie inside what that side describes: an array's width, height and
    // depth; for linear memory, each row inside its pitch and, when there is more than one slice, the rows of a
    // slice inside ysize. Without these checks the copy ran into the next row or past the allocation.
    for (int k = 0; k < 2; ++k) {
        cudaArray_t arr = k ? p->dstArray : p->srcArray;
        const cudaPos& pos = k ? p->dstPos : p->srcPos;
        const cudaPitchedPtr& ptr = k ? p->dstPtr : p->srcPtr;
        const char* which = k ? "destination" : "source";
        size_t endX, endY, endZ;
        if (__builtin_add_overflow(pos.x, arr ? p->extent.width : width, &endX) || __builtin_add_overflow(pos.y, height, &endY) ||
            __builtin_add_overflow(pos.z, depth, &endZ))
            return fail(cudaErrorInvalidValue, "cudaMemcpy3D: the %s region overflows", which);
        if (arr) {
            if (endX > arr->width || endY > (arr->height ? arr->height : 1) || endZ > (arr->depth ? arr->depth : 1))
                return fail(cudaErrorInvalidValue, "cudaMemcpy3D: the %s region does not fit in the array", which);
        } else {
            size_t rows = ptr.ysize ? ptr.ysize : 1, lastRow, lastByte;
            if (endX > ptr.pitch) return fail(cudaErrorInvalidValue, "cudaMemcpy3D: a %s row runs past its pitch", which);
            if (endZ > 1 && endY > rows) return fail(cudaErrorInvalidValue, "cudaMemcpy3D: the %s rows run past ysize into the next slice", which);
            if (__builtin_mul_overflow(endZ - 1, rows, &lastRow) || __builtin_add_overflow(lastRow, endY - 1, &lastRow) ||
                __builtin_mul_overflow(lastRow, ptr.pitch, &lastByte) || __builtin_add_overflow(lastByte, endX, &lastByte) ||
                reinterpret_cast<uintptr_t>(ptr.ptr) + lastByte < reinterpret_cast<uintptr_t>(ptr.ptr))
                return fail(cudaErrorInvalidValue, "cudaMemcpy3D: the %s offsets overflow", which);
        }
    }
    Side src{}, dst{};   // MacBook 2026-12-09 (iMac 13:04): g++ warned maybe-uninitialized; side() always fills both here (2121 rejects the missing case)
    side(p->srcArray, p->srcPos, p->srcPtr, &src);
    side(p->dstArray, p->dstPos, p->dstPtr, &dst);
    cudaMemcpy3DParms copy = *p;
    if (captured(stream, cudaGraphNodeTypeMemcpy, [copy](cudaStream_t s) { return cudaMemcpy3DAsync(&copy, s); }))
        return cudaSuccess;
    for (size_t z = 0; z < depth; ++z)
        for (size_t y = 0; y < height; ++y) {
            cudaError_t e = cudaMemcpyAsync(dst.base + (z * dst.rows + y) * dst.pitch, src.base + (z * src.rows + y) * src.pitch,
                                            width, p->kind, stream);
            if (e != cudaSuccess) return e;
        }
    return cudaSuccess;
}

cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* p) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaMemcpy3D"); }   /* called from a kernel running on the CPU */
    cudaError_t e = cudaMemcpy3DAsync(p, nullptr);
    if (e != cudaSuccess) return e;
    waitAll();
    return st().sticky;
}

cudaError_t cudaGraphCreate(cudaGraph_t* graph, unsigned int) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphCreate"); }   /* called from a kernel running on the CPU */
    if (!graph) return fail(cudaErrorInvalidValue, "cudaGraphCreate: graph is null");
    *graph = new CUgraph_st;
    return cudaSuccess;
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphDestroy"); }   /* called from a kernel running on the CPU */
    delete graph;
    return cudaSuccess;
}

cudaError_t cudaGraphClone(cudaGraph_t* clone, cudaGraph_t original) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphClone"); }   /* called from a kernel running on the CPU */
    if (!clone || !original) return fail(cudaErrorInvalidValue, "cudaGraphClone: null argument");
    if (original->generation != st().generation)
        return fail(cudaErrorInvalidResourceHandle, "cudaGraphClone: graph belongs to a device context before reset");
    cudaGraph_t g = new CUgraph_st;
    std::map<cudaGraphNode_t, cudaGraphNode_t> to;
    // the nodes first, then their dependencies (cudaGraphAddDependencies may point at a node added later)
    for (const auto& n : original->nodes) to[n.get()] = addNode(g, n->type, n->run, nullptr, 0);
    for (size_t i = 0; i < original->nodes.size(); ++i)
        for (cudaGraphNode_t d : original->nodes[i]->deps) g->nodes[i]->deps.push_back(to.at(d));
    *clone = g;
    return cudaSuccess;
}

namespace {
/// w14: runs a graph's nodes once, in an order that respects every dependency (a conditional node's body).
cudaError_t runGraphOnce(cudaGraph_t graph, cudaStream_t s) {
    std::vector<cudaGraphNode_t> order;
    std::set<cudaGraphNode_t> placed;
    while (order.size() < graph->nodes.size()) {
        bool progress = false;
        for (const auto& n : graph->nodes) {
            if (placed.count(n.get())) continue;
            bool ready = true;
            for (cudaGraphNode_t d : n->deps) ready = ready && placed.count(d);
            if (!ready) continue;
            order.push_back(n.get());
            placed.insert(n.get());
            progress = true;
        }
        if (!progress) return fail(cudaErrorInvalidValue, "conditional node: its body graph has a cycle");
    }
    for (cudaGraphNode_t n : order)
        if (cudaError_t e = n->run(s)) return e;
    return cudaSuccess;
}

/// w14: a conditional node. It waits for the GPU, reads the handle's value, and runs a body graph (or none).
cudaError_t addConditionalNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps,
                               cudaConditionalNodeParams& p) {
    if (cudaError_t e = checkDeps("cudaGraphAddNode", graph, deps, numDeps)) return e;
    if (!p.handle) return fail(cudaErrorInvalidValue, "cudaGraphAddNode: the conditional handle is null");
    const bool sizeOk = p.type == cudaGraphCondTypeIf ? (p.size == 1 || p.size == 2)
                      : p.type == cudaGraphCondTypeWhile ? p.size == 1
                      : p.type == cudaGraphCondTypeSwitch ? p.size >= 1 : false;
    if (!sizeOk) return fail(cudaErrorInvalidValue, "cudaGraphAddNode: conditional type %d with %u body graphs", (int)p.type, p.size);
    auto bodies = std::make_shared<std::vector<std::unique_ptr<CUgraph_st>>>();
    for (unsigned int i = 0; i < p.size; ++i) bodies->emplace_back(new CUgraph_st);
    volatile unsigned int* value = reinterpret_cast<volatile unsigned int*>(static_cast<uintptr_t>(p.handle));
    const cudaGraphConditionalNodeType type = p.type;
    *node = addNode(graph, cudaGraphNodeTypeConditional, [bodies, value, type](cudaStream_t s) -> cudaError_t {
        if (cudaError_t e = cudaDeviceSynchronize()) return e;   // the kernels that set the value have finished
        const size_t n = bodies->size();
        if (type == cudaGraphCondTypeIf) {
            if (*value) return runGraphOnce((*bodies)[0].get(), s);
            return n > 1 ? runGraphOnce((*bodies)[1].get(), s) : cudaSuccess;
        }
        if (type == cudaGraphCondTypeSwitch) {
            const unsigned int v = *value;
            return v < n ? runGraphOnce((*bodies)[v].get(), s) : cudaSuccess;
        }
        for (;;) {   // while: the condition is checked before every run of the body
            if (cudaError_t e = cudaDeviceSynchronize()) return e;
            if (!*value) return cudaSuccess;
            if (cudaError_t e = runGraphOnce((*bodies)[0].get(), s)) return e;
        }
    }, deps, numDeps);
    for (const auto& b : *bodies) (*node)->bodies.push_back(b.get());
    p.phGraph_out = (*node)->bodies.data();
    return cudaSuccess;
}

cudaError_t kernelRun(const char* call, const cudaKernelNodeParams& p, NodeRun& run) {   // w15: also for the updates
    if (!p.kernelParams && p.extra) return fail(cudaErrorNotSupported, "%s: only kernelParams are supported (not extra)", call);
    static void* noParams[1] = {nullptr};   // w14: a kernel without parameters, kernelParams == nullptr
    std::function<void()> launch = s2c::bindLaunch(p.func, p.kernelParams ? p.kernelParams : noParams);   // copies the arguments now, as CUDA does
    if (!launch) return fail(cudaErrorInvalidDeviceFunction, "%s: func is not the address of a kernel (template kernels are not supported)", call);
    dim3 grid = p.gridDim, block = p.blockDim;
    size_t shared = p.sharedMemBytes;
    run = [=](cudaStream_t s) {
        s2c::config(grid, block, shared, s);
        launch();
        return cudaSuccess;
    };
    return cudaSuccess;
}

cudaError_t addKernelNode(const char* call, cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                          size_t numDeps, const cudaKernelNodeParams& p) {
    if (cudaError_t e = checkDeps(call, graph, deps, numDeps)) return e;
    NodeRun run;
    if (cudaError_t e = kernelRun(call, p, run)) return e;
    *node = addNode(graph, cudaGraphNodeTypeKernel, std::move(run), deps, numDeps);
    return cudaSuccess;
}

cudaError_t addMemcpyNode(const char* call, cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                          size_t numDeps, const cudaMemcpy3DParms& p) {
    if (cudaError_t e = checkDeps(call, graph, deps, numDeps)) return e;
    cudaMemcpy3DParms copy = p;
    *node = addNode(graph, cudaGraphNodeTypeMemcpy, [copy](cudaStream_t s) { return cudaMemcpy3DAsync(&copy, s); }, deps, numDeps);
    return cudaSuccess;
}

cudaError_t addMemsetNode(const char* call, cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                          size_t numDeps, const cudaMemsetParams& p) {
    if (cudaError_t e = checkDeps(call, graph, deps, numDeps)) return e;
    if (!p.dst || (p.elementSize != 1 && p.elementSize != 2 && p.elementSize != 4))
        return fail(cudaErrorInvalidValue, "%s: dst is null or elementSize is not 1, 2 or 4", call);
    cudaMemsetParams copy = p;
    *node = addNode(graph, cudaGraphNodeTypeMemset, [copy](cudaStream_t s) {
        size_t height = copy.height ? copy.height : 1;
        if (copy.elementSize == 1) {
            for (size_t y = 0; y < height; ++y)
                if (cudaError_t e = cudaMemsetAsync(static_cast<char*>(copy.dst) + y * copy.pitch, (int)copy.value, copy.width, s)) return e;
            return cudaSuccess;
        }
        waitAll();   // the work issued before it finishes first
        for (size_t y = 0; y < height; ++y) {
            char* row = static_cast<char*>(copy.dst) + y * copy.pitch;
            for (size_t x = 0; x < copy.width; ++x)
                if (copy.elementSize == 2) {
                    uint16_t v = (uint16_t)copy.value;
                    std::memcpy(row + 2 * x, &v, 2);
                } else {
                    uint32_t v = copy.value;
                    std::memcpy(row + 4 * x, &v, 4);
                }
        }
        return cudaSuccess;
    }, deps, numDeps);
    return cudaSuccess;
}

cudaError_t addHostNode(const char* call, cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                        size_t numDeps, cudaHostFn_t fn, void* userData) {
    if (cudaError_t e = checkDeps(call, graph, deps, numDeps)) return e;
    if (!fn) return fail(cudaErrorInvalidValue, "%s: fn is null", call);
    *node = addNode(graph, cudaGraphNodeTypeHost, [fn, userData](cudaStream_t s) { return cudaLaunchHostFunc(s, fn, userData); }, deps, numDeps);
    return cudaSuccess;
}
}  // namespace

cudaError_t cudaGraphAddNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                             const cudaGraphEdgeData* edgeData, size_t numDeps, cudaGraphNodeParams* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddNode"); }   /* called from a kernel running on the CPU */
    (void)edgeData;   // only the default (full) dependency is supported
    if (!node || !params) return fail(cudaErrorInvalidValue, "cudaGraphAddNode: null argument");
    switch (params->type) {
    case cudaGraphNodeTypeKernel: return addKernelNode("cudaGraphAddNode", node, graph, deps, numDeps, params->kernel);
    case cudaGraphNodeTypeMemcpy: return addMemcpyNode("cudaGraphAddNode", node, graph, deps, numDeps, params->memcpy.copyParams);
    case cudaGraphNodeTypeMemset: return addMemsetNode("cudaGraphAddNode", node, graph, deps, numDeps, params->memset);
    case cudaGraphNodeTypeHost:
        return addHostNode("cudaGraphAddNode", node, graph, deps, numDeps, params->host.fn, params->host.userData);
    case cudaGraphNodeTypeEmpty: return cudaGraphAddEmptyNode(node, graph, deps, numDeps);
    case cudaGraphNodeTypeConditional: return addConditionalNode(node, graph, deps, numDeps, params->conditional);   // w14
    default: return fail(cudaErrorNotSupported, "cudaGraphAddNode: node type %d is not supported", (int)params->type);
    }
}

cudaError_t cudaGraphAddNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps,
                             cudaGraphNodeParams* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddNode"); }   /* called from a kernel running on the CPU */
    return cudaGraphAddNode(node, graph, deps, nullptr, numDeps, params);
}

cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps,
                                   const cudaKernelNodeParams* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddKernelNode"); }   /* called from a kernel running on the CPU */
    if (!node || !params) return fail(cudaErrorInvalidValue, "cudaGraphAddKernelNode: null argument");
    return addKernelNode("cudaGraphAddKernelNode", node, graph, deps, numDeps, *params);
}

cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps,
                                   const cudaMemcpy3DParms* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddMemcpyNode"); }   /* called from a kernel running on the CPU */
    if (!node || !params) return fail(cudaErrorInvalidValue, "cudaGraphAddMemcpyNode: null argument");
    return addMemcpyNode("cudaGraphAddMemcpyNode", node, graph, deps, numDeps, *params);
}

cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                     size_t numDeps, void* dst, const void* src, size_t count, cudaMemcpyKind kind) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddMemcpyNode1D"); }   /* called from a kernel running on the CPU */
    if (!node) return fail(cudaErrorInvalidValue, "cudaGraphAddMemcpyNode1D: node is null");
    if (cudaError_t e = checkDeps("cudaGraphAddMemcpyNode1D", graph, deps, numDeps)) return e;
    *node = addNode(graph, cudaGraphNodeTypeMemcpy, [=](cudaStream_t s) { return cudaMemcpyAsync(dst, src, count, kind, s); }, deps, numDeps);
    return cudaSuccess;
}

cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps,
                                   const cudaMemsetParams* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddMemsetNode"); }   /* called from a kernel running on the CPU */
    if (!node || !params) return fail(cudaErrorInvalidValue, "cudaGraphAddMemsetNode: null argument");
    return addMemsetNode("cudaGraphAddMemsetNode", node, graph, deps, numDeps, *params);
}

cudaError_t cudaGraphAddHostNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps,
                                 const cudaHostNodeParams* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddHostNode"); }   /* called from a kernel running on the CPU */
    if (!node || !params) return fail(cudaErrorInvalidValue, "cudaGraphAddHostNode: null argument");
    return addHostNode("cudaGraphAddHostNode", node, graph, deps, numDeps, params->fn, params->userData);
}

cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t numDeps) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddEmptyNode"); }   /* called from a kernel running on the CPU */
    if (!node) return fail(cudaErrorInvalidValue, "cudaGraphAddEmptyNode: node is null");
    if (cudaError_t e = checkDeps("cudaGraphAddEmptyNode", graph, deps, numDeps)) return e;
    *node = addNode(graph, cudaGraphNodeTypeEmpty, [](cudaStream_t) { return cudaSuccess; }, deps, numDeps);
    return cudaSuccess;
}

cudaError_t cudaGraphAddDependencies(cudaGraph_t graph, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t n) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphAddDependencies"); }   /* called from a kernel running on the CPU */
    if (!graph || (n && (!from || !to))) return fail(cudaErrorInvalidValue, "cudaGraphAddDependencies: null argument");
    for (size_t i = 0; i < n; ++i) {
        if (!knownNode(graph, from[i]) || !knownNode(graph, to[i]))
            return fail(cudaErrorInvalidValue, "cudaGraphAddDependencies: a node is not in this graph");
        to[i]->deps.push_back(from[i]);
    }
    return cudaSuccess;
}

cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphGetNodes"); }   /* called from a kernel running on the CPU */
    if (!graph || !numNodes) return fail(cudaErrorInvalidValue, "cudaGraphGetNodes: null argument");
    if (nodes) {
        size_t k = 0;
        for (; k < *numNodes && k < graph->nodes.size(); ++k) nodes[k] = graph->nodes[k].get();
        for (size_t i = k; i < *numNodes; ++i) nodes[i] = nullptr;
        *numNodes = k;
    } else {
        *numNodes = graph->nodes.size();
    }
    return cudaSuccess;
}

cudaError_t cudaGraphGetRootNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numRootNodes) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphGetRootNodes"); }   /* called from a kernel running on the CPU */
    if (!graph || !numRootNodes) return fail(cudaErrorInvalidValue, "cudaGraphGetRootNodes: null argument");
    std::vector<cudaGraphNode_t> roots;
    for (const auto& n : graph->nodes)
        if (n->deps.empty()) roots.push_back(n.get());
    if (nodes) {
        size_t k = 0;
        for (; k < *numRootNodes && k < roots.size(); ++k) nodes[k] = roots[k];
        for (size_t i = k; i < *numRootNodes; ++i) nodes[i] = nullptr;
        *numRootNodes = k;
    } else {
        *numRootNodes = roots.size();
    }
    return cudaSuccess;
}

cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, cudaGraphNodeType* type) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphNodeGetType"); }   /* called from a kernel running on the CPU */
    if (!node || !type) return fail(cudaErrorInvalidValue, "cudaGraphNodeGetType: null argument");
    *type = node->type;
    return cudaSuccess;
}

namespace {
// Kahn's order, taking ready nodes in the order they were added (w15: shared with cudaGraphExecUpdate)
bool graphOrder(cudaGraph_t graph, std::vector<cudaGraphNode_t>& order) {
    std::set<cudaGraphNode_t> placed;
    while (order.size() < graph->nodes.size()) {
        bool progress = false;
        for (const auto& n : graph->nodes) {
            if (placed.count(n.get())) continue;
            bool ready = true;
            for (cudaGraphNode_t d : n->deps) ready = ready && placed.count(d);
            if (!ready) continue;
            order.push_back(n.get());
            placed.insert(n.get());
            progress = true;
        }
        if (!progress) return false;
    }
    return true;
}
void fillExec(cudaGraphExec_t e, cudaGraph_t graph, const std::vector<cudaGraphNode_t>& order) {
    e->steps.clear();
    e->stepOf.clear();
    e->types.clear();
    e->depCounts.clear();
    for (cudaGraphNode_t n : order) {
        e->stepOf[n] = e->steps.size();
        e->steps.push_back(n->run);
        e->types.push_back(n->type);
        e->depCounts.push_back(n->deps.size());
    }
    e->condDefaults = graph->condDefaults;   // w14
}
}  // namespace

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphInstantiate"); }   /* called from a kernel running on the CPU */
    if (!exec || !graph) return fail(cudaErrorInvalidValue, "cudaGraphInstantiate: null argument");
    if (graph->generation != st().generation)
        return fail(cudaErrorInvalidResourceHandle, "cudaGraphInstantiate: graph belongs to a device context before reset");
    std::vector<cudaGraphNode_t> order;
    if (!graphOrder(graph, order)) return fail(cudaErrorInvalidValue, "cudaGraphInstantiate: the graph has a cycle");
    cudaGraphExec_t e = new CUgraphExec_st;
    fillExec(e, graph, order);   // w15
    *exec = e;
    return cudaSuccess;
}

// w15: updating an executable graph
cudaError_t cudaGraphExecKernelNodeSetParams(cudaGraphExec_t exec, cudaGraphNode_t node, const cudaKernelNodeParams* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphExecKernelNodeSetParams"); }
    if (!exec || !node || !params) return fail(cudaErrorInvalidValue, "cudaGraphExecKernelNodeSetParams: null argument");
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = exec->stepOf.find(node);
    if (it == exec->stepOf.end() || exec->types[it->second] != cudaGraphNodeTypeKernel)
        return fail(cudaErrorInvalidValue, "cudaGraphExecKernelNodeSetParams: node is not a kernel node of the graph exec was made from");
    NodeRun run;
    if (cudaError_t e = kernelRun("cudaGraphExecKernelNodeSetParams", *params, run)) return e;
    exec->steps[it->second] = std::move(run);
    return cudaSuccess;
}

cudaError_t cudaGraphKernelNodeSetParams(cudaGraphNode_t node, const cudaKernelNodeParams* params) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphKernelNodeSetParams"); }
    if (!node || !params) return fail(cudaErrorInvalidValue, "cudaGraphKernelNodeSetParams: null argument");
    if (node->type != cudaGraphNodeTypeKernel) return fail(cudaErrorInvalidValue, "cudaGraphKernelNodeSetParams: not a kernel node");
    NodeRun run;
    if (cudaError_t e = kernelRun("cudaGraphKernelNodeSetParams", *params, run)) return e;
    node->run = std::move(run);
    return cudaSuccess;
}

cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphNode_t* errorNode,
                                cudaGraphExecUpdateResult* result) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphExecUpdate"); }
    if (errorNode) *errorNode = nullptr;
    if (result) *result = cudaGraphExecUpdateError;
    if (!exec || !graph) return fail(cudaErrorInvalidValue, "cudaGraphExecUpdate: null argument");
    std::vector<cudaGraphNode_t> order;
    bool same = graphOrder(graph, order) && order.size() == exec->steps.size();
    for (size_t i = 0; same && i < order.size(); ++i) {
        if (order[i]->type != exec->types[i] || order[i]->deps.size() != exec->depCounts[i]) {
            same = false;
            if (errorNode) *errorNode = order[i];
        }
    }
    if (!same) {   // as CUDA: the caller makes a new graph exec (not an error printed here)
        if (result) *result = cudaGraphExecUpdateErrorTopologyChanged;
        return cudaErrorGraphExecUpdateFailure;
    }
    std::lock_guard<std::recursive_mutex> g(st().lock);
    fillExec(exec, graph, order);
    if (result) *result = cudaGraphExecUpdateSuccess;
    return cudaSuccess;
}

cudaError_t cudaGraphExecUpdate(cudaGraphExec_t exec, cudaGraph_t graph, cudaGraphExecUpdateResultInfo* info) {
    cudaGraphExecUpdateResult r = cudaGraphExecUpdateError;
    cudaGraphNode_t node = nullptr;
    cudaError_t e = cudaGraphExecUpdate(exec, graph, &node, &r);
    if (info) { info->result = r; info->errorNode = node; info->errorFromNode = nullptr; }
    return e;
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, cudaGraphNode_t* errorNode, char* logBuffer,
                                 size_t bufferSize) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphInstantiate"); }   /* called from a kernel running on the CPU */
    if (errorNode) *errorNode = nullptr;
    if (logBuffer && bufferSize) logBuffer[0] = 0;
    return cudaGraphInstantiate(exec, graph, 0ull);
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphInstantiateWithFlags"); }   /* called from a kernel running on the CPU */
    return cudaGraphInstantiate(exec, graph, flags);
}

cudaError_t cudaGraphUpload(cudaGraphExec_t exec, cudaStream_t) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphUpload"); }   /* called from a kernel running on the CPU */
    return exec ? cudaSuccess : fail(cudaErrorInvalidValue, "cudaGraphUpload: exec is null");
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphLaunch"); }   /* called from a kernel running on the CPU */
    if (!exec) return fail(cudaErrorInvalidValue, "cudaGraphLaunch: exec is null");
    if (exec->generation != st().generation)
        return fail(cudaErrorInvalidResourceHandle, "cudaGraphLaunch: graph executable belongs to a device context before reset");
    if (!exec->condDefaults.empty()) {   // w14: cudaGraphCondAssignDefault: the value at the start of every launch
        if (cudaError_t e = cudaDeviceSynchronize()) return e;
        for (const auto& [value, def] : exec->condDefaults) *reinterpret_cast<volatile unsigned int*>(value) = def;
    }
    for (const NodeRun& step : exec->steps)
        if (cudaError_t e = step(stream)) return e;
    return cudaSuccess;
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaGraphExecDestroy"); }   /* called from a kernel running on the CPU */
    delete exec;
    return cudaSuccess;
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamBeginCapture"); }   /* called from a kernel running on the CPU */
    if (!stream) return fail(cudaErrorStreamCaptureUnsupported, "cudaStreamBeginCapture: the default stream cannot be captured");
    std::lock_guard<std::recursive_mutex> g(st().lock);
    if (captures().count(stream)) return fail(cudaErrorInvalidValue, "cudaStreamBeginCapture: the stream is already capturing");
    captures()[stream] = Capture{new CUgraph_st, mode};
    return cudaSuccess;
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamEndCapture"); }   /* called from a kernel running on the CPU */
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = captures().find(stream);
    if (!stream || it == captures().end()) return fail(cudaErrorStreamCaptureUnmatched, "cudaStreamEndCapture: the stream is not capturing");
    if (!graph && !it->second.external) return fail(cudaErrorInvalidValue, "cudaStreamEndCapture: graph is null");
    Capture c = it->second;
    if (c.joined) return fail(cudaErrorStreamCaptureUnmatched, "cudaStreamEndCapture: the stream joined a capture begun on another stream");
    captures().erase(it);
    for (auto j = captures().begin(); j != captures().end();) {   // w14: the streams that joined this capture leave it
        if (j->second.graph == c.graph) { c.invalidated |= j->second.invalidated; j = captures().erase(j); }
        else ++j;
    }
    if (c.invalidated) {
        if (!c.external) delete c.graph;
        if (graph) *graph = nullptr;
        return fail(cudaErrorStreamCaptureInvalidated, "cudaStreamEndCapture: the capture was invalidated by an earlier error");
    }
    if (graph) *graph = c.graph;
    return cudaSuccess;
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* status) { if (::s2c::cpu::t) { return deviceSideRefusal("cudaStreamIsCapturing"); }   /* called from a kernel running on the CPU */
    if (!status) return fail(cudaErrorInvalidValue, "cudaStreamIsCapturing: status is null");
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = stream ? captures().find(stream) : captures().end();
    *status = it == captures().end() ? cudaStreamCaptureStatusNone
              : it->second.invalidated ? cudaStreamCaptureStatusInvalidated : cudaStreamCaptureStatusActive;
    return cudaSuccess;
}

// w14: conditional handles and the capture functions they are used with (s2c_graph.h)
cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* handle, cudaGraph_t graph, unsigned int defaultLaunchValue,
                                             unsigned int flags) {
    if (::s2c::cpu::t) return deviceSideRefusal("cudaGraphConditionalHandleCreate");
    if (!handle || !graph) return fail(cudaErrorInvalidValue, "cudaGraphConditionalHandleCreate: null argument");
    void* p = nullptr;
    if (cudaError_t e = cudaMalloc(&p, sizeof(unsigned int))) return e;
    *static_cast<unsigned int*>(p) = defaultLaunchValue;
    if (flags & cudaGraphCondAssignDefault) graph->condDefaults.push_back({static_cast<unsigned int*>(p), defaultLaunchValue});
    *handle = reinterpret_cast<uintptr_t>(p);
    return cudaSuccess;
}

static cudaGraphNode_t joinDeps(cudaGraph_t graph, const cudaGraphNode_t* deps, size_t n) {   // w14: one node to follow
    if (n == 0) return nullptr;
    if (n == 1) return deps[0];
    return addNode(graph, cudaGraphNodeTypeEmpty, [](cudaStream_t) { return cudaSuccess; }, deps, n);
}

cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t stream, cudaGraph_t graph, const cudaGraphNode_t* dependencies,
                                          const cudaGraphEdgeData*, size_t numDependencies, cudaStreamCaptureMode mode) {
    if (::s2c::cpu::t) return deviceSideRefusal("cudaStreamBeginCaptureToGraph");
    if (!stream) return fail(cudaErrorStreamCaptureUnsupported, "cudaStreamBeginCaptureToGraph: the default stream cannot be captured");
    if (!graph) return fail(cudaErrorInvalidValue, "cudaStreamBeginCaptureToGraph: graph is null");
    std::lock_guard<std::recursive_mutex> g(st().lock);
    if (captures().count(stream)) return fail(cudaErrorInvalidValue, "cudaStreamBeginCaptureToGraph: the stream is already capturing");
    Capture c{graph, mode};
    c.external = true;
    c.last = joinDeps(graph, dependencies, numDependencies);
    captures()[stream] = c;
    return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id,
                                     cudaGraph_t* graph, const cudaGraphNode_t** dependencies,
                                     const cudaGraphEdgeData** edgeData, size_t* numDependencies) {
    if (::s2c::cpu::t) return deviceSideRefusal("cudaStreamGetCaptureInfo");
    if (!status) return fail(cudaErrorInvalidValue, "cudaStreamGetCaptureInfo: status is null");
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = stream ? captures().find(stream) : captures().end();
    if (edgeData) *edgeData = nullptr;
    if (it == captures().end()) {
        *status = cudaStreamCaptureStatusNone;
        return cudaSuccess;
    }
    Capture& c = it->second;
    *status = c.invalidated ? cudaStreamCaptureStatusInvalidated : cudaStreamCaptureStatusActive;
    if (id) *id = reinterpret_cast<uintptr_t>(c.graph);
    if (graph) *graph = c.graph;
    static thread_local cudaGraphNode_t last;   // valid until the next call, as in CUDA
    last = c.last;
    if (dependencies) *dependencies = c.last ? &last : nullptr;
    if (numDependencies) *numDependencies = c.last ? 1 : 0;
    return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus* status, unsigned long long* id,
                                     cudaGraph_t* graph, const cudaGraphNode_t** dependencies, size_t* numDependencies) {
    return cudaStreamGetCaptureInfo(stream, status, id, graph, dependencies, nullptr, numDependencies);
}

cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* dependencies,
                                                const cudaGraphEdgeData*, size_t numDependencies, unsigned int flags) {
    if (::s2c::cpu::t) return deviceSideRefusal("cudaStreamUpdateCaptureDependencies");
    std::lock_guard<std::recursive_mutex> g(st().lock);
    auto it = stream ? captures().find(stream) : captures().end();
    if (it == captures().end()) return fail(cudaErrorStreamCaptureUnmatched, "cudaStreamUpdateCaptureDependencies: the stream is not capturing");
    Capture& c = it->second;
    std::vector<cudaGraphNode_t> deps(dependencies, dependencies + numDependencies);
    if (flags == cudaStreamAddCaptureDependencies) {
        if (c.last) deps.insert(deps.begin(), c.last);
    } else if (flags != cudaStreamSetCaptureDependencies) {
        return fail(cudaErrorInvalidValue, "cudaStreamUpdateCaptureDependencies: flags %u", flags);
    }
    c.last = joinDeps(c.graph, deps.data(), deps.size());
    return cudaSuccess;
}

cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t stream, cudaGraphNode_t* dependencies, size_t numDependencies,
                                                unsigned int flags) {
    return cudaStreamUpdateCaptureDependencies(stream, dependencies, nullptr, numDependencies, flags);
}

// w14: peer access between GPUs. A program here uses one GPU (cudaGetDeviceCount answers 1), so there is no peer.
// w31gy: with s2cc -devices=N there are peers, and all of them can reach each other's memory (it is one memory).
static cudaError_t peerCheck(const char* what, int a, int b) {
    int n = 0;
    if (cudaError_t e = cudaGetDeviceCount(&n)) return e;
    if (a < 0 || a >= n || b < 0 || b >= n) return fail(cudaErrorInvalidDevice, "%s: no device %d", what, (a < 0 || a >= n) ? a : b);
    return cudaSuccess;
}
cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
    if (!canAccessPeer) return fail(cudaErrorInvalidValue, "cudaDeviceCanAccessPeer: canAccessPeer is null");
    if (cudaError_t e = peerCheck("cudaDeviceCanAccessPeer", device, peerDevice)) return e;
    *canAccessPeer = device != peerDevice;   // one device: 0
    return cudaSuccess;
}
cudaError_t cudaDeviceGetP2PAttribute(int* value, cudaDeviceP2PAttr attr, int srcDevice, int dstDevice) {
    if (!value) return fail(cudaErrorInvalidValue, "cudaDeviceGetP2PAttribute: value is null");
    if (attr < cudaDevP2PAttrPerformanceRank || attr > cudaDevP2PAttrCudaArrayAccessSupported)
        return fail(cudaErrorInvalidValue, "cudaDeviceGetP2PAttribute: unknown attribute %d", int(attr));
    if (srcDevice == dstDevice) return fail(cudaErrorInvalidDevice, "cudaDeviceGetP2PAttribute: the two devices are the same");
    if (cudaError_t e = peerCheck("cudaDeviceGetP2PAttribute", srcDevice, dstDevice)) return e;
    *value = attr != cudaDevP2PAttrPerformanceRank;   // two devices only with -devices=N (w31gy): one memory, the CPU's own atomics
    return cudaSuccess;
}
cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
    if (cudaError_t e = peerCheck("cudaDeviceEnablePeerAccess", 0, peerDevice)) return e;
    if (deviceTotal() > 1) {   // w31gy
        if (flags) return fail(cudaErrorInvalidValue, "cudaDeviceEnablePeerAccess: flags must be 0");
        if (peerDevice == ::s2c::deviceNow) return fail(cudaErrorInvalidDevice, "cudaDeviceEnablePeerAccess: device %d is the current device", peerDevice);
        std::lock_guard<std::recursive_mutex> g(st().lock);
        if (!st().peers.insert({::s2c::deviceNow, peerDevice}).second)
            return fail(cudaErrorPeerAccessAlreadyEnabled, "cudaDeviceEnablePeerAccess: access from device %d to device %d is already enabled", ::s2c::deviceNow, peerDevice);
        return cudaSuccess;
    }
    return fail(cudaErrorInvalidDevice, "cudaDeviceEnablePeerAccess: a program here uses one GPU, so there is no peer");
}
cudaError_t cudaDeviceDisablePeerAccess(int peerDevice) {
    if (cudaError_t e = peerCheck("cudaDeviceDisablePeerAccess", 0, peerDevice)) return e;
    if (deviceTotal() > 1) {   // w31gy
        std::lock_guard<std::recursive_mutex> g(st().lock);
        if (st().peers.erase({::s2c::deviceNow, peerDevice})) return cudaSuccess;
    }
    return fail(cudaErrorPeerAccessNotEnabled, "cudaDeviceDisablePeerAccess: peer access was never enabled");
}

#include "s2c_share.inc"
