// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// SSD2CUDA CPU mode: runs kernels that s2cc also compiled as C++ (see s2c_cpu.h) on the CPU's cores.
//
// The blocks of a launch are shared out among worker threads (one per core). Within a block, a kernel
// that never calls __syncthreads() runs its CUDA threads one after another. A kernel that does gets
// one fiber per CUDA thread (its own stack): each fiber runs until it reaches the barrier or ends, and
// when every fiber of the block has, they all continue. If s2cc could split the kernel at its barriers
// (PerBlock), it is called once per block and runs the block's threads in loops between them itself.
// __shared__ variables become `static thread_local` (s2cc), so the fibers of a block, which all run on
// one worker, share them; a worker runs one block at a time.
//
// Fibers switch with a few instructions of assembly (s2c_switch, below) rather than swapcontext,
// which on macOS makes a system call (for the signal mask) at every switch. On Windows they are the
// system's fibers (CreateFiberEx, SwitchToFiber): its x64 convention saves more registers (rdi, rsi,
// xmm6-15) and the system keeps each stack's bounds in the thread's TEB, which SwitchToFiber updates.

#include "s2c_cpu.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>

// void s2c_switch(void** saveSP, void* nextSP): saves the callee-saved registers on the current stack,
// stores the stack pointer in *saveSP, and continues on the stack nextSP with the registers saved there.
#if defined(__APPLE__)
#define S2C_SYM(name) "_" #name
#else
#define S2C_SYM(name) #name
#endif
#if defined(__x86_64__)
asm(".text\n.globl " S2C_SYM(s2c_switch) "\n" S2C_SYM(s2c_switch) ":\n"
    "  pushq %rbp\n  pushq %rbx\n  pushq %r12\n  pushq %r13\n  pushq %r14\n  pushq %r15\n"
    "  movq %rsp, (%rdi)\n  movq %rsi, %rsp\n"
    "  popq %r15\n  popq %r14\n  popq %r13\n  popq %r12\n  popq %rbx\n  popq %rbp\n  ret\n");
const int kSavedWords = 6;   // registers below the return address
#elif defined(__aarch64__)
asm(".text\n.globl " S2C_SYM(s2c_switch) "\n.p2align 2\n" S2C_SYM(s2c_switch) ":\n"
    "  sub sp, sp, #160\n"
    "  stp x19, x20, [sp, #0]\n  stp x21, x22, [sp, #16]\n  stp x23, x24, [sp, #32]\n  stp x25, x26, [sp, #48]\n"
    "  stp x27, x28, [sp, #64]\n  stp x29, x30, [sp, #80]\n  stp d8, d9, [sp, #96]\n  stp d10, d11, [sp, #112]\n"
    "  stp d12, d13, [sp, #128]\n  stp d14, d15, [sp, #144]\n"
    "  mov x2, sp\n  str x2, [x0]\n  mov sp, x1\n"
    "  ldp x19, x20, [sp, #0]\n  ldp x21, x22, [sp, #16]\n  ldp x23, x24, [sp, #32]\n  ldp x25, x26, [sp, #48]\n"
    "  ldp x27, x28, [sp, #64]\n  ldp x29, x30, [sp, #80]\n  ldp d8, d9, [sp, #96]\n  ldp d10, d11, [sp, #112]\n"
    "  ldp d12, d13, [sp, #128]\n  ldp d14, d15, [sp, #144]\n"
    "  add sp, sp, #160\n  ret\n");
#else
#error "CPU mode needs a fiber switch for this processor (s2c_switch)"
#endif
extern "C" void s2c_switch(void** saveSP, void* nextSP);
#endif   // !_WIN32

#include <atomic>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace s2c {
namespace cpu {

thread_local Thread* t = nullptr;

int* deviceLastError();   // defined below, after Worker

namespace {

const size_t kWarpValueBytes = 64;      // largest value a warp shuffle carries

struct Fiber {
    void* sp = nullptr;   // saved stack pointer while switched out (Windows: the system fiber)
    Thread thread;
    enum State { Running, AtBarrier, AtWarp, AtMaskedWarp, AtMaskedExchange, Yielded, Done } state = Running;   // Yielded: waits for another thread (yield())
    unsigned generation = 0;   // which barrier it waits at (for __syncthreads_count and friends)
    unsigned warpMask = 0;
    size_t warpValueSize = 0;
    unsigned warpResultMask = 0;
    alignas(16) unsigned char warpInput[kWarpValueBytes];
    alignas(16) unsigned char warpResult[32][kWarpValueBytes];
    unsigned index = 0;        // linear thread index in the block (its warp is index / 32)
    char* stack = nullptr;
};

struct Job {
    const char* kernel;
    int mode;   // Mode
    void (*body)(void*);
    void* arg;
    dim3 grid, block;
    size_t sharedMem;
    unsigned long long blocks;
    std::atomic<unsigned long long> next{0};
    void (*destroy)(void*);   // frees `arg` after the launch
    void* completion;          // the runtime's record of this launch (see enqueued)
    // grid.sync(): the first thread of each block meets the other blocks' first threads here.
    std::mutex gridLock;
    std::condition_variable gridWake;
    unsigned long long gridArrived = 0, gridGeneration = 0;
    // Dynamic parallelism (MacBook, known limits): kernels this grid launched from device code. They run after
    // every block of this grid has finished, before the grid counts as complete (CUDA: a parent grid completes
    // only when its children have). Device code cannot wait for a child (no device-side cudaDeviceSynchronize in
    // CUDA 12; s2cc refuses kernels that call it), so this is one of the orders CUDA allows.
    std::mutex childLock;
    std::vector<Job*> children;
    int depth = 0;   // 0 for a launch from the host
    int device = 0;  // w31gy
};

/// One OS thread that runs blocks (the pool's threads and the launching thread).
struct Worker {
    std::vector<int> laneErrors;   // each CUDA thread's last error, for the block running now
    void* schedulerSP = nullptr;   // Windows: the worker thread's own fiber
    std::vector<Fiber> fibers;
    Fiber* current = nullptr;
    Job* job = nullptr;
    std::vector<unsigned char> dynamicShared;
    unsigned generation = 0;
    int reduce[2] = {0, 0};   // per barrier generation: the __syncthreads_count/and/or accumulator
    // Warp-level meeting points (shuffles, votes, tile syncs): per warp, the lanes that met and the values
    // they brought, double-buffered by meeting so a lane can still read one while others reach the next.
    struct Warp {
        unsigned generation = 0;
        unsigned mask[2] = {0, 0};
        alignas(16) unsigned char value[2][32][kWarpValueBytes];
    };
    std::vector<Warp> warps;
    bool warned = false;
};

thread_local Worker* tWorker = nullptr;

Worker& worker() {
    if (!tWorker) tWorker = new Worker;   // lives as long as its thread
    return *tWorker;
}

#if defined(_WIN32)
// A system fiber is made once per slot and reused: after its CUDA thread ends it waits in the loop, and
// switching to it again runs the next one (the Fiber may have moved when w.fibers grew, so it is looked
// up again each time).
void WINAPI fiberMain(void*) {
    for (;;) {
        Worker& w = worker();
        Fiber& f = *w.current;
        t = &f.thread;
        w.job->body(w.job->arg);
        w.current->state = Fiber::Done;
        SwitchToFiber(w.schedulerSP);
    }
}

void switchIn(Worker& w, Fiber& f) { SwitchToFiber(f.sp); }
void switchOut(Worker& w, Fiber& f) { SwitchToFiber(w.schedulerSP); }

void startFiber(Worker& w, Fiber& f) {
    if (!w.schedulerSP)
        w.schedulerSP = IsThreadAFiber() ? GetCurrentFiber() : ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH);
    if (!f.sp) f.sp = CreateFiberEx(64 * 1024, kFiberStack, FIBER_FLAG_FLOAT_SWITCH, fiberMain, nullptr);
    if (!w.schedulerSP || !f.sp) {
        error(cudaErrorMemoryAllocation, "CPU mode: could not create a fiber (out of memory for thread stacks?)");
        std::abort();
    }
}
#else
void fiberMain() {
    Worker& w = worker();
    Fiber& f = *w.current;
    t = &f.thread;
    w.job->body(w.job->arg);
    f.state = Fiber::Done;
    s2c_switch(&f.sp, w.schedulerSP);   // never resumed
    std::abort();
}

void switchIn(Worker& w, Fiber& f) { s2c_switch(&w.schedulerSP, f.sp); }
void switchOut(Worker& w, Fiber& f) { s2c_switch(&f.sp, w.schedulerSP); }

// A fresh fiber's stack, laid out as if s2c_switch had saved it: returning from s2c_switch enters fiberMain.
void* startStack(char* stack) {
    uintptr_t top = (reinterpret_cast<uintptr_t>(stack) + kFiberStack) & ~uintptr_t(15);
#if defined(__x86_64__)
    void** sp = reinterpret_cast<void**>(top);
    *--sp = nullptr;   // fiberMain's own return address (never used); keeps the ABI's stack alignment
    *--sp = reinterpret_cast<void*>(fiberMain);
    for (int i = 0; i < kSavedWords; ++i) *--sp = nullptr;
    return sp;
#else
    void** sp = reinterpret_cast<void**>(top - 160);
    for (int i = 0; i < 20; ++i) sp[i] = nullptr;
    sp[11] = reinterpret_cast<void*>(fiberMain);   // x30, the return address
    return sp;
#endif
}

void startFiber(Worker&, Fiber& f) {
    if (!f.stack) {
        void* s = mmap(nullptr, kFiberStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (s == MAP_FAILED) {
            error(cudaErrorMemoryAllocation, "CPU mode: out of memory for thread stacks");
            std::abort();
        }
        f.stack = static_cast<char*>(s);
    }
    f.sp = startStack(f.stack);
}
#endif

Thread threadAt(const Job& j, unsigned long long block) {
    Thread th;
    th.blockDim = j.block;
    th.gridDim = j.grid;
    th.blockIdx = {unsigned(block % j.grid.x), unsigned(block / j.grid.x % j.grid.y), unsigned(block / j.grid.x / j.grid.y)};
    th.threadIdx = {0, 0, 0};
    return th;
}

void runBlock(Worker& w, Job& j, unsigned long long block) {
    Thread base = threadAt(j, block);
    unsigned bx = j.block.x, by = j.block.y, bz = j.block.z;
    size_t n = size_t(bx) * by * bz;
    w.laneErrors.assign(n, 0);   // a CUDA thread's last error lives as long as the thread
    if (j.mode == PerBlock) {   // the body loops over the threads itself, setting threadIdx
        Thread th = base;
        t = &th;
        j.body(j.arg);
        t = nullptr;
        return;
    }
    if (j.mode == Plain) {
        Thread th = base;
        t = &th;
        for (unsigned z = 0; z < bz; ++z)
            for (unsigned y = 0; y < by; ++y)
                for (unsigned x = 0; x < bx; ++x) {
                    th.threadIdx = {x, y, z};
                    j.body(j.arg);
                }
        t = nullptr;
        return;
    }
    if (w.fibers.size() < n) w.fibers.resize(n);
    for (size_t i = 0; i < n; ++i) {
        Fiber& f = w.fibers[i];
        f.thread = base;
        f.thread.threadIdx = {unsigned(i % bx), unsigned(i / bx % by), unsigned(i / bx / by)};
        f.state = Fiber::Running;
        f.index = unsigned(i);
        startFiber(w, f);
    }
    if (w.warps.size() < (n + 31) / 32) w.warps.resize((n + 31) / 32);
    for (Worker::Warp& wp : w.warps) wp.generation = 0;
    w.generation = 0;
    w.reduce[0] = w.reduce[1] = 0;
    size_t live = n;
    while (live) {
        for (size_t i = 0; i < n; ++i) {
            Fiber& f = w.fibers[i];
            if (f.state != Fiber::Running) continue;
            w.current = &f;
            t = &f.thread;
            switchIn(w, f);
            if (f.state == Fiber::Done) --live;
        }
        // Every fiber still alive now waits, at a warp meeting point or at the block's barrier, or gave way in
        // a spin wait (yield(): cuda::barrier, cuda::pipeline). The lanes of a warp that met continue first (the
        // lanes that did not come are elsewhere: inactive, as in a divergent branch), but not while a lane of
        // that warp only gave way (it may still come); the fibers that gave way run again; only when none did
        // and no warp has lanes waiting does the barrier open for everyone.
        bool met = false, yielded = false;
        for (size_t i = 0; i < n; ++i)
            if (w.fibers[i].state == Fiber::Yielded) w.fibers[i].state = Fiber::Running, yielded = true;
        for (size_t k = 0; k < w.warps.size(); ++k) {
            unsigned mask = 0;
            bool gaveWay = false;
            for (size_t i = k * 32; i < n && i < k * 32 + 32; ++i) {
                if (w.fibers[i].state == Fiber::AtWarp) mask |= 1u << (i - k * 32);
                if (yielded && w.fibers[i].state == Fiber::Running) gaveWay = true;
            }
            if (!mask || gaveWay) continue;
            Worker::Warp& wp = w.warps[k];
            wp.mask[wp.generation & 1] = mask;
            ++wp.generation;
            for (size_t i = k * 32; i < n && i < k * 32 + 32; ++i)
                if (w.fibers[i].state == Fiber::AtWarp) w.fibers[i].state = Fiber::Running;
            met = true;
        }
        // Explicit masked barriers have their own meeting point, separate from value exchanges.
        bool maskedWaiting = false;
        for (size_t i = 0; i < n; ++i) {
            Fiber& f = w.fibers[i];
            if (f.state != Fiber::AtMaskedWarp && f.state != Fiber::AtMaskedExchange) continue;
            maskedWaiting = true;
            const size_t base = (i / 32) * 32;
            bool ready = true;
            for (size_t lane = 0; lane < 32 && base + lane < n; ++lane) {
                if (!(f.warpMask & (1u << lane))) continue;
                const Fiber& participant = w.fibers[base + lane];
                if (participant.state == Fiber::Done) continue;
                if (participant.state != f.state || participant.warpMask != f.warpMask ||
                    participant.warpValueSize != f.warpValueSize)
                    ready = false;
            }
            if (!ready) continue;
            const unsigned mask = f.warpMask;
            const Fiber::State state = f.state;
            if (state == Fiber::AtMaskedExchange) {
                unsigned arrived = 0;
                for (size_t lane = 0; lane < 32 && base + lane < n; ++lane)
                    if ((mask & (1u << lane)) && w.fibers[base + lane].state == state)
                        arrived |= 1u << lane;
                for (size_t lane = 0; lane < 32 && base + lane < n; ++lane) {
                    if (!(arrived & (1u << lane))) continue;
                    Fiber& receiver = w.fibers[base + lane];
                    receiver.warpResultMask = arrived;
                    for (size_t src = 0; src < 32; ++src)
                        if (arrived & (1u << src))
                            std::memcpy(receiver.warpResult[src], w.fibers[base + src].warpInput, f.warpValueSize);
                }
            }
            for (size_t lane = 0; lane < 32 && base + lane < n; ++lane) {
                Fiber& participant = w.fibers[base + lane];
                if ((mask & (1u << lane)) && participant.state == state)
                    participant.state = Fiber::Running;
            }
            met = true;
        }
        if (met || yielded) continue;
        if (maskedWaiting) {
            error(cudaErrorNotSupported, "CPU mode: masked warp synchronization cannot make progress");
            setSticky(cudaErrorNotSupported);
            for (size_t i = 0; i < n; ++i)
                if (w.fibers[i].state == Fiber::AtMaskedWarp || w.fibers[i].state == Fiber::AtMaskedExchange)
                    w.fibers[i].state = Fiber::Running;
            continue;
        }
        ++w.generation;
        w.reduce[w.generation & 1] = 0;
        for (size_t i = 0; i < n; ++i)
            if (w.fibers[i].state == Fiber::AtBarrier) w.fibers[i].state = Fiber::Running;
    }
    w.current = nullptr;
    t = nullptr;
}

void work(Job& j) {
    Worker& w = worker();
    w.job = &j;
    deviceNow = j.device;   // w31gy
    if (w.dynamicShared.size() < j.sharedMem) w.dynamicShared.resize(j.sharedMem);
    for (;;) {
        unsigned long long b = j.next.fetch_add(1);
        if (b >= j.blocks) break;
        runBlock(w, j, b);
    }
    w.job = nullptr;
}

/// Worker threads, started at the first launch; they wait for the next job between launches.
struct Pool {
    std::mutex m;
    std::condition_variable wake, done;
    Job* job = nullptr;
    unsigned long long serial = 0;
    int busy = 0;
    std::vector<std::thread> threads;

    explicit Pool(int n) {
        for (int i = 1; i < n; ++i)   // the launching thread is the n-th worker
            threads.emplace_back([this] { loop(); });
        for (std::thread& th : threads) th.detach();
    }

    void loop() {
        unsigned long long seen = 0;
        for (;;) {
            Job* j;
            {
                std::unique_lock<std::mutex> l(m);
                wake.wait(l, [&] { return serial != seen; });
                seen = serial;
                j = job;
            }
            work(*j);
            std::lock_guard<std::mutex> l(m);
            if (--busy == 0) done.notify_all();
        }
    }

    void run(Job& j) {
        {
            std::lock_guard<std::mutex> l(m);
            job = &j;
            busy = int(threads.size());
            ++serial;
        }
        wake.notify_all();
        work(j);
        std::unique_lock<std::mutex> l(m);
        done.wait(l, [&] { return busy == 0; });
    }
};

}  // namespace

int workerCount() {
    static const int n = [] {
        if (const char* e = std::getenv("SSD2CUDA_CPU_THREADS"); e && std::atoi(e) > 0) return std::atoi(e);
        unsigned h = std::thread::hardware_concurrency();
        return h ? int(h) : 4;
    }();
    return n;
}

/// Runs queued launches in order, on its own thread (so a launch returns at once, as in CUDA: the
/// program may go on to change memory that a running kernel waits for). It is also a worker.
struct Dispatcher {
    std::mutex m;
    std::condition_variable wake;
    std::deque<Job*> queue;

    Dispatcher() { std::thread([this] { loop(); }).detach(); }

    /// The grids `j` launched from device code, and theirs, in the order each block launched them (see Job::children).
    static void runChildren(Pool& pool, Job& j) {
        for (;;) {
            std::vector<Job*> kids;
            {
                std::lock_guard<std::mutex> l(j.childLock);
                kids.swap(j.children);
            }
            if (kids.empty()) return;
            for (Job* c : kids) {
                if (c->blocks == 1) work(*c);
                else pool.run(*c);
                runChildren(pool, *c);
                c->destroy(c->arg);
                delete c;
            }
        }
    }

    void push(Job* j) {
        {
            std::lock_guard<std::mutex> l(m);
            queue.push_back(j);
        }
        wake.notify_one();
    }

    void loop() {
        Pool pool(workerCount());
        for (;;) {
            Job* j;
            {
                std::unique_lock<std::mutex> l(m);
                wake.wait(l, [&] { return !queue.empty(); });
                j = queue.front();
                queue.pop_front();
            }
            if (j->blocks == 0) j->body(j->arg);   // host work in the queue (cudaMemcpyAsync)
            else if (j->blocks == 1) work(*j);     // nothing to share out
            else pool.run(*j);
            runChildren(pool, *j);
            j->destroy(j->arg);
            finished(j->completion);
            delete j;
        }
    }
};

Dispatcher& dispatcher(int device) {   // w31gy: one queue and one set of worker threads for each device
    // Never destroyed: its thread waits on `wake` until the program ends, and on Linux (glibc) destroying
    // a condition variable that a thread still waits on blocks, so a static object would hang at exit.
    static Dispatcher* d = new Dispatcher;
    if (device == 0) return *d;
    static std::mutex m;
    static Dispatcher* others[kMaxDevices];
    std::lock_guard<std::mutex> l(m);
    if (!others[device]) others[device] = new Dispatcher;
    return *others[device];
}

bool splitEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("SSD2CUDA_CPU_SPLIT");
        return !(e && std::string(e) == "0");
    }();
    return on;
}

void run(const char* kernel, int mode, void (*body)(void*), void* arg, void (*destroy)(void*), bool mayUseDeviceHeap) {
    Job* parent = t ? worker().job : nullptr;   // a launch from device code: the grid that launches it
    if (t && !parent) { rejectDeviceLaunch(kernel); destroy(arg); return; }
    Job* j = new Job;
    j->kernel = kernel;
    j->mode = mode;
    j->body = body;
    j->arg = arg;
    j->destroy = destroy;
    auto reject = [&](const std::string& why) {
        error(cudaErrorInvalidConfiguration, (std::string(kernel) + why).c_str());
        destroy(arg);
        delete j;
    };
    bool cooperative = takeCooperative();
    j->device = parent ? parent->device : takeDevice();   // w31gy
    if (j->device < 0) {
        dim3 g, b;
        size_t shared;
        takeConfig(&g, &b, &shared);
        error(cudaErrorInvalidResourceHandle, (std::string(kernel) + ": the stream belongs to another device than the current one").c_str());
        destroy(arg);
        delete j;
        return;
    }
    if (!takeConfig(&j->grid, &j->block, &j->sharedMem)) return reject(" was called without a <<<grid, block>>> launch configuration");
    dim3 g = j->grid, b = j->block;
    unsigned long long threads = (unsigned long long)b.x * b.y * b.z;
    if (!g.x || !g.y || !g.z || !threads) return reject(": grid and block sizes must be at least 1");
    if (threads > 1024 || b.z > 64) return reject(": more than 1024 threads per block (CUDA's limit)");
    j->blocks = (unsigned long long)g.x * g.y * g.z;
    if (cooperative && j->blocks > (unsigned long long)workerCount()) {
        error(cudaErrorCooperativeLaunchTooLarge, (std::string(kernel) + ": a cooperative launch may have at most " +
              std::to_string(workerCount()) + " blocks in CPU mode (one per worker thread, SSD2CUDA_CPU_THREADS)").c_str());
        destroy(arg);
        delete j;
        return;
    }
    if (parent) {   // see Job::children
        if (parent->depth + 1 > 24) {   // CUDA's limit on nesting
            error(static_cast<cudaError_t>(65), // cudaErrorLaunchMaxDepthExceeded
                  (std::string(kernel) + ": launches from device code nest deeper than 24 levels").c_str());
            destroy(arg);
            delete j;
            return;
        }
        j->depth = parent->depth + 1;
        j->completion = nullptr;
        if (mayUseDeviceHeap) markDeviceHeapUseAtLaunch();
        std::lock_guard<std::mutex> l(parent->childLock);
        parent->children.push_back(j);
        return;
    }
    if (!noteLaunch(kernel, mayUseDeviceHeap)) { destroy(arg); delete j; return; }
    j->completion = enqueued(kernel, j->device);
    dispatcher(j->device).push(j);
}

int* deviceLastError() {   //
    if (!t) return nullptr;
    Worker& w = worker();
    const size_t i = (size_t(t->threadIdx.z) * t->blockDim.y + t->threadIdx.y) * t->blockDim.x + t->threadIdx.x;
    if (i >= w.laneErrors.size()) w.laneErrors.resize(i + 1, 0);
    return &w.laneErrors[i];
}

void unavailable(const char* kernel) {
    dim3 g, b;
    size_t shared;
    takeConfig(&g, &b, &shared);
    error(cudaErrorNotSupported, (std::string(kernel) + " cannot run on the CPU yet; see the s2cc message when it was built").c_str());
}

void unavailableOnGpu(const char* kernel, const char* reason) {
    dim3 g, b;
    size_t shared;
    takeConfig(&g, &b, &shared);
    error(cudaErrorNotSupported, (std::string(kernel) + " cannot run on this GPU: " + reason +
                                  " (it runs on the CPU with SSD2CUDA_DEVICE=cpu)").c_str());
}

void rejectDeviceLaunch(const char* kernel) {
    dim3 g, b;
    size_t shared;
    takeConfig(&g, &b, &shared);
    // No State::lock here: the host may hold it while waiting for this parent to finish.
    error(cudaErrorNotSupported, (std::string(kernel) +
          ": launching kernels from device code (dynamic parallelism) is not supported in CPU mode").c_str());
    setSticky(cudaErrorNotSupported);
}

void unavailableAnywhere(const char* kernel, const char* reason) {   //
    dim3 g, b;
    size_t shared;
    takeConfig(&g, &b, &shared);
    error(cudaErrorNotSupported, (std::string(kernel) + " cannot run on this GPU: " + reason +
                                  " (and it cannot run on the CPU either)").c_str());
}

void runInQueue(const char* what, void (*fn)(void*), void* arg, void (*destroy)(void*), int device) {
    Job* j = new Job;
    j->kernel = what;
    j->mode = Plain;
    j->body = fn;
    j->arg = arg;
    j->destroy = destroy;
    j->blocks = 0;
    j->device = device;
    j->completion = enqueued(what, device);
    dispatcher(device).push(j);
}

void syncthreads() {
    Worker& w = worker();
    Fiber* f = w.current;
    if (!f) {   // s2cc decides which kernels need fibers; this one was not expected to wait
        // Its results are wrong, so the program must not finish as if it worked: a sticky error (error()
        // is not for these threads, see setSticky).
        if (!w.warned) {
            w.warned = true;
            std::fprintf(stderr, "[ssd2cuda] CPU mode: %s: __syncthreads() in a kernel that was not built for it "
                         "(an s2cc bug); its results are wrong\n", w.job ? w.job->kernel : "a kernel");
        }
        setSticky(cudaErrorLaunchFailure);
        return;
    }
    f->state = Fiber::AtBarrier;
    f->generation = w.generation;
    switchOut(w, *f);
    t = &f->thread;
}

void gridSync() {
    Worker& w = worker();
    Fiber* f = w.current;
    Job* j = w.job;
    if (!f || !j) {   // threads running one after another: s2cc gives kernels with grid.sync() fibers
        error(cudaErrorLaunchFailure, "CPU mode: grid.sync() in a kernel that was not built for it (an s2cc bug)");
        return;
    }
    if (j->blocks > (unsigned long long)workerCount()) {   // the blocks cannot all run at once: it would wait forever
        if (!w.warned) {
            w.warned = true;
            std::fprintf(stderr, "[ssd2cuda] CPU mode: %s: grid.sync() with %llu blocks, but only %d run at once "
                         "(launch it with cudaLaunchCooperativeKernel and at most that many blocks); its results are wrong\n",
                         j->kernel, j->blocks, workerCount());
        }
        setSticky(cudaErrorCooperativeLaunchTooLarge);
        return;
    }
    syncthreads();   // the whole block is here
    if (f->index == 0 && j->blocks > 1) {
        std::unique_lock<std::mutex> l(j->gridLock);
        unsigned long long g = j->gridGeneration;
        if (++j->gridArrived == j->blocks) {
            j->gridArrived = 0;
            ++j->gridGeneration;
            j->gridWake.notify_all();
        } else {
            j->gridWake.wait(l, [&] { return j->gridGeneration != g; });
        }
    }
    syncthreads();   // the block goes on once its first thread has met the other blocks
}

void yield() {
    Worker& w = worker();
    Fiber* f = w.current;
    if (!f) return;   // threads running one after another: nobody else to wait for (s2cc gives such kernels fibers)
    f->state = Fiber::Yielded;
    switchOut(w, *f);
    t = &f->thread;
}

int syncthreads(int predicate, int op) {
    Worker& w = worker();
    unsigned gen = w.generation;
    int& acc = w.reduce[gen & 1];
    if (op == 0) acc += predicate != 0;
    else if (op == 1) acc += predicate == 0;   // counts the threads where it is false
    else acc += predicate != 0;
    syncthreads();
    int r = w.reduce[gen & 1];
    return op == 0 ? r : op == 1 ? r == 0 : r != 0;
}

void syncWarp(unsigned mask) {
    Worker& w = worker();
    Fiber* f = w.current;
    if (!f) return;
    if (!(mask & (1u << (f->index % 32)))) {
        error(cudaErrorInvalidValue, "CPU mode: syncwarp mask excludes its caller");
        setSticky(cudaErrorInvalidValue);
        return;
    }
    f->warpMask = mask;
    f->warpValueSize = 0;
    f->state = Fiber::AtMaskedWarp;
    switchOut(w, *f);
    t = &f->thread;
}

unsigned maskedWarpExchange(unsigned mask, const void* value, size_t size, const void** values) {
    Worker& w = worker();
    Fiber* f = w.current;
    if (!f) return warpExchange(value, size, values);
    if (size > kWarpValueBytes || !(mask & (1u << (f->index % 32)))) {
        error(cudaErrorInvalidValue, "CPU mode: invalid masked warp exchange");
        setSticky(cudaErrorInvalidValue);
        for (int lane = 0; lane < 32; ++lane) values[lane] = value;
        return 0;
    }
    f->warpMask = mask;
    f->warpValueSize = size;
    f->warpResultMask = 0;
    if (size) std::memcpy(f->warpInput, value, size);
    f->state = Fiber::AtMaskedExchange;
    switchOut(w, *f);
    t = &f->thread;
    for (int lane = 0; lane < 32; ++lane) values[lane] = f->warpResult[lane];
    return f->warpResultMask;
}

unsigned warpExchange(const void* value, size_t size, const void** values) {
    Worker& w = worker();
    Fiber* f = w.current;
    if (size > kWarpValueBytes) {
        error(cudaErrorNotSupported, "CPU mode: a warp shuffle of a value larger than 64 bytes");
        size = kWarpValueBytes;
    }
    if (!f) {   // threads running one after another: this lane is alone
        unsigned lane = t ? ((t->threadIdx.z * t->blockDim.y + t->threadIdx.y) * t->blockDim.x + t->threadIdx.x) % 32 : 0;
        for (int l = 0; l < 32; ++l) values[l] = value;
        return 1u << lane;
    }
    Worker::Warp& wp = w.warps[f->index / 32];
    unsigned slot = wp.generation & 1, lane = f->index % 32;
    if (size) std::memcpy(wp.value[slot][lane], value, size);
    f->state = Fiber::AtWarp;
    switchOut(w, *f);
    t = &f->thread;
    for (int l = 0; l < 32; ++l) values[l] = wp.value[slot][l];
    return wp.mask[slot];
}

void* dynamicShared() {
    Worker& w = worker();
    return w.dynamicShared.empty() ? nullptr : w.dynamicShared.data();
}

void assertFail(const char* expression, const char* file, int line) {
    const Thread* th = t;
    std::fflush(stdout);
    if (th)
        std::fprintf(stderr, "%s:%d: block: [%u,%u,%u], thread: [%u,%u,%u] Assertion `%s` failed.\n", file, line,
                     th->blockIdx.x, th->blockIdx.y, th->blockIdx.z, th->threadIdx.x, th->threadIdx.y, th->threadIdx.z,
                     expression);
    else
        std::fprintf(stderr, "%s:%d: Assertion `%s` failed.\n", file, line, expression);
    setSticky(cudaErrorAssert);
}

}  // namespace cpu
}  // namespace s2c
