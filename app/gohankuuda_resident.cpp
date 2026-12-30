// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// GohanKuuda resident service.
// It watches one inbox folder:
//   inbox/NAME.cu          one CUDA file                    -> build with s2cc, then run it
//   inbox/NAME/            a folder of .cu/.cpp/.h files    -> all .cu and .cpp files are built together, -I the folder
//   inbox/NAME.cpu.cu  or  a folder named NAME.cpu          -> run on the CPU (SSD2CUDA_DEVICE=cpu) instead of the GPU
//   inbox/NAME.gpu.cu  or  a folder named NAME.gpu          -> run on the GPU even when DEFAULT_DEVICE=cpu
// Results go to outbox/<time>_<NAME>/: build.log, run.log, result.txt, ssd2cuda.status (the program's own status
// file, the one the shared menu bar Monitor reads), and the sources as they were given.
// One job at a time. Each job waits while the 1-minute load of the other programs is 6 or more, or the number of processors when its program was built before and less than 40% of them are free (at most 10 minutes), runs at nice 10, and has
// time limits (build 300 s, run 60 s; RUN_LIMIT in the environment changes the run limit). A job that is still being
// copied (changed in the last 3 seconds) is left for the next scan. status.txt says what the service is doing.
// Stop it with Ctrl-C or SIGTERM; a running job is stopped and recorded as "stopped". It also stops when the program
// that started it ends (v6.4).
//
// Memory:
//   places   main memory (hw.memsize; free + inactive + speculative pages from host_statistics64 count as available),
//            the GPU (from gohankuuda_memprobe: Metal's recommendedMaxWorkingSetSize and maxBufferLength, and whether
//            the GPU shares the main memory), and the disk chosen for disk-backed storage (its free space, if chosen).
//   maximum  usable = available - reserve, reserve = max(2 GiB, total / 8) so the system keeps room.
//            For a GPU job the GPU part is at most min(working set, usable) when the GPU shares the main memory,
//            else min(working set, the GPU's own memory as Metal reports it); one buffer is at most maxBufferLength.
//   disk memory that does not fit in
//            the main memory goes to the swap files on the disk that holds /System/Volumes/VM, and disk-backed storage
//            goes to the chosen disk. For each of these disks: room = free - disk reserve, disk reserve =
//            min(max(10 GiB, disk size / 10), 20 GiB): a tenth of the disk, but at least 10 GiB and at most 20 GiB
//            (APFS gives the size of the whole container, 2 TB on the iMac, so a tenth alone was larger than the free
//            space; iMac 2026-11-08 07:21). The cap is min(usable, the smallest room), so a job never fills a disk.
//   budget   MEM_LIMIT_MIB (set by the menu's slider, in MiB; 0 = up to the cap) gives budget = min(limit, cap).
//            Without MEM_LIMIT_MIB: MEM_FRACTION percent (100, 75 or 50; default 100) of the cap, as before.
//            The GPU part is min(gpu maximum, budget) with the slider, the old percentage without it.
//            Fixed when the job starts, and lowered (or raised again, up to the cap at the start) by the live guard.
//            The job gets it as GOHANKUUDA_MEM_BUDGET (bytes) and GOHANKUUDA_GPU_BUDGET, and the service watches the
//            program's physical footprint (proc_pid_rusage ri_phys_footprint, which on macOS includes its GPU memory):
//            over the budget, the program is stopped and the job is recorded as "over the memory budget".
//   status.txt carries these numbers (mem_*, gpu_*, disk_*) every 2 seconds for the menu's gauges.
//
// Live guard (v6.12): the menu's limits hold for the running job too. settings.txt is read again while a program runs. A
//   changed run_limit, mem_limit_mib, mem_fraction or disk_limit counts once it has stayed the same for 2 seconds (a slider
//   passes through small values while it is dragged). A program that is over a limit then is stopped at once:
//   "over the time limit", "over the memory budget" (all processes of the job together, looked at 20 times a second) or
//   "over the pseudo VRAM limit" (what the program holds on the disk, from its own status file). More pseudo VRAM than at the
//   start, the device and the folder count from the next job. "Stop this job" in the menu writes the job's name to
//   <root>/stop_job: the job ends as "stopped from the menu", also while it waits or builds.
//   Work already handed to the GPU cannot be taken back: a kernel that runs then still runs to its end.
//
// Cleanup (v6.16): while no job waits, the files s2cc left in the engine's build/s2c more than clean_days days ago (settings.txt:
//   0 = never, 1 to 3650) are removed: a minute after the start, then every 6 hours. clean_days=auto (v6.17, also without the
//   line): a day, and what is left may take only so much as the disk's free space allows (Cleanup.h: allowance); looked at
//   after every job too, and every hour. "Clean up now" in the menu
//   writes <root>/clean_now: then those older than an hour go. What is removed and what never is: Cleanup.h. clean.txt says what
//   the last cleanup did. The jobs' results (outbox/) are never touched.
#include "SafeMax.h"
#include "Programs.h"
#include "Cleanup.h"
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <spawn.h>
#include <string>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <algorithm>
#include <map>
#include <cstdint>
#include <libproc.h>
#include <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
extern char** environ;

static volatile sig_atomic_t gStop = 0;
static volatile sig_atomic_t gAlone = 0;   // the program that started this service is gone (see main)
static void onStop(int) { gStop = 1; }
static std::string gRoot, gEngine;
static std::map<std::string, std::string> gGpu;   // from gohankuuda_memprobe, read once
static uint64_t num(const std::string& s) { return s.empty() ? 0 : strtoull(s.c_str(), nullptr, 10); }

// Settings. The menu writes <root>/settings.txt
// (device, run_limit, mem_limit_mib, mem_fraction; written to a temporary file and renamed, so it is never half written)
// and never restarts the service for a setting. The service reads the file when it starts a job and fixes that job's
// values then, so a running job keeps its own budget and limit, and the next job takes the new ones. A value that is
// missing or out of range in the file falls back to the environment variable of the same meaning (older menus).
static bool digits(const std::string& s) { return !s.empty() && s.size() <= 12 && s.find_first_not_of("0123456789") == std::string::npos; }
static std::string setting(const char* key, const char* envName) {
    std::string v;
    if (FILE* f = fopen((gRoot + "/settings.txt").c_str(), "r")) {
        char line[256]; const size_t kl = strlen(key);
        while (fgets(line, sizeof line, f))
            if (!strncmp(line, key, kl) && line[kl] == '=') { v = line + kl + 1; v.erase(v.find_last_not_of("\r\n") + 1); }
        fclose(f);
    }
    std::string k = key;
    bool ok = k == "device" ? (v == "cpu" || v == "gpu")
            : k == "run_limit" ? (digits(v) && num(v) >= 1 && num(v) <= 86400)
            : k == "mem_limit_mib" ? (digits(v) && num(v) <= (1ull << 30))
            : k == "mem_fraction" ? (digits(v) && num(v) >= 10 && num(v) <= 100)
            : k == "clean_days" ? (v == "auto" || (digits(v) && num(v) <= 3650))
            : k == "disk_limit" ? (v == "off" || v == "max" || (digits(v) && num(v) >= 1 && num(v) <= (1ull << 30)))
            : k == "disk_dir" ? (!v.empty() && v[0] == '/' && v.size() < 1000 && v.find("/..") == std::string::npos) : false;
    if (ok) return v;
    const char* e = getenv(envName); return e ? e : "";
}

struct Mem {
    uint64_t total = 0, avail = 0, reserve = 0, usable = 0, gpuWorkingSet = 0, gpuMaxBuffer = 0, gpuMax = 0;
    uint64_t budget = 0, gpuBudget = 0, diskFree = 0; int fraction = 100; bool unified = false;
    uint64_t swapFree = 0, swapSize = 0, diskSize = 0, diskRoom = UINT64_MAX, cap = 0, limit = 0;  // limit 0 = up to the cap
    std::string diskMount, diskKind, diskUuid;
    uint64_t chosenRoom = 0;   // the most the chosen disk may hold on this Mac (SafeMax.h), for disk-backed storage
};
static Mem memNow() {
    Mem m;
    size_t len = sizeof m.total; sysctlbyname("hw.memsize", &m.total, &len, nullptr, 0);
    vm_statistics64_data_t vm{}; mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT; vm_size_t page = 4096;
    host_page_size(mach_host_self(), &page);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS)
        m.avail = (uint64_t(vm.free_count) + vm.inactive_count) * page;
    m.reserve = std::min(std::max<uint64_t>(2ull << 30, m.total / 8), m.total / 4);   // v6.23: a Mac with 4 GB never had 2 GB to spare, and no job ever ran
    m.usable = m.avail > m.reserve ? m.avail - m.reserve : 0;
    m.gpuWorkingSet = num(gGpu["gpu_working_set"]); m.gpuMaxBuffer = num(gGpu["gpu_max_buffer"]); m.unified = gGpu["gpu_unified"] == "1";
    m.gpuMax = m.unified ? std::min(m.gpuWorkingSet, m.usable) : m.gpuWorkingSet;
    // The disk chosen for disk-backed storage, if any (the runtime's own selection record).
    if (FILE* s = fopen((std::string(getenv("HOME") ? getenv("HOME") : "") + "/Library/Application Support/GohanKuuda/disk_selection").c_str(), "r")) {
        char line[1024];
        while (fgets(line, sizeof line, s)) {
            if (!strncmp(line, "mount=", 6)) { m.diskMount = line + 6; m.diskMount.erase(m.diskMount.find_last_not_of("\r\n") + 1); }
            if (!strncmp(line, "uuid=", 5)) { m.diskUuid = line + 5; m.diskUuid.erase(m.diskUuid.find_last_not_of("\r\n") + 1); }
            if (!strncmp(line, "kind=", 5)) { m.diskKind = line + 5; m.diskKind.erase(m.diskKind.find_last_not_of("\r\n") + 1); }
        }
        fclose(s);
        struct statfs fs; if (!m.diskMount.empty() && statfs(m.diskMount.c_str(), &fs) == 0) { m.diskFree = uint64_t(fs.f_bavail) * fs.f_bsize; m.diskSize = uint64_t(fs.f_blocks) * fs.f_bsize; }
    }
    // Room on each disk the job's memory can reach: free - min(max(10 GiB, size / 10), 20 GiB).
    auto room = [](uint64_t freeB, uint64_t sizeB) -> uint64_t { uint64_t r = std::min<uint64_t>(std::max<uint64_t>(10ull << 30, sizeB / 10), 20ull << 30); return freeB > r ? freeB - r : 0; };
    struct statfs vm2;
    if (statfs("/System/Volumes/VM", &vm2) == 0 || statfs("/", &vm2) == 0) {
        m.swapFree = uint64_t(vm2.f_bavail) * vm2.f_bsize; m.swapSize = uint64_t(vm2.f_blocks) * vm2.f_bsize;
        m.diskRoom = room(m.swapFree, m.swapSize);
    } else m.diskRoom = 0;  // the swap disk cannot be read: nothing is given rather than guessing
    if (!m.diskMount.empty() && m.diskSize) { m.chosenRoom = safemax::limitNow(m.diskFree, m.diskSize); m.diskRoom = std::min(m.diskRoom, room(m.diskFree, m.diskSize)); }
    m.cap = std::min(m.usable, m.diskRoom);
    m.gpuMax = std::min(m.gpuMax, m.cap);
    std::string lm = setting("mem_limit_mib", "MEM_LIMIT_MIB");
    if (digits(lm) && num(lm) <= (1ull << 30)) {
        m.limit = num(lm) << 20;
        m.budget = m.limit ? std::min(m.limit, m.cap) : m.cap;
        m.gpuBudget = std::min(m.gpuMax, m.budget);
    } else {
        std::string f = setting("mem_fraction", "MEM_FRACTION"); int fr = digits(f) ? int(num(f)) : 100; m.fraction = fr >= 10 && fr <= 100 ? fr : 100;
        m.budget = m.cap / 100 * m.fraction; m.gpuBudget = m.gpuMax / 100 * m.fraction;
    }
    return m;
}
static std::string memLines(const Mem& m) {
    char b[1800];
    snprintf(b, sizeof b,
             "mem_total=%llu\nmem_available=%llu\nmem_reserve=%llu\nmem_usable=%llu\nmem_fraction=%d\nmem_budget=%llu\n"
             "gpu_name=%s\ngpu_working_set=%llu\ngpu_max_buffer=%llu\ngpu_unified=%d\ngpu_max=%llu\ngpu_budget=%llu\n"
             "disk_mount=%s\ndisk_free=%llu\nswap_free=%llu\nswap_size=%llu\ndisk_room=%llu\nmem_cap=%llu\nmem_limit=%llu\nchosen_room=%llu\n",
             (unsigned long long)m.total, (unsigned long long)m.avail, (unsigned long long)m.reserve, (unsigned long long)m.usable,
             m.fraction, (unsigned long long)m.budget, gGpu["gpu_name"].c_str(), (unsigned long long)m.gpuWorkingSet,
             (unsigned long long)m.gpuMaxBuffer, int(m.unified), (unsigned long long)m.gpuMax, (unsigned long long)m.gpuBudget,
             m.diskMount.c_str(), (unsigned long long)m.diskFree, (unsigned long long)m.swapFree, (unsigned long long)m.swapSize,
             (unsigned long long)m.diskRoom, (unsigned long long)m.cap, (unsigned long long)m.limit, (unsigned long long)m.chosenRoom);
    return b;
}
static std::string gib(uint64_t v) { char b[32]; snprintf(b, sizeof b, "%.2f GiB", v / 1073741824.0); return b; }
static uint64_t gPeak = 0;      // peak footprint of the last program run
static uint64_t gJobBudget = 0; // footprint budget of the program being run (0 = none)

static std::string now(const char* fmt) { char b[64]; time_t t = time(nullptr); strftime(b, sizeof b, fmt, localtime(&t)); return b; }
static bool isDir(const std::string& p) { struct stat s; return stat(p.c_str(), &s) == 0 && S_ISDIR(s.st_mode); }
static bool endsWith(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }
static void logLine(const std::string& m) {
    std::string line = now("%Y-%m-%d %H:%M:%S ") + m + "\n";
    fputs(line.c_str(), stdout); fflush(stdout);
    if (FILE* f = fopen((gRoot + "/service.log").c_str(), "a")) { fputs(line.c_str(), f); fclose(f); }
}
/// "name=value" lines of a small file in the service's folder
static std::map<std::string, std::string> pairs(const std::string& path) {
    std::map<std::string, std::string> m; FILE* f = fopen(path.c_str(), "r"); if (!f) return m;
    char line[512]; while (fgets(line, sizeof line, f)) { std::string l = line; l.erase(l.find_last_not_of("\r\n") + 1); const auto eq = l.find('='); if (eq != std::string::npos) m[l.substr(0, eq)] = l.substr(eq + 1); }
    fclose(f); return m;
}
// v6.23: can this Mac's GPU be used? A Mac without a Metal GPU, and one whose GPU or driver gives wrong answers, had only failing jobs. Before the first
// job on the GPU a small program with known answers runs there (gpu_check.cu). Its result is kept in gpu_check.txt for this GPU, this macOS and this
// engine. When it is bad, jobs run on the CPU until the menu asks for another check (it removes the file). "running" that is left over means that the
// Mac or the app stopped during the check: the GPU is not tried again by itself then.
static std::string gGpuKey; static bool gChecking = false;
static std::string checkProgram() { return gRoot + "/gohankuuda_gpucheck"; }
static std::pair<std::string, std::string> gpuState() {   // none, new, checking, ok, bad; and why
    if (gGpu["gpu_name"] == "none") return {"none", "no Metal GPU"};
    if (gChecking) return {"checking", ""};
    auto c = pairs(gRoot + "/gpu_check.txt"); if (gGpuKey.empty() || c["key"] != gGpuKey) return {"new", ""};
    return c["result"] == "ok" ? std::make_pair(std::string("ok"), std::string()) : std::make_pair(std::string("bad"), c["result"] == "running" ? std::string("the check did not end") : c["why"]);
}
static void status(const std::string& state, const std::string& job) {
    std::string tmp = gRoot + "/status.txt.tmp";
    if (FILE* f = fopen(tmp.c_str(), "w")) {
        fprintf(f, "state=%s\njob=%s\npid=%d\ntime=%ld\n%s", state.c_str(), job.c_str(), int(getpid()), long(time(nullptr)),
                memLines(memNow()).c_str());
        const auto g = gpuState(); fprintf(f, "gpu_state=%s\ngpu_why=%s\n", g.first.c_str(), g.second.c_str());
        if (gJobBudget) fprintf(f, "job_budget=%llu\njob_peak=%llu\n", (unsigned long long)gJobBudget, (unsigned long long)gPeak);
        fclose(f); rename(tmp.c_str(), (gRoot + "/status.txt").c_str());
    }
}
static time_t newest(const std::string& p) {   // newest change time of a file or of anything in a folder
    struct stat s; if (lstat(p.c_str(), &s) != 0) return 0;
    time_t t = std::max(s.st_mtime, s.st_ctime);
    if (S_ISDIR(s.st_mode)) if (DIR* d = opendir(p.c_str())) {
        while (dirent* e = readdir(d)) if (e->d_name[0] != '.') t = std::max(t, newest(p + "/" + e->d_name));
        closedir(d);
    }
    return t;
}
static double load1() { double l[3]; return getloadavg(l, 3) == 3 ? l[0] : 0; }

// Runs argv in dir with stdout and stderr to logPath, nice 10, its own process group, a time limit in seconds.
// Returns the exit code, 128+signal, -1 if it could not start, -2 if over the limit, -3 if the service was stopped,
// -4 if its physical footprint went over gJobBudget (when set), -5 if the menu asked to stop it, -6 if it holds more pseudo
// VRAM than the menu's limit now. The peak footprint seen is left in gPeak.
static std::string gJobId;   // the job that is waiting, building or running
static bool stopAsked() {
    FILE* f = gJobId.empty() ? nullptr : fopen((gRoot + "/stop_job").c_str(), "r"); if (!f) return false;
    char b[1024] = ""; size_t n = fread(b, 1, sizeof b - 1, f); fclose(f);
    std::string s(b, n); s.erase(s.find_last_not_of("\r\n") + 1); return s == gJobId;
}
static double upTime() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }
static uint64_t groupFootprint(pid_t pid) {   // the program and everything it started in its process group
    pid_t p[256]; int n = proc_listpgrppids(pid, p, sizeof p); uint64_t sum = 0; bool self = false;
    for (int i = -1; i < std::min(n, 256); ++i) {
        const pid_t q = i < 0 ? pid : p[i]; if (q <= 0 || (q == pid && self)) continue; self |= q == pid;
        rusage_info_v2 ri{}; if (proc_pid_rusage(q, RUSAGE_INFO_V2, (rusage_info_t*)&ri) == 0) sum += ri.ri_phys_footprint;
    }
    return sum;
}
struct Guard {
    static constexpr double kSettle = 2;
    uint64_t cap = 0, diskCap = 0, diskNow = 0, diskUsed = 0; int limit = 0; bool disk = false;
    std::string statusFile, note;                      // note: the changes made while the program ran, for result.txt
    std::map<std::string, std::string> held, seen; double since = 0;
    static std::map<std::string, std::string> read() { return {{"run_limit", setting("run_limit", "RUN_LIMIT")}, {"mem_limit_mib", setting("mem_limit_mib", "MEM_LIMIT_MIB")},
        {"mem_fraction", setting("mem_fraction", "MEM_FRACTION")}, {"disk_limit", setting("disk_limit", "GOHANKUUDA_DISK_LIMIT")}}; }
    void look() {
        auto now = read(); for (auto& k : now) if (k.second.empty()) k.second = held[k.first];   // no file, or a bad value: nothing changes
        if (now == held) { seen = now; return; }
        if (now != seen) { seen = now; since = upTime(); return; }
        if (upTime() - since < kSettle) return;
        for (auto& k : now) if (k.second != held[k.first]) { note += "changed_during_run=" + k.first + " " + held[k.first] + " -> " + k.second + "\n"; logLine("job " + gJobId + ": " + k.first + " " + held[k.first] + " -> " + k.second + " (counts now)"); }
        const bool mem = now["mem_limit_mib"] != held["mem_limit_mib"] || now["mem_fraction"] != held["mem_fraction"];
        held = now;
        if (digits(now["run_limit"]) && num(now["run_limit"]) >= 1 && num(now["run_limit"]) <= 86400) limit = int(num(now["run_limit"]));
        if (mem) {
            uint64_t b = gJobBudget; const std::string l = now["mem_limit_mib"];
            if (digits(l)) b = num(l) ? std::min(num(l) << 20, cap) : cap;
            else if (digits(now["mem_fraction"])) b = cap / 100 * std::min<uint64_t>(num(now["mem_fraction"]), 100);
            gJobBudget = std::max<uint64_t>(b, 256ull << 20);
        }
        const std::string d = now["disk_limit"]; diskNow = d == "max" ? diskCap : digits(d) ? std::min(num(d) << 20, diskCap) : 0;
    }
    bool diskOver() {   // the program writes its status file whenever it takes or gives back pseudo VRAM
        if (!disk || diskNow >= diskCap) return false;   // up to diskCap the program itself refuses
        diskUsed = 0;
        if (FILE* f = fopen(statusFile.c_str(), "r")) { char line[2048]; while (fgets(line, sizeof line, f)) if (!strncmp(line, "disk_used_by_us=", 16)) diskUsed = strtoull(line + 16, nullptr, 10); fclose(f); }
        return diskUsed > diskNow;
    }
};
static Guard* gGuard = nullptr;   // set while the job's program runs
static void status(const std::string& state, const std::string& job);
static int runNow(const std::vector<std::string>& argv, const std::string& dir, const std::string& logPath, int limit,
               const std::vector<std::string>& env, const std::string& job = "") {
    std::vector<char*> a; for (auto& s : argv) a.push_back(const_cast<char*>(s.c_str())); a.push_back(nullptr);
    std::vector<std::string> envs; for (char** e = environ; *e; ++e) envs.push_back(*e);
    for (auto& e : env) envs.push_back(e);
    std::vector<char*> ev; for (auto& s : envs) ev.push_back(const_cast<char*>(s.c_str())); ev.push_back(nullptr);
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        setpgid(0, 0); setpriority(PRIO_PROCESS, 0, 10);
        int fd = open(logPath.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
        int nul = open("/dev/null", O_RDONLY); if (nul >= 0) { dup2(nul, 0); close(nul); }
        if (chdir(dir.c_str()) != 0) _exit(126);
        execve(a[0], a.data(), ev.data());
        _exit(127);
    }
    setpgid(pid, pid);
    const double start = upTime(); double lastLook = start; time_t lastStatus = 0; int st = 0, why = 0;
    gPeak = 0;
    for (;;) {
        pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid) break;
        if (r < 0 && errno != EINTR) return -1;
        if (gJobBudget) {
            const uint64_t held = groupFootprint(pid); gPeak = std::max(gPeak, held);
            if (!why && held > gJobBudget) why = -4;
            if (time(nullptr) - lastStatus >= 2) { status("running", job); lastStatus = time(nullptr); }
        }
        if (!why && gStop) why = -3;
        if (upTime() - lastLook >= 0.25) {
            lastLook = upTime();
            if (!why && stopAsked()) why = -5;
            if (gGuard) { gGuard->look(); limit = gGuard->limit; if (!why && gGuard->diskOver()) why = -6; }
        }
        if (!why && upTime() - start > limit) why = -2;
        if (why) {
            kill(-pid, SIGTERM);
            for (int i = 0; i < (why == -2 || why == -3 ? 50 : why == -5 ? 30 : 10) && waitpid(pid, &st, WNOHANG) == 0; ++i) usleep(100000);
            kill(-pid, SIGKILL); waitpid(pid, &st, 0);
            return why;
        }
        usleep(gJobBudget ? 50000 : 200000);
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
// v6.20: the load that this service's own jobs left behind. The 1-minute load goes on showing a job for minutes after its end, so a second job
// waited for the first one although nothing else was running. The share of the jobs is worked out from the processor time they used, at most 4.
static double gOwn = 0, gOwnAt = 0;
static double ownLoad() { return gOwn * exp(-(upTime() - gOwnAt) / 60); }
static double otherLoad() { return load1() - std::min(4.0, ownLoad()); }
static int run(const std::vector<std::string>& argv, const std::string& dir, const std::string& logPath, int limit,
               const std::vector<std::string>& env, const std::string& job = "") {
    auto used = [] { rusage u{}; getrusage(RUSAGE_CHILDREN, &u); return double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1e6; };
    const double c = used(), t = upTime(); const int rc = runNow(argv, dir, logPath, limit, env, job); const double took = std::max(upTime() - t, 0.01), left = ownLoad();
    gOwn = left + (used() - c) / took * (1 - exp(-took / 60)); gOwnAt = upTime(); return rc;
}
// v6.21: how much of the processors is free, measured over the next second. The load is an average over a minute: after an installation it was 12 while
// the processors were free again, and a program that only had to be started waited 90 seconds.
static double idleNow() {
    auto ticks = [](host_cpu_load_info_data_t& c) {
        mach_msg_type_number_t n = HOST_CPU_LOAD_INFO_COUNT; const mach_port_t h = mach_host_self();
        const bool ok = host_statistics(h, HOST_CPU_LOAD_INFO, reinterpret_cast<host_info_t>(&c), &n) == KERN_SUCCESS; mach_port_deallocate(mach_task_self(), h); return ok;
    };
    host_cpu_load_info_data_t a{}, b{}; if (!ticks(a)) return 0;
    sleep(1); if (!ticks(b)) return 0;
    double all = 0; for (int i = 0; i < CPU_STATE_MAX; ++i) all += double(uint32_t(b.cpu_ticks[i] - a.cpu_ticks[i]));   // the counters run over
    return all > 0 ? double(uint32_t(b.cpu_ticks[CPU_STATE_IDLE] - a.cpu_ticks[CPU_STATE_IDLE])) / all : 0;
}
// v6.21: live.raw is the moving picture that sample_stars.cu shows while it runs (7 MB). It removes the file itself, but not when it had to be killed.
// Only a file with its mark is removed; another program's file of the same name stays.
static void dropLive(const std::string& work) {
    const std::string p = work + "/src/live.raw"; const int f = open(p.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK); if (f < 0) return;
    struct stat s; char m[8] = {}; const bool ours = fstat(f, &s) == 0 && S_ISREG(s.st_mode) && read(f, m, 8) == 8 && memcmp(m, "GKLIVE01", 8) == 0;
    close(f); if (ours) unlink(p.c_str());
}
static std::string code(int c) {
    if (c == -1) return "could not start"; if (c == -2) return "over the time limit"; if (c == -3) return "stopped";
    if (c == -4) return "over the memory budget"; if (c == -5) return "stopped from the menu"; if (c == -6) return "over the pseudo VRAM limit";
    return "exit " + std::to_string(c);
}
// SHA-256 of a file, computed here (MacBook 2026-11-08 00:14: the old popen("shasum '" + name + "'") broke on a name
// with ' and could run a command made from a file name in the inbox). No shell is involved.
static std::string sha(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb"); if (!f) return "-";
    CC_SHA256_CTX c; CC_SHA256_Init(&c);
    unsigned char buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) CC_SHA256_Update(&c, buf, CC_LONG(n));
    bool bad = ferror(f); fclose(f); if (bad) return "-";
    unsigned char md[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(md, &c);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1]; for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(hex + 2 * i, 3, "%02x", md[i]);
    return hex;
}

// v6.20: the menu puts a whole file into the inbox by renaming it, and leaves <inbox>/.ready.<name> with the file's number and size.
// Such a file is taken at once; any other may still be copied, so it must have been quiet for 3 seconds.
static std::string readyMark(const std::string& name) { return gRoot + "/inbox/.ready." + name; }
static bool ready(const std::string& name) {
    struct stat s; unsigned long long id = 0, size = 0; FILE* f = fopen(readyMark(name).c_str(), "r"); if (!f) return false;
    const bool ok = fscanf(f, "%llu %llu", &id, &size) == 2; fclose(f);
    return ok && lstat((gRoot + "/inbox/" + name).c_str(), &s) == 0 && S_ISREG(s.st_mode) && s.st_ino == id && (unsigned long long)s.st_size == size;
}
static bool anyReady() {
    bool yes = false; if (DIR* d = opendir((gRoot + "/inbox").c_str())) { while (dirent* e = readdir(d)) yes |= e->d_name[0] != '.' && ready(e->d_name); closedir(d); }
    return yes;
}

/// The GPU's fixed memory limits (the probe is next to the service; without it the GPU numbers read 0). At start, and before a job while there is no GPU.
static void probeGpu() {
    const std::string probe = gRoot + "/gohankuuda_memprobe", out = gRoot + "/memprobe.txt";   // run without a shell: its output goes to a file, then is read
    unlink(out.c_str());
    if (access(probe.c_str(), X_OK) == 0 && run({probe}, gRoot, out, 30, {}) == 0) { gGpu.clear(); for (const auto& p : pairs(out)) gGpu[p.first] = p.second; }
    if (access(checkProgram().c_str(), X_OK) == 0) {   // v6.23
        char os[64] = ""; size_t n = sizeof os - 1; sysctlbyname("kern.osversion", os, &n, nullptr, 0);
        gGpuKey = gGpu["gpu_name"] + " | " + os + " | " + sha(checkProgram()).substr(0, 16);
    }
}
/// v6.23: empty when the GPU can be used, else why not. Runs the check when it has not been run yet.
static std::string gpuProblem(const std::string& id) {
    auto g = gpuState(); if (g.first == "none") { probeGpu(); g = gpuState(); }
    if (g.first == "none" || g.first == "bad") return g.second;
    if (g.first == "ok" || gGpuKey.empty()) return "";
    const std::string file = gRoot + "/gpu_check.txt", log = gRoot + "/gpu_check.log";
    auto note = [&](const std::string& result, const std::string& why) {
        const std::string tmp = file + ".tmp"; FILE* f = fopen(tmp.c_str(), "w"); if (!f) return false;
        fprintf(f, "key=%s\nresult=%s\nwhy=%s\ntime=%s\n", gGpuKey.c_str(), result.c_str(), why.c_str(), now("%Y-%m-%d %H:%M:%S").c_str());
        const bool ok = fflush(f) == 0 && fcntl(fileno(f), F_FULLFSYNC) != -2; return fclose(f) == 0 && ok && rename(tmp.c_str(), file.c_str()) == 0;
    };
    logLine("checking the GPU " + gGpu["gpu_name"] + " with a small program"); if (!note("running", "")) return "";
    gChecking = true; status("building", id); unlink(log.c_str()); const double t = upTime(); const std::string most = getenv("GOHANKUUDA_CHECK_LIMIT") ? getenv("GOHANKUUDA_CHECK_LIMIT") : "";   // for tests
    const int rc = run({checkProgram()}, gRoot, log, digits(most) && num(most) ? int(num(most)) : 90, {"SSD2CUDA_DEVICE=gpu", "SSD2CUDA_NO_CPU_FALLBACK=1", "SSD2CUDA_REPORT_DEVICE=1", "SSD2CUDA_STATUS=" + gRoot + "/gpu_check.status"});
    gChecking = false; unlink((gRoot + "/gpu_check.status").c_str());
    if (rc == -3 || rc == -5 || rc == -1) { unlink(file.c_str()); logLine("the GPU check was stopped"); return ""; }
    const std::string why = rc == 0 ? "" : rc == -2 ? "the check took too long" : rc == 1 ? "wrong answers" : rc == 3 ? "it refuses the programs" : "the check failed (" + code(rc) + ")";
    note(rc == 0 ? "ok" : "bad", why); char s[32]; snprintf(s, sizeof s, " (%.1f s)", upTime() - t);
    logLine(rc == 0 ? std::string("the GPU computes right") + s : "the GPU cannot be used: " + why + s + "; jobs run on the CPU"); return why;
}
static void job(const std::string& name) {
    std::string in = gRoot + "/inbox/" + name; unlink(readyMark(name).c_str());
    // The device: a name ending in .cpu or .gpu decides; otherwise DEFAULT_DEVICE (set by the menu bar app), else the GPU.
    std::string def = setting("device", "DEFAULT_DEVICE");   // read once, when the job is taken
    bool dir = isDir(in), forceCpu = endsWith(name, ".cpu") || endsWith(name, ".cpu.cu"),
         forceGpu = endsWith(name, ".gpu") || endsWith(name, ".gpu.cu");
    bool cpu = forceCpu || (!forceGpu && def == "cpu");
    std::string base = name; if (endsWith(base, ".cu")) base.resize(base.size() - 3);
    if (endsWith(base, ".cpu") || endsWith(base, ".gpu")) base.resize(base.size() - 4);
    std::string id = now("%Y%m%d_%H%M%S_") + base, work = gRoot + "/work/" + id, src = work + "/src";
    mkdir(work.c_str(), 0755);
    if (rename(in.c_str(), src.c_str()) != 0) { logLine("cannot take " + name + ": " + strerror(errno)); return; }
    if (!dir) { mkdir((work + "/src.d").c_str(), 0755); rename(src.c_str(), (work + "/src.d/" + base + ".cu").c_str()); rename((work + "/src.d").c_str(), src.c_str()); }
    std::vector<std::string> files;
    if (DIR* d = opendir(src.c_str())) {
        while (dirent* e = readdir(d)) { std::string f = e->d_name; if (f[0] != '.' && (endsWith(f, ".cu") || endsWith(f, ".cpp"))) files.push_back(src + "/" + f); }
        closedir(d);
    }
    std::sort(files.begin(), files.end());
    std::string result = work + "/result.txt";
    gJobId = id; unlink((gRoot + "/stop_job").c_str());   // a request for an earlier job
    std::string noGpu; if (!cpu) { noGpu = gpuProblem(id); cpu = !noGpu.empty(); }   // v6.23
    FILE* r = fopen(result.c_str(), "w");
    if (!noGpu.empty()) { fprintf(r, "device_asked=gpu\ndevice_why=%s\n", noGpu.c_str()); logLine("job " + id + ": on the CPU, because this GPU cannot be used: " + noGpu); }
    fprintf(r, "job=%s\nreceived=%s\ndevice=%s\nengine=%s\n", id.c_str(), now("%Y-%m-%d %H:%M:%S").c_str(), cpu ? "cpu" : "gpu", gEngine.c_str());
    fprintf(r, "s2cc=%s\n", sha(gEngine + "/build/s2cc").c_str());
    for (auto& f : files) fprintf(r, "source %s %s\n", sha(f).c_str(), f.substr(src.size() + 1).c_str());
    std::string verdict;
    if (std::none_of(files.begin(), files.end(), [](const std::string& f) { return endsWith(f, ".cu"); })) verdict = "no .cu file";
    else {
        const std::string key = dir ? "" : programs::key(gEngine, files, sha);   // v6.20: a program that was built before is used again
        // Building is the heavy part. A job whose program is there already may start while the other programs use every processor once.
        const bool there = !key.empty() && access((gRoot + "/programs/" + key + ".sum").c_str(), R_OK) == 0;
        const double most = there ? std::max(6.0, double(sysconf(_SC_NPROCESSORS_ONLN))) : 6.0;
        logLine("job " + id + ": waiting for load below " + std::to_string(int(most)) + " (now " + std::to_string(load1()) + ")");
        status("waiting", id);
        for (int i = 0; i < 300 && otherLoad() >= most && !gStop && !stopAsked(); ++i) {
            if (there) { const double idle = idleNow(); if (idle >= 0.4) { logLine("job " + id + ": the load is high, but " + std::to_string(int(idle * 100)) + "% of the processors are free now"); break; } }
            sleep(there ? 1 : 2);
        }
        fprintf(r, "load_before=%.2f\nload_own=%.2f\n", load1(), ownLoad());
        if (stopAsked()) verdict = "stopped from the menu before run";
        else {
        status("building", id); logLine("job " + id + ": building");
        std::vector<std::string> b = {gEngine + "/build/s2cc"}; b.insert(b.end(), files.begin(), files.end());
        b.push_back("-I" + src); b.push_back("-I" + gEngine + "/third_party/cuda-samples/Common"); b.push_back("-o"); b.push_back(work + "/program");
        const bool kept = !key.empty() && programs::take(gRoot, key, work + "/program", sha);
        int bc = kept ? 0 : run(b, src, work + "/build.log", 300, {});
        if (kept) logLine("job " + id + ": the program was built before, used again"); else if (bc == 0 && !key.empty()) programs::keep(gRoot, key, work + "/program", sha);
        fprintf(r, "build=%s\nbuild_kept=%d\n", code(bc).c_str(), int(kept));
        if (bc == -5) verdict = "stopped from the menu before run";
        else if (bc != 0) verdict = "build failed (" + code(bc) + ")";
        else {
            const auto started = Guard::read();   // what the live guard compares with
            std::string lim = started.at("run_limit"); int rl = digits(lim) && num(lim) >= 1 && num(lim) <= 86400 ? int(num(lim)) : 60;
            fprintf(r, "program=%s\nrun_limit=%d\n", sha(work + "/program").c_str(), rl);
            // Memory: wait (at most 10 minutes) while the cap (memory and disk room) is under 256 MiB, then fix the budget.
            Mem m = memNow();
            for (int i = 0; i < 300 && m.cap < (256ull << 20) && !gStop && !stopAsked(); ++i) { status("waiting", id); sleep(2); m = memNow(); }
            // A newly chosen disk is saved in two steps: its record, then its folder in settings.txt. A job that starts between
            // them waits until both name the same disk (at most 2 seconds).
            std::string placeDir = setting("disk_dir", "GOHANKUUDA_DISK_DIR");
            for (int i = 0; i < 10 && !gStop && setting("disk_limit", "GOHANKUUDA_DISK_LIMIT") != "off" && !placeDir.empty() && (m.diskMount.empty() || placeDir.compare(0, m.diskMount.size() + 1, m.diskMount + "/") != 0); ++i) {
                usleep(200000); m = memNow(); placeDir = setting("disk_dir", "GOHANKUUDA_DISK_DIR");
            }
            if (gStop) verdict = "stopped before run";
            else if (stopAsked()) verdict = "stopped from the menu before run";
            else if (m.cap < (256ull << 20)) verdict = m.usable < (256ull << 20) ? "insufficient memory after waiting (not run)"
                                                                                 : "insufficient disk room after waiting (not run)";
            else {
            gJobBudget = std::max<uint64_t>(m.budget, 256ull << 20);
            fprintf(r, "mem_total=%llu\nmem_available=%llu\nmem_reserve=%llu\nmem_usable=%llu\nmem_fraction=%d\nmem_budget=%llu\n"
                       "gpu_working_set=%llu\ngpu_max_buffer=%llu\ngpu_unified=%d\ngpu_budget=%llu\n"
                       "swap_free=%llu\ndisk_room=%llu\nmem_cap=%llu\nmem_limit=%llu\n",
                    (unsigned long long)m.total, (unsigned long long)m.avail, (unsigned long long)m.reserve, (unsigned long long)m.usable,
                    m.fraction, (unsigned long long)gJobBudget, (unsigned long long)m.gpuWorkingSet, (unsigned long long)m.gpuMaxBuffer,
                    int(m.unified), (unsigned long long)m.gpuBudget, (unsigned long long)m.swapFree, (unsigned long long)m.diskRoom,
                    (unsigned long long)m.cap, (unsigned long long)m.limit);
            // Disk-backed storage. Off unless the menu says so.
            std::vector<std::string> diskEnv; std::string diskUse = "off";
            uint64_t diskCap = 0, diskReserveGiven = 0; std::string diskDir;
            std::string dl = setting("disk_limit", "GOHANKUUDA_DISK_LIMIT");
            if (!dl.empty() && dl != "off") {
                diskDir = placeDir;
                if (diskDir.empty() && !m.diskMount.empty()) diskDir = m.diskMount + "/gohankuuda_smoke_1107";
                struct statfs dfs{};
                if (m.diskMount.empty()) diskUse = "off (no disk chosen)";
                else if (diskDir.compare(0, m.diskMount.size() + 1, m.diskMount + "/") != 0 || diskDir.find("/..") != std::string::npos)
                    diskUse = "off (folder not on the chosen disk)";
                else if (!isDir(diskDir) || statfs(diskDir.c_str(), &dfs) != 0 || m.diskMount != dfs.f_mntonname)
                    diskUse = "off (folder missing or on another disk)";
                else {
                    uint64_t freeNow = uint64_t(dfs.f_bavail) * dfs.f_bsize;
                    diskCap = dl == "max" ? m.chosenRoom : std::min<uint64_t>(num(dl) << 20, m.chosenRoom);
                    if (diskCap < (256ull << 20) || diskCap > freeNow) { diskUse = "off (too little room on the chosen disk)"; diskCap = 0; }
                    else {
                        // The job's total is held by GOHANKUUDA_DISK_CAP. The reserve is what must stay free on the disk whatever
                        // others write: giving exactly free - cap refused the last block of a full 32 GiB (2026-12-26).
                        diskReserveGiven = std::min<uint64_t>(freeNow - diskCap, safemax::keepFree(m.diskSize));
                        diskUse = "on";
                        diskEnv = {"SSD2CUDA_DISK=" + diskDir, "SSD2CUDA_DISK_RESERVE=" + std::to_string(diskReserveGiven)};
                        // The job keeps this disk to its end, whatever is chosen in the menu meanwhile.
                        if (!m.diskUuid.empty()) diskEnv.push_back("SSD2CUDA_DISK_CHOSEN=" + m.diskUuid + " " + m.diskMount);
                        if (m.diskKind == "internal") diskEnv.push_back("SSD2CUDA_DISK_ALLOW_INTERNAL=1");
                    }
                }
            }
            fprintf(r, "disk_limit=%s\ndisk_use=%s\ndisk_dir=%s\ndisk_cap=%llu\ndisk_reserve_given=%llu\n", dl.c_str(), diskUse.c_str(),
                    diskUse == "on" ? diskDir.c_str() : "", (unsigned long long)diskCap, (unsigned long long)diskReserveGiven);
            status("running", id);
            logLine("job " + id + ": running on the " + (cpu ? "CPU" : "GPU") + ", memory budget " + gib(gJobBudget) +
                    (cpu ? "" : ", GPU part " + gib(m.gpuBudget)) + ", disk " + (diskUse == "on" ? gib(diskCap) : diskUse));
            std::vector<std::string> runEnv = {std::string("SSD2CUDA_DEVICE=") + (cpu ? "cpu" : "gpu"), "SSD2CUDA_REPORT_DEVICE=1",
                          // the program's own status file (state, gauges, exit marker); kept with the result
                          "SSD2CUDA_STATUS=" + work + "/ssd2cuda.status",
                          "GOHANKUUDA_MEM_BUDGET=" + std::to_string(gJobBudget), "GOHANKUUDA_GPU_BUDGET=" + std::to_string(m.gpuBudget),
                          "GOHANKUUDA_DISK_CAP=" + std::to_string(diskCap)};
            runEnv.insert(runEnv.end(), diskEnv.begin(), diskEnv.end());
            time_t t0 = time(nullptr);
            Guard g; g.held = started; g.cap = m.cap; g.limit = rl; g.disk = diskUse == "on"; g.diskCap = g.diskNow = diskCap; g.statusFile = work + "/ssd2cuda.status";
            gGuard = &g;
            int rc = run({work + "/program"}, src, work + "/run.log", rl, runEnv, id);
            gGuard = nullptr; fputs(g.note.c_str(), r);
            if (rc <= -2) fprintf(r, "guard_run_limit=%d\nguard_mem_budget=%llu\nguard_disk_limit=%llu\nguard_disk_used=%llu\n", g.limit, (unsigned long long)gJobBudget, (unsigned long long)g.diskNow, (unsigned long long)g.diskUsed);
            fprintf(r, "run=%s\nrun_seconds=%ld\npeak_footprint=%llu\n", code(rc).c_str(), long(time(nullptr) - t0), (unsigned long long)gPeak);
            gJobBudget = 0;
            verdict = rc == 0 ? "finished (exit 0)" : "run ended with " + code(rc);
            }
        }
        }
    }
    fprintf(r, "load_after=%.2f\nfinished=%s\nverdict=%s\n", load1(), now("%Y-%m-%d %H:%M:%S").c_str(), verdict.c_str());
    fclose(r);
    std::string out = gRoot + "/outbox/" + id;
    dropLive(work); rename(work.c_str(), out.c_str()); gJobId.clear(); unlink((gRoot + "/stop_job").c_str());
    logLine("job " + id + ": " + verdict + " -> outbox/" + id);
}

// The cleanup, called only between jobs. Asked from the menu it runs at once, else when it is due.
static std::map<std::string, std::string> readClean() {
    std::map<std::string, std::string> m;
    if (FILE* f = fopen((gRoot + "/clean.txt").c_str(), "r")) {
        char line[256]; while (fgets(line, sizeof line, f)) { std::string l = line; l.erase(l.find_last_not_of("\r\n") + 1); auto eq = l.find('='); if (eq != std::string::npos) m[l.substr(0, eq)] = l.substr(eq + 1); }
        fclose(f);
    }
    return m;
}
static void tidy(bool afterJob) {
    static double next = upTime() + 60;   // not in the first minute, when jobs may wait
    const std::string v = setting("clean_days", "CLEAN_DAYS"); const bool byItself = v != "0" && !(digits(v) && num(v) <= 3650);   // auto
    const std::string ask = gRoot + "/clean_now"; const bool asked = access(ask.c_str(), F_OK) == 0;
    if (!asked && upTime() < next && !(byItself && afterJob)) return;
    next = upTime() + (byItself ? 1 : 6) * 3600;
    const uint64_t days = byItself ? 1 : num(v);
    if (asked) unlink(ask.c_str());
    else if (!days) return;
    uint64_t freeB = 0, size = 0, limit = cleanup::kNoLimit;
    if (byItself && cleanup::room(gEngine, freeB, size)) limit = cleanup::allowance(freeB, size);
    const cleanup::Result r = cleanup::run(gEngine, asked ? 3600 : long(days) * 86400, [] { return gStop != 0; }, limit);
    if (r.files || r.failed)
        logLine("cleanup: removed " + std::to_string(r.files) + " files left from builds (" + gib(r.bytes) + "), older than " +
                (asked ? "an hour (asked from the menu)" : std::to_string(days) + " days") +
                (r.over ? " or, " + std::to_string(r.over) + " of them, over the limit of " + gib(limit) + " (" + gib(freeB) + " free on the disk)" : "") +
                "; kept " + std::to_string(r.kept) + " (" + gib(r.keptBytes) + ")" + (r.failed ? "; could not remove " + std::to_string(r.failed) : ""));
    // last_*: the last time that something was removed (a check that found nothing does not replace it)
    auto old = readClean(); const bool v616 = !old.count("last_time") && num(old["files"]) > 0;
    const std::string at = std::to_string(long(time(nullptr))), lt = r.files ? at : old[v616 ? "time" : "last_time"], lb = r.files ? std::to_string(r.bytes) : old[v616 ? "bytes" : "last_bytes"];
    const std::string tmp = gRoot + "/clean.txt.tmp";
    if (FILE* f = fopen(tmp.c_str(), "w")) {
        fprintf(f, "time=%s\nasked=%d\nfiles=%ld\nbytes=%llu\nover=%ld\nkept=%ld\nkept_bytes=%llu\nfailed=%ld\n", at.c_str(), int(asked), r.files,
                (unsigned long long)r.bytes, r.over, r.kept, (unsigned long long)r.keptBytes, r.failed);
        if (limit != cleanup::kNoLimit) fprintf(f, "limit=%llu\ndisk_free=%llu\n", (unsigned long long)limit, (unsigned long long)freeB);
        if (digits(lt)) fprintf(f, "last_time=%s\nlast_bytes=%llu\n", lt.c_str(), (unsigned long long)num(lb));
        fclose(f); rename(tmp.c_str(), (gRoot + "/clean.txt").c_str());
    }
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: gohankuuda_resident ROOT ENGINE\n"); return 2; }
    // Absolute paths: jobs run with their own folder as the working directory, so relative ones would break.
    char ra[PATH_MAX], ea[PATH_MAX];
    if (!realpath(argv[1], ra) || !realpath(argv[2], ea)) { fprintf(stderr, "cannot find %s or %s\n", argv[1], argv[2]); return 2; }
    gRoot = ra; gEngine = ea;
    for (const char* d : {"/inbox", "/work", "/outbox"}) mkdir((gRoot + d).c_str(), 0755);
    int lock = open((gRoot + "/.lock").c_str(), O_RDWR | O_CREAT, 0644);
    if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) != 0) { fprintf(stderr, "another copy is already running for %s\n", gRoot.c_str()); return 3; }
    struct sigaction sa{}; sa.sa_handler = onStop; sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr); sigaction(SIGHUP, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);
    // The menu starts this service as a child and stops it when it quits. When the menu ends another way (SIGTERM from
    // pkill, a crash, kill -9), nobody is left to stop the service, and its lock keeps the next menu's service from
    // starting (found by the iMac, 2026-11-11). So when the program that started this service is gone, it stops as on
    // SIGTERM. Started by launchd (parent 1) there is nothing to watch; GOHANKUUDA_KEEP_ALONE=1 switches the watch off.
    {
        pid_t parent = getppid(); const char* keep = getenv("GOHANKUUDA_KEEP_ALONE");
        if (parent > 1 && !(keep && keep[0] == '1'))
            std::thread([parent] { while (getppid() == parent) usleep(500000); gAlone = 1; gStop = 1; }).detach();
    }
    if (access((gEngine + "/build/s2cc").c_str(), X_OK) != 0) { fprintf(stderr, "no %s/build/s2cc\n", gEngine.c_str()); return 4; }
    // Jobs left in work/ by a service that ended suddenly (power loss, kill): record them and move them to outbox/.
    if (DIR* d = opendir((gRoot + "/work").c_str())) {
        std::vector<std::string> left;
        while (dirent* e = readdir(d)) if (e->d_name[0] != '.') left.push_back(e->d_name);
        closedir(d);
        for (auto& id : left) {
            std::string w = gRoot + "/work/" + id;
            if (FILE* r = fopen((w + "/result.txt").c_str(), "a")) {
                fprintf(r, "finished=%s\nverdict=interrupted (the service ended during this job; not run to the end)\n", now("%Y-%m-%d %H:%M:%S").c_str());
                fclose(r);
            }
            std::string out = gRoot + "/outbox/" + id;
            dropLive(w);
            if (rename(w.c_str(), out.c_str()) == 0) logLine("job " + id + ": interrupted earlier (the service ended during it) -> outbox/" + id);
        }
    }
    probeGpu();
    unlink((gRoot + "/clean_now").c_str());   // a request to an earlier service
    Mem m0 = memNow();
    logLine("started: inbox " + gRoot + "/inbox, engine " + gEngine + ", s2cc " + sha(gEngine + "/build/s2cc").substr(0, 12) +
            "; memory total " + gib(m0.total) + ", usable now " + gib(m0.usable) + ", GPU " + gGpu["gpu_name"] +
            " working set " + gib(m0.gpuWorkingSet) + ", one buffer at most " + gib(m0.gpuMaxBuffer));
    bool ran = false;   // a job has run since the last look at the leftover files
    while (!gStop) {
        status("idle", "");
        std::vector<std::string> ready;
        if (DIR* d = opendir((gRoot + "/inbox").c_str())) {
            while (dirent* e = readdir(d)) {
                std::string n = e->d_name, p = gRoot + "/inbox/" + n;
                if (n[0] == '.') continue;
                if (!isDir(p) && !endsWith(n, ".cu")) continue;
                if (!::ready(n) && time(nullptr) - newest(p) < 3) continue;   // still being copied
                ready.push_back(n);
            }
            closedir(d);
        }
        std::sort(ready.begin(), ready.end());
        if (!ready.empty()) { job(ready[0]); ran = true; }
        else { tidy(ran); ran = false; for (int i = 0; i < 10 && !gStop && !anyReady(); ++i) usleep(200000); }
    }
    status("stopped", "");
    logLine(gAlone ? "stopped (the program that started this service ended)" : "stopped");
}
