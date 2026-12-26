// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
#pragma once
#include <map>
#include <string>
#include <cstdint>
#include <cerrno>
#include <signal.h>
#include <ctime>
#include <cmath>
namespace s2c::monitor {
using Status = std::map<std::string,std::string>;
inline bool value(const Status& s, const char* key, double& n) {
    auto it=s.find(key); if(it==s.end() || it->second.empty()) return false;
    n=0;
    for(char c:it->second) { if(c<'0'||c>'9') return false; n=n*10+(c-'0'); if(!std::isfinite(n)||n>double(UINT64_MAX)) return false; }
    return true;
}
inline bool stale(const Status& s, time_t now, bool dead) {
    double stamp; return dead || !value(s,"time",stamp) || stamp>double(now)+1 || double(now)-stamp>10;
}
inline double diskFraction(const Status& s) {
    double free,total; if(!value(s,"disk_free",free)||!value(s,"disk_size",total)||total<=0||free>total) return -1;
    return (total-free)/total;
}
inline double memoryFraction(const Status& s) {
    double active,wired,compressed,total;
    if(!value(s,"mem_active",active)||!value(s,"mem_wired",wired)||!value(s,"mem_compressed",compressed)||!value(s,"mem_total",total)||total<=0) return -1;
    return std::min(1.,(active+wired+compressed)/total);
}
/// How the writer ended, from the exit= line. "" when the file has no exit= line (an older writer),
/// "running" while it runs, "normal", "signal" (stopped by INT/TERM/HUP), "fault" (memory fault in
/// disk-backed storage), or "lost" (the writer is gone but its last line still says running:
/// SIGKILL, a crash before the handler ran, or a power loss).
inline std::string ending(const Status& s, bool dead) {
    auto it=s.find("exit"); if(it==s.end()) return "";
    if(it->second=="running") return dead ? "lost" : "running";
    return it->second;
}
inline bool abnormal(const std::string& end) { return end=="fault"||end=="lost"; }
inline std::string health(const Status& s) {
    auto get=[&](const char* key) {auto it=s.find(key);return it==s.end()?std::string():it->second;};
    auto end=get("ending");
    if(abnormal(end)) return "red";       // also after the writer is gone: the run must not be trusted
    // A writer that recorded an I/O error and then ended normally: its results are still not valid.
    if(!end.empty() && get("disk_state")=="io-error") return "red";
    if(end=="signal") return "yellow";
    if(get("stale")=="1") return "grey";
    auto state=get("disk_state");
    if(state=="disabled") return "normal";
    if(state=="low-space"||state=="unknown"||state.empty()) return "yellow";
    return state=="ok" ? "normal" : "red";
}
/// Memory gauge color from the kernel's pressure level. Pressure slows a disk-backed program down;
/// it is not an error by itself.
inline std::string memoryHealth(const Status& s) {
    auto get=[&](const char* key) {auto it=s.find(key);return it==s.end()?std::string():it->second;};
    if(get("stale")=="1") return "grey";
    auto p=get("mem_pressure");
    return p=="critical" ? "red" : p=="warning" ? "yellow" : "normal";
}
} // namespace s2c::monitor
