// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// v6.20: programs that were built once are kept, so that the same .cu file starts at once the next time (building takes about ten seconds).
// <root>/programs/<key> is the program, <key>.sum its SHA-256. The key covers the source, its name and every file of the engine
// that goes into a program, so a changed source or engine is built again. Only a job of one .cu file that reads no other file of
// the person's (every #include in <>, no path out of the engine) is kept. A kept program whose content no longer has its sum is not used.
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
#include <copyfile.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <CommonCrypto/CommonDigest.h>
namespace programs {
using Sum = std::function<std::string(const std::string&)>;   // SHA-256 of a file in hex, "-" when it cannot be read
static const size_t kKeep = 24;                                // as many programs are kept
inline bool isKey(const std::string& s) { return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos; }
inline std::string readAll(const std::string& p, size_t most) {
    std::string s; FILE* f = fopen(p.c_str(), "rb"); if (!f) return s;
    char b[1 << 14]; size_t n; while (s.size() < most && (n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
    fclose(f); return s;
}
/// May a program built from this text be used again?
inline bool plain(const std::string& text) {
    if (text.empty() || text.size() >= (4u << 20) || text.find('\0') != std::string::npos) return false;
    for (const char* t : {"__DATE__", "__TIME__", "__TIMESTAMP__", "__FILE__", "_Pragma", "__has_include", "incbin", "\?\?/", "%:"}) if (text.find(t) != std::string::npos) return false;
    for (size_t at = 0; at < text.size();) {
        size_t end = text.find('\n', at); if (end == std::string::npos) end = text.size();
        std::string l = text.substr(at, end - at); at = end + 1; l.erase(std::remove_if(l.begin(), l.end(), [](unsigned char c) { return isspace(c); }), l.end());
        const size_t cut = l.find("//"); const std::string code = l.substr(0, cut);
        if (code.find("#embed") != std::string::npos || code.find("#import") != std::string::npos) return false;
        if (!l.empty() && l.back() == '\\' && l.find('#') == 0 && l.compare(0, 7, "#define") != 0) return false;   // a directive over two lines
        const size_t h = code.find("#include"); if (h == std::string::npos) continue;
        const size_t a = h + 8, b = code.find('>', a);
        if (h || a >= code.size() || code[a] != '<' || b != code.size() - 1 || code[a + 1] == '/' || code.find("..") != std::string::npos) return false;
    }
    return true;
}
inline void files(const std::string& at, const std::string& rel, std::vector<std::string>& out, int deep = 0) {
    struct stat s; if (deep > 12 || stat((at + "/" + rel).c_str(), &s) != 0) return;
    if (!S_ISDIR(s.st_mode)) { if (S_ISREG(s.st_mode)) out.push_back(rel); return; }
    if (DIR* d = opendir((at + "/" + rel).c_str())) { while (dirent* e = readdir(d)) if (e->d_name[0] != '.') files(at, rel + "/" + e->d_name, out, deep + 1); closedir(d); }
}
/// The key of the program for this job, or "" when it must be built every time
inline std::string key(const std::string& engine, const std::vector<std::string>& sources, const Sum& sum) {
    if (sources.size() != 1 || !plain(readAll(sources[0], 4u << 20))) return "";
    std::vector<std::string> f; for (const char* r : {"build/s2cc", "build/s2cc.w15x", "build/s2c_runtime.o", "build/s2c_runtime_cpu.o", "build/s2c_cpu.o", "cuda/include", "third_party/cuda-samples/Common"}) files(engine, r, f);
    std::sort(f.begin(), f.end()); std::string t = "gohankuuda programs 1\n" + sources[0].substr(sources[0].rfind('/') + 1) + " " + sum(sources[0]) + "\n";
    for (const std::string& r : f) { const std::string s = sum(engine + "/" + r); if (s == "-") return ""; t += r + " " + s + "\n"; }
    unsigned char md[CC_SHA256_DIGEST_LENGTH]; CC_SHA256(t.data(), CC_LONG(t.size()), md); char hex[65]; for (int i = 0; i < 32; ++i) snprintf(hex + 2 * i, 3, "%02x", md[i]);
    return f.size() < 5 ? "" : hex;
}
/// Puts the kept program at `to`. False when there is none, or when it is not as it was kept.
inline bool take(const std::string& root, const std::string& k, const std::string& to, const Sum& sum) {
    const std::string p = root + "/programs/" + k; std::string want = readAll(p + ".sum", 100); if (!isKey(want)) return false;
    if (copyfile(p.c_str(), to.c_str(), nullptr, COPYFILE_DATA | COPYFILE_EXCL | COPYFILE_NOFOLLOW) != 0) { unlink(to.c_str()); return false; }
    if (sum(to) != want || chmod(to.c_str(), 0755) != 0) { unlink(to.c_str()); return false; }
    utimensat(AT_FDCWD, p.c_str(), nullptr, 0); return true;   // the least used ones go first
}
inline void keep(const std::string& root, const std::string& k, const std::string& from, const Sum& sum) {
    const std::string dir = root + "/programs", p = dir + "/" + k, part = dir + "/.new"; mkdir(dir.c_str(), 0700);
    unlink((p + ".sum").c_str()); unlink(part.c_str()); const std::string s = sum(from); if (s == "-") return;
    if (copyfile(from.c_str(), part.c_str(), nullptr, COPYFILE_DATA | COPYFILE_EXCL) != 0 || chmod(part.c_str(), 0600) != 0 || rename(part.c_str(), p.c_str()) != 0) { unlink(part.c_str()); return; }
    FILE* f = fopen(part.c_str(), "w"); if (!f) return; const bool ok = fputs(s.c_str(), f) >= 0; if (fclose(f) != 0 || !ok || rename(part.c_str(), (p + ".sum").c_str()) != 0) { unlink(part.c_str()); return; }
    std::vector<std::pair<time_t, std::string>> all;   // only files of this folder that this code named itself
    if (DIR* d = opendir(dir.c_str())) { while (dirent* e = readdir(d)) { struct stat st; if (isKey(e->d_name) && lstat((dir + "/" + e->d_name).c_str(), &st) == 0 && S_ISREG(st.st_mode)) all.push_back({st.st_mtime, e->d_name}); } closedir(d); }
    std::sort(all.begin(), all.end()); for (size_t i = 0; i + kKeep < all.size(); ++i) if (all[i].second != k) { unlink((dir + "/" + all[i].second).c_str()); unlink((dir + "/" + all[i].second + ".sum").c_str()); }
}
}
