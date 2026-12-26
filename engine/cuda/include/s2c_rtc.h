// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// w20n: kernels translated while the program runs (NVRTC, the driver API's linker, nvJitLink, .ptx files of the samples).
//
// There is no PTX or cubin here. Every "compiled" form (PTX, cubin, LTO IR, Tile IR) is the same text, a module:
//     // s2c-module 1
//     D <define>            one line each (-D)
//     I <directory>         one line each (-I)
//     H <bytes> <name>      then that many bytes: a header given to nvrtcCreateProgram
//     S <bytes>             then that many bytes: the source
// closed by a NUL. Loading a module runs the engine's s2cc on it, which makes a loadable bundle for this very program, and
// opens the bundle; its kernels then register themselves as the program's own do. Real PTX and cubins cannot be loaded.
// A bundle is never closed (the runtime keeps pointers into it), and loading the same module again gives the same kernels.
#pragma once
#include <cuda_runtime.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <cxxabi.h>
#include <dlfcn.h>
#include <glob.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace s2c { namespace rtc {

inline const char* magic() { return "// s2c-module 1\n"; }
inline bool isModule(const void* p) { return p && std::strncmp(static_cast<const char*>(p), magic(), std::strlen(magic())) == 0; }

struct Source {
    std::vector<std::string> defines, includes;
    std::vector<std::pair<std::string, std::string>> headers;   // name, text
    std::string text;

    std::string pack() const {
        std::string o = magic();
        for (const std::string& d : defines) o += "D " + d + "\n";
        for (const std::string& i : includes) o += "I " + i + "\n";
        for (const auto& h : headers) o += "H " + std::to_string(h.second.size()) + " " + h.first + "\n" + h.second;
        return o + "S " + std::to_string(text.size()) + "\n" + text;
    }
    bool unpack(const char* p) {
        if (!isModule(p)) return false;
        p += std::strlen(magic());
        while (*p) {
            const char* e = std::strchr(p, '\n');
            if (!e || e - p < 2 || p[1] != ' ') return false;
            const char kind = *p;
            const std::string line(p + 2, e);
            p = e + 1;
            if (kind == 'D') defines.push_back(line);
            else if (kind == 'I') includes.push_back(line);
            else if (kind == 'H' || kind == 'S') {
                char* rest = nullptr;
                const size_t n = std::strtoull(line.c_str(), &rest, 10);
                if (strnlen(p, n) != n) return false;
                if (kind == 'H') headers.push_back({*rest ? rest + 1 : "", std::string(p, n)});
                else { text.assign(p, n); return p[n] == 0; }
                p += n;
            } else return false;
        }
        return false;
    }
    /// Adds another module to this one (a link): one translation unit, in the order given. False: they do not fit together.
    bool merge(const Source& o, std::string& why) {
        auto nameOf = [](const std::string& d) { return d.substr(0, d.find('=')); };
        for (const std::string& d : o.defines) {
            bool have = false;
            for (const std::string& m : defines) {
                if (m == d) have = true;
                else if (nameOf(m) == nameOf(d)) { why = "the linked modules define " + nameOf(d) + " differently; s2c links them as one source"; return false; }
            }
            if (!have) defines.push_back(d);
        }
        for (const std::string& i : o.includes) {
            bool have = false;
            for (const std::string& m : includes) have = have || m == i;
            if (!have) includes.push_back(i);
        }
        for (const auto& h : o.headers) {
            bool have = false;
            for (const auto& m : headers) {
                if (m == h) have = true;
                else if (m.first == h.first) { why = "the linked modules have two different headers named " + h.first; return false; }
            }
            if (!have) headers.push_back(h);
        }
        text += (text.empty() || text.back() == '\n' ? "" : "\n") + o.text;
        return true;
    }
};

struct Module { std::map<std::string, const void*> kernels; };   // by the name in the source

/// The identifiers of `s` outside comments and literals: f(begin, end).
template <class F> void identifiers(const std::string& s, F f) {
    for (size_t i = 0; i < s.size();) {
        const char c = s[i];
        if (c == '/' && i + 1 < s.size() && s[i + 1] == '/') { i = s.find('\n', i); if (i == std::string::npos) return; }
        else if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') { i = s.find("*/", i + 2); if (i == std::string::npos) return; i += 2; }
        else if (c == '"' || c == '\'') {
            for (++i; i < s.size() && s[i] != c && s[i] != '\n'; ++i) if (s[i] == '\\') ++i;
            ++i;
        } else if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t e = i;
            while (e < s.size() && (std::isalnum(static_cast<unsigned char>(s[e])) || s[e] == '_')) ++e;
            f(i, e);
            i = e;
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_' || s[i] == '.' || s[i] == '\'')) ++i;
        } else ++i;
    }
}
/// The kernels declared in `s`.
inline std::set<std::string> kernelsIn(const std::string& s) {
    std::set<std::string> out;
    bool after = false;
    size_t skipTo = 0;
    identifiers(s, [&](size_t b, size_t e) {
        if (b < skipTo) return;
        const std::string w = s.substr(b, e - b);
        if (w == "__global__" || w == "__tile_global__") { after = true; return; }
        if (!after) return;
        size_t p = e;
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        if (p >= s.size() || s[p] != '(') return;
        if (w == "__launch_bounds__" || w == "__attribute__" || w == "alignas") {
            int depth = 0;
            for (; p < s.size(); ++p) { if (s[p] == '(') ++depth; else if (s[p] == ')' && --depth == 0) break; }
            skipTo = p;
            return;
        }
        out.insert(w);
        after = false;
    });
    return out;
}
inline std::string renamed(const std::string& s, const std::set<std::string>& names, const std::string& suffix) {
    std::string o;
    size_t from = 0;
    identifiers(s, [&](size_t b, size_t e) {
        if (!names.count(s.substr(b, e - b))) return;
        o += s.substr(from, e - from) + suffix;
        from = e;
    });
    return o + s.substr(from);
}

inline std::string shellQuote(const std::string& s) {
    std::string o = "'";
    for (char c : s) { if (c == '\'') o += "'\\''"; else o += c; }
    return o + "'";
}
/// The engine this program was built with (S2C_ENGINE names another one).
inline std::string engineRoot() {
    if (const char* e = std::getenv("S2C_ENGINE")) if (*e) return e;
    std::string p = __FILE__;   // .../cuda/include/s2c_rtc.h
    for (int i = 0; i < 3; ++i) { const size_t k = p.rfind('/'); p = k == std::string::npos ? "." : p.substr(0, k); }
    return p;
}

struct State {
    std::recursive_mutex lock;
    std::map<std::string, std::shared_ptr<Module>> loaded;   // by the packed module
    unsigned count = 0;
};
inline State& state() { static State s; return s; }

/// Translates and opens a module; null with the reason in `log` when that fails.
inline std::shared_ptr<Module> load(const std::string& packed, std::string& log) {
    State& st = state();
    std::lock_guard<std::recursive_mutex> guard(st.lock);
    const auto have = st.loaded.find(packed);
    if (have != st.loaded.end()) return have->second;
    Source src;
    if (!src.unpack(packed.c_str())) { log = "this is not a module made by s2c (real PTX and cubins cannot be loaded)"; return nullptr; }
#if defined(_WIN32) || !defined(__APPLE__)
    log = "s2c translates kernels at run time only on a Mac";
    return nullptr;
#else
    char exe[4096], tmpl[1200];
    uint32_t size = sizeof exe;
    if (_NSGetExecutablePath(exe, &size) != 0) { log = "the path of this program is too long"; return nullptr; }
    const char* tmp = std::getenv("TMPDIR");
    std::snprintf(tmpl, sizeof tmpl, "%s/s2crtcXXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(tmpl)) { log = std::string("cannot make a folder in ") + (tmp && *tmp ? tmp : "/tmp"); return nullptr; }
    const std::string dir = tmpl, root = engineRoot(), suffix = "__m" + std::to_string(++st.count);
    const std::string stem = "rtc_" + std::to_string(getpid()) + "_" + std::to_string(st.count);
    const std::string cu = dir + "/" + stem + ".cu", out = dir + "/" + stem + ".so", said = dir + "/log";
    // Each module's kernels get names of their own: the runtime knows kernels by name, and two modules may both hold "f".
    std::set<std::string> names = kernelsIn(src.text);
    for (const auto& h : src.headers) { const std::set<std::string> k = kernelsIn(h.second); names.insert(k.begin(), k.end()); }
    bool written = true;
    auto put = [&](const std::string& path, const std::string& text) {
        std::ofstream f(path, std::ios::binary);
        f << text;
        f.close();
        if (!f) written = false;
    };
    for (const auto& h : src.headers) {
        for (size_t k = h.first.find('/'); k != std::string::npos; k = h.first.find('/', k + 1))
            if (k) (void)::mkdir((dir + "/" + h.first.substr(0, k)).c_str(), 0755);
        if (h.first.find("..") == std::string::npos) put(dir + "/" + h.first, renamed(h.second, names, suffix));
    }
    put(cu, renamed(src.text, names, suffix));
    std::string cmd = shellQuote(root + "/build/s2cc") + " " + shellQuote(cu) + " " + shellQuote(std::string("-module=") + exe) + " -o " + shellQuote(out) + " -I" + shellQuote(dir);
#if defined(S2C_DEVICES) && S2C_DEVICES > 1
    cmd += " -devices=" + std::to_string(S2C_DEVICES);   // w31gy
#endif
    for (const std::string& i : src.includes) cmd += " " + shellQuote("-I" + i);
    for (const std::string& d : src.defines) cmd += " " + shellQuote("-D" + d);
    cmd += " > " + shellQuote(said) + " 2>&1";
    std::shared_ptr<Module> m;
    const char* verbose = std::getenv("S2CC_VERBOSE");
    const bool keep = verbose && *verbose && *verbose != '0';
    if (keep) std::fprintf(stderr, "s2c: %s\n", cmd.c_str());
    if (!written) log = "cannot write to " + dir;
    else {
        const int status = std::system(cmd.c_str());
        std::ifstream in(said);
        std::string line, notes;
        while (std::getline(in, line)) if (line.rfind("s2cc: built ", 0) != 0) notes += line + "\n";
        for (size_t k; (k = notes.find(suffix)) != std::string::npos;) notes.erase(k, suffix.size());
        log = notes;
        if (status == 0) {
            const std::map<std::string, const void*> before = kernelNames();
            if (!dlopen(out.c_str(), RTLD_NOW | RTLD_LOCAL)) {
                const char* why = dlerror();
                log += std::string("the translated module does not load: ") + (why ? why : "?") + "\n";
            } else {
                m = std::make_shared<Module>();
                for (const auto& k : kernelNames()) {
                    const auto old = before.find(k.first);
                    if (old != before.end() && old->second == k.second) continue;
                    std::string n = k.first;
                    if (n.size() > suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) n.resize(n.size() - suffix.size());
                    m->kernels[n] = k.second;
                }
                st.loaded[packed] = m;
            }
        }
    }
    if (!keep) {
        glob_t g;
        if (glob((root + "/build/s2c/" + stem + ".*").c_str(), 0, nullptr, &g) == 0) for (size_t i = 0; i < g.gl_pathc; ++i) (void)std::remove(g.gl_pathv[i]);
        globfree(&g);
        (void)std::system(("rm -rf " + shellQuote(dir)).c_str());   // the folder mkdtemp made above
    }
    return m;
#endif
}

/// A kernel by its name in the source, or by the C++ (mangled) name nvrtcGetLoweredName would give on NVIDIA's.
inline const void* find(const Module& m, const std::string& name) {
    const auto it = m.kernels.find(name);
    if (it != m.kernels.end()) return it->second;
#if !defined(_WIN32)
    if (name.rfind("_Z", 0) == 0) {
        int bad = 0;
        char* plain = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &bad);
        std::string n = !bad && plain ? plain : "";
        std::free(plain);
        n = n.substr(0, n.find('('));
        if (n.rfind(':') != std::string::npos) n = n.substr(n.rfind(':') + 1);
        const auto again = m.kernels.find(n);
        if (again != m.kernels.end()) return again->second;
    }
#endif
    return nullptr;
}

/// Reads the options of nvrtcCompileProgram that mean something here. False: an option s2c does not know.
inline bool options(Source& s, bool& relocatable, int n, const char* const* opts, std::string& log) {
    static const char* const ignored[] = {"-std", "--std", "-arch", "--gpu-architecture", "-G", "--device-debug", "-lineinfo", "--generate-line-info",
        "-use_fast_math", "--use_fast_math", "--use-fast-math", "-ftz", "--ftz", "-prec-sqrt", "--prec-sqrt", "-prec-div", "--prec-div", "-fmad", "--fmad",
        "-enable-tile", "--enable-tile", "-w", "--disable-warnings", "-restrict", "--restrict", "-extra-device-vectorization", "--extra-device-vectorization",
        "-O", "-maxrregcount", "--maxrregcount", "-disable-warnings", "-default-device", "--builtin-", "-ewp", "-time", "-opt-info", "--opt-info",
        "-dopt", "--dopt", "-Xptxas", "--ptxas-options", "-pch", "--no-source-include", "-no-source-include", "-err-no", "-wd", "--diag-", "-diag-"};
    static const char* const withValue[] = {"-std", "--std", "-arch", "--gpu-architecture", "-maxrregcount", "--maxrregcount", "-Xptxas", "--ptxas-options"};
    for (int i = 0; i < n; ++i) {
        std::string a = opts[i] ? opts[i] : "";
        a.erase(0, a.find_first_not_of(' '));
        auto value = [&](const char* longName, const char* shortName, std::string& v) {
            const std::string l = longName, sh = shortName;
            if (a.rfind(l + "=", 0) == 0) { v = a.substr(l.size() + 1); return true; }
            if (a == l || a == sh) { if (i + 1 < n) v = opts[++i]; return true; }
            if (a.rfind(sh, 0) == 0) { v = a.substr(sh.size()); v.erase(0, v.find_first_not_of(' ')); return true; }
            return false;
        };
        std::string v;
        if (a.empty()) continue;
        if (value("--define-macro", "-D", v)) { if (!v.empty()) s.defines.push_back(v); continue; }
        if (value("--include-path", "-I", v)) { if (!v.empty()) s.includes.push_back(v); continue; }
        if (a == "-dlto" || a == "--dlink-time-opt" || a == "-rdc=true" || a == "-fgpu-rdc" || a == "--relocatable-device-code=true" || a == "-ltoir") { relocatable = true; continue; }
        if (a == "-rdc=false" || a == "--relocatable-device-code=false") continue;
        bool known = false;
        for (const char* k : ignored) known = known || a.rfind(k, 0) == 0;
        if (!known) { log = "unrecognized option " + a + " found\n"; return false; }
        for (const char* k : withValue) if (a == k) ++i;
    }
    return true;
}

} }   // namespace s2c::rtc
