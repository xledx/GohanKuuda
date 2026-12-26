// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// w20n: NVRTC on s2c (see s2c_rtc.h). What nvrtcGetPTX, GetCUBIN, GetLTOIR and GetTileIR give is the module's source, which
// cuModuleLoadData translates for this computer. nvrtcCompileProgram translates it already, so errors show there.
// Name expressions work for kernels that are not templates.
#pragma once
#include <s2c_rtc.h>

typedef enum {
    NVRTC_SUCCESS = 0, NVRTC_ERROR_OUT_OF_MEMORY = 1, NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2, NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4, NVRTC_ERROR_INVALID_OPTION = 5, NVRTC_ERROR_COMPILATION = 6, NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
    NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8, NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10, NVRTC_ERROR_INTERNAL_ERROR = 11, NVRTC_ERROR_TIME_FILE_WRITE_FAILED = 12
} nvrtcResult;

struct _nvrtcProgram {
    s2c::rtc::Source source;
    std::string log, image;
    bool compiled = false, relocatable = false;
    std::map<std::string, std::string> lowered;   // name expression -> kernel name
};
typedef _nvrtcProgram* nvrtcProgram;

inline const char* nvrtcGetErrorString(nvrtcResult r) {
    static const char* const names[] = {"NVRTC_SUCCESS", "NVRTC_ERROR_OUT_OF_MEMORY", "NVRTC_ERROR_PROGRAM_CREATION_FAILURE", "NVRTC_ERROR_INVALID_INPUT",
        "NVRTC_ERROR_INVALID_PROGRAM", "NVRTC_ERROR_INVALID_OPTION", "NVRTC_ERROR_COMPILATION", "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE",
        "NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION", "NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION",
        "NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID", "NVRTC_ERROR_INTERNAL_ERROR", "NVRTC_ERROR_TIME_FILE_WRITE_FAILED"};
    return unsigned(r) < sizeof names / sizeof *names ? names[r] : "NVRTC_ERROR unknown";
}
inline nvrtcResult nvrtcVersion(int* major, int* minor) {
    if (!major || !minor) return NVRTC_ERROR_INVALID_INPUT;
    int v = 0;
    cudaDriverGetVersion(&v);
    *major = v / 1000;
    *minor = v % 1000 / 10;
    return NVRTC_SUCCESS;
}
inline nvrtcResult nvrtcCreateProgram(nvrtcProgram* prog, const char* src, const char*, int numHeaders, const char* const* headers, const char* const* includeNames) {
    if (!prog || !src || numHeaders < 0 || (numHeaders && (!headers || !includeNames))) return NVRTC_ERROR_INVALID_INPUT;
    nvrtcProgram p = new _nvrtcProgram;
    p->source.text = src;
    for (int i = 0; i < numHeaders; ++i) p->source.headers.push_back({includeNames[i], headers[i]});
    *prog = p;
    return NVRTC_SUCCESS;
}
inline nvrtcResult nvrtcDestroyProgram(nvrtcProgram* prog) {
    if (!prog || !*prog) return NVRTC_ERROR_INVALID_PROGRAM;
    delete *prog;
    *prog = nullptr;
    return NVRTC_SUCCESS;
}
inline nvrtcResult nvrtcAddNameExpression(nvrtcProgram p, const char* name) {
    if (!p) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!name) return NVRTC_ERROR_INVALID_INPUT;
    if (p->compiled) return NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION;
    p->lowered[name] = "";
    return NVRTC_SUCCESS;
}
inline nvrtcResult nvrtcCompileProgram(nvrtcProgram p, int numOptions, const char* const* options) {
    if (!p) return NVRTC_ERROR_INVALID_PROGRAM;
    if (numOptions < 0 || (numOptions && !options)) return NVRTC_ERROR_INVALID_INPUT;
    p->log.clear();
    if (!s2c::rtc::options(p->source, p->relocatable, numOptions, options, p->log)) return NVRTC_ERROR_INVALID_OPTION;
    for (auto& e : p->lowered) {
        std::string n = e.first;
        while (!n.empty() && (n[0] == '&' || n[0] == ' ' || n[0] == ':')) n.erase(0, 1);
        if (n.find('<') != std::string::npos) {
            p->log = "s2c: the name expression " + e.first + " names a template; kernels translated at run time cannot be templates yet\n";
            return NVRTC_ERROR_COMPILATION;
        }
        const size_t c = n.rfind(':');
        e.second = c == std::string::npos ? n : n.substr(c + 1);
    }
    p->image = p->source.pack();
    if (!p->relocatable) {   // a relocatable one may call functions of another module: it is translated when linked
        const std::shared_ptr<s2c::rtc::Module> m = s2c::rtc::load(p->image, p->log);
        if (!m) return NVRTC_ERROR_COMPILATION;
        for (const auto& e : p->lowered)
            if (!s2c::rtc::find(*m, e.second)) { p->log += "name expression " + e.first + " is not a kernel\n"; return NVRTC_ERROR_COMPILATION; }
    }
    p->compiled = true;
    return NVRTC_SUCCESS;
}
inline nvrtcResult nvrtcGetLoweredName(nvrtcProgram p, const char* name, const char** lowered) {
    if (!p) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!name || !lowered) return NVRTC_ERROR_INVALID_INPUT;
    if (!p->compiled) return NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
    const auto it = p->lowered.find(name);
    if (it == p->lowered.end()) return NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
    *lowered = it->second.c_str();
    return NVRTC_SUCCESS;
}
namespace s2c { namespace rtc {
inline nvrtcResult textSize(nvrtcProgram p, const std::string& t, bool ready, size_t* n) {
    if (!p || !ready) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!n) return NVRTC_ERROR_INVALID_INPUT;
    *n = t.size() + 1;
    return NVRTC_SUCCESS;
}
inline nvrtcResult textCopy(nvrtcProgram p, const std::string& t, bool ready, char* out) {
    if (!p || !ready) return NVRTC_ERROR_INVALID_PROGRAM;
    if (!out) return NVRTC_ERROR_INVALID_INPUT;
    std::memcpy(out, t.c_str(), t.size() + 1);
    return NVRTC_SUCCESS;
}
} }
inline nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram p, size_t* n) { return p ? s2c::rtc::textSize(p, p->log, true, n) : NVRTC_ERROR_INVALID_PROGRAM; }
inline nvrtcResult nvrtcGetProgramLog(nvrtcProgram p, char* log) { return p ? s2c::rtc::textCopy(p, p->log, true, log) : NVRTC_ERROR_INVALID_PROGRAM; }
#define S2C_NVRTC_FORM(F, WHEN) \
    inline nvrtcResult nvrtcGet##F##Size(nvrtcProgram p, size_t* n) { return p ? s2c::rtc::textSize(p, p->image, p->compiled && (WHEN), n) : NVRTC_ERROR_INVALID_PROGRAM; } \
    inline nvrtcResult nvrtcGet##F(nvrtcProgram p, char* out) { return p ? s2c::rtc::textCopy(p, p->image, p->compiled && (WHEN), out) : NVRTC_ERROR_INVALID_PROGRAM; }
S2C_NVRTC_FORM(PTX, true)
S2C_NVRTC_FORM(CUBIN, true)
S2C_NVRTC_FORM(LTOIR, p->relocatable)
S2C_NVRTC_FORM(TileIR, true)
#undef S2C_NVRTC_FORM
inline nvrtcResult nvrtcGetNumSupportedArchs(int* n) { if (!n) return NVRTC_ERROR_INVALID_INPUT; *n = 1; return NVRTC_SUCCESS; }
inline nvrtcResult nvrtcGetSupportedArchs(int* a) {
    if (!a) return NVRTC_ERROR_INVALID_INPUT;
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0)) return NVRTC_ERROR_INTERNAL_ERROR;
    *a = p.major * 10 + p.minor;
    return NVRTC_SUCCESS;
}
