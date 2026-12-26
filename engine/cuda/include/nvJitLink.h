// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// w20n: nvJitLink on s2c (see s2c_rtc.h): the linked modules become one source, in the order they were added.
#pragma once
#include <s2c_rtc.h>
#include <cstdint>

typedef enum {
    NVJITLINK_SUCCESS = 0, NVJITLINK_ERROR_UNRECOGNIZED_OPTION, NVJITLINK_ERROR_MISSING_ARCH, NVJITLINK_ERROR_INVALID_INPUT,
    NVJITLINK_ERROR_PTX_COMPILE, NVJITLINK_ERROR_NVVM_COMPILE, NVJITLINK_ERROR_INTERNAL, NVJITLINK_ERROR_THREADPOOL,
    NVJITLINK_ERROR_UNRECOGNIZED_INPUT, NVJITLINK_ERROR_FINALIZE
} nvJitLinkResult;
typedef enum {
    NVJITLINK_INPUT_NONE = 0, NVJITLINK_INPUT_CUBIN = 1, NVJITLINK_INPUT_PTX, NVJITLINK_INPUT_LTOIR, NVJITLINK_INPUT_FATBIN,
    NVJITLINK_INPUT_OBJECT, NVJITLINK_INPUT_LIBRARY, NVJITLINK_INPUT_INDEX, NVJITLINK_INPUT_ANY = 10
} nvJitLinkInputType;
struct nvJitLink { s2c::rtc::Source source; std::string log, info, image; bool any = false, done = false; };
typedef nvJitLink* nvJitLinkHandle;

inline nvJitLinkResult nvJitLinkVersion(unsigned int* major, unsigned int* minor) {
    if (!major || !minor) return NVJITLINK_ERROR_INVALID_INPUT;
    int v = 0;
    cudaDriverGetVersion(&v);
    *major = unsigned(v / 1000);
    *minor = unsigned(v % 1000 / 10);
    return NVJITLINK_SUCCESS;
}
inline nvJitLinkResult nvJitLinkCreate(nvJitLinkHandle* h, uint32_t n, const char** opts) {
    if (!h || (n && !opts)) return NVJITLINK_ERROR_INVALID_INPUT;
    bool arch = false;
    for (uint32_t i = 0; i < n; ++i) arch = arch || std::strncmp(opts[i], "-arch=", 6) == 0;
    if (!arch) return NVJITLINK_ERROR_MISSING_ARCH;
    *h = new nvJitLink;
    return NVJITLINK_SUCCESS;
}
inline nvJitLinkResult nvJitLinkDestroy(nvJitLinkHandle* h) {
    if (!h || !*h) return NVJITLINK_ERROR_INVALID_INPUT;
    delete *h;
    *h = nullptr;
    return NVJITLINK_SUCCESS;
}
inline nvJitLinkResult nvJitLinkAddData(nvJitLinkHandle h, nvJitLinkInputType, const void* data, size_t size, const char* name) {
    if (!h || !data || !size || h->done) return NVJITLINK_ERROR_INVALID_INPUT;
    const std::string text(static_cast<const char*>(data), strnlen(static_cast<const char*>(data), size));
    s2c::rtc::Source s;
    if (!s.unpack(text.c_str())) { h->log += std::string(name ? name : "input") + ": not a module made by s2c\n"; return NVJITLINK_ERROR_UNRECOGNIZED_INPUT; }
    if (!h->source.merge(s, h->log)) return NVJITLINK_ERROR_INVALID_INPUT;
    h->any = true;
    return NVJITLINK_SUCCESS;
}
inline nvJitLinkResult nvJitLinkAddFile(nvJitLinkHandle h, nvJitLinkInputType t, const char* file) {
    if (!h || !file) return NVJITLINK_ERROR_INVALID_INPUT;
    std::ifstream in(file, std::ios::binary);
    if (!in) { h->log += std::string("cannot read ") + file + "\n"; return NVJITLINK_ERROR_INVALID_INPUT; }
    std::stringstream ss;
    ss << in.rdbuf();
    return nvJitLinkAddData(h, t, ss.str().c_str(), ss.str().size() + 1, file);
}
inline nvJitLinkResult nvJitLinkComplete(nvJitLinkHandle h) {
    if (!h || !h->any || h->done) return NVJITLINK_ERROR_INVALID_INPUT;
    h->image = h->source.pack();
    std::string said;
    if (!s2c::rtc::load(h->image, said)) { h->log += said; return NVJITLINK_ERROR_NVVM_COMPILE; }
    h->info = said;
    h->done = true;
    return NVJITLINK_SUCCESS;
}
namespace s2c { namespace rtc {
inline nvJitLinkResult linkText(nvJitLinkHandle h, const std::string& t, bool ready, size_t* n, void* out) {   // sizes count the NUL; 0: nothing
    if (!h || !ready || (!n && !out)) return NVJITLINK_ERROR_INVALID_INPUT;
    if (n) *n = t.empty() ? 0 : t.size() + 1;
    if (out && !t.empty()) std::memcpy(out, t.c_str(), t.size() + 1);
    return NVJITLINK_SUCCESS;
}
} }
#define S2C_LINK_TEXT(F, T, WHEN) \
    inline nvJitLinkResult nvJitLinkGet##F##Size(nvJitLinkHandle h, size_t* n) { return h ? s2c::rtc::linkText(h, h->T, WHEN, n, nullptr) : NVJITLINK_ERROR_INVALID_INPUT; }
S2C_LINK_TEXT(LinkedCubin, image, h->done)
S2C_LINK_TEXT(LinkedPtx, image, h->done)
S2C_LINK_TEXT(ErrorLog, log, true)
S2C_LINK_TEXT(InfoLog, info, true)
#undef S2C_LINK_TEXT
inline nvJitLinkResult nvJitLinkGetLinkedCubin(nvJitLinkHandle h, void* out) { return h ? s2c::rtc::linkText(h, h->image, h->done, nullptr, out) : NVJITLINK_ERROR_INVALID_INPUT; }
inline nvJitLinkResult nvJitLinkGetLinkedPtx(nvJitLinkHandle h, char* out) { return h ? s2c::rtc::linkText(h, h->image, h->done, nullptr, out) : NVJITLINK_ERROR_INVALID_INPUT; }
inline nvJitLinkResult nvJitLinkGetErrorLog(nvJitLinkHandle h, char* out) { return h ? s2c::rtc::linkText(h, h->log, true, nullptr, out) : NVJITLINK_ERROR_INVALID_INPUT; }
inline nvJitLinkResult nvJitLinkGetInfoLog(nvJitLinkHandle h, char* out) { return h ? s2c::rtc::linkText(h, h->info, true, nullptr, out) : NVJITLINK_ERROR_INVALID_INPUT; }
