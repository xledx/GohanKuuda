// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xledx
// Prints the name (key) under which the service looks for a built program. prog_key ENGINE_FOLDER FILE.cu
#include "Programs.h"
int main(int c, char** v) {
    if (c != 3) return 2;
    auto sum = [](const std::string& p) -> std::string {
        FILE* f = fopen(p.c_str(), "rb"); if (!f) return "-"; CC_SHA256_CTX x; CC_SHA256_Init(&x); char b[1 << 16]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) CC_SHA256_Update(&x, b, CC_LONG(n)); fclose(f);
        unsigned char m[32]; CC_SHA256_Final(m, &x); char h[65]; for (int i = 0; i < 32; ++i) snprintf(h + 2 * i, 3, "%02x", m[i]); return h; };
    const std::string k = programs::key(v[1], {v[2]}, sum); puts(k.c_str()); return k.empty();
}
