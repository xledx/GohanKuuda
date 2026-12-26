#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xledx
# Builds everything into dist/. Needs macOS 14 or later and Apple's command line tools.
set -eu
cd "$(dirname "$0")"; R=$PWD/dist; mkdir -p "$R/engine/build" "$R/GohanKuuda.app/Contents/MacOS" "$R/GohanKuuda.app/Contents/Resources" "$R/inbox" "$R/outbox" "$R/work"
ditto engine/cuda "$R/engine/cuda"; ditto engine/third_party "$R/engine/third_party"
chmod +x "$R/engine/cuda/tools/tileiras"   # files uploaded through a browser lose this
C="-std=c++17 -O2 -mmacosx-version-min=10.15"; A="-std=c++17 -O2 -fobjc-arc -mmacosx-version-min=14.0"; E=$R/engine; X="$R/GohanKuuda.app/Contents"
p=()
clang++ $C "$E/cuda/s2cc.cpp" -o "$E/build/s2cc" & p+=($!)
clang++ $C -I "$E/cuda/include" -I "$E/third_party/metal-cpp" -c "$E/cuda/runtime/s2c_runtime.cpp" -o "$E/build/s2c_runtime.o" & p+=($!)
clang++ $C -DS2C_METAL=0 -I "$E/cuda/include" -c "$E/cuda/runtime/s2c_runtime.cpp" -o "$E/build/s2c_runtime_cpu.o" & p+=($!)
clang++ $C -I "$E/cuda/include" -c "$E/cuda/runtime/s2c_cpu.cpp" -o "$E/build/s2c_cpu.o" & p+=($!)
for j in "${p[@]}"; do wait "$j"; done
clang++ -std=c++17 -O2 -mmacosx-version-min=14.0 app/gohankuuda_resident.cpp -o "$R/gohankuuda_resident"
clang++ $A -I engine/cuda/runtime app/GohanKuudaMenu.mm -o "$X/MacOS/GohanKuuda" -framework Cocoa -framework IOKit -framework DiskArbitration
clang++ $A app/gohankuuda_memprobe.mm -o "$R/gohankuuda_memprobe" -framework Metal -framework Foundation
cp app/Info.plist "$X/"; cp app/GohanKuuda.icns "$X/Resources/"; cp LICENSE NOTICE THIRD_PARTY_NOTICES.md "$R/"
( cd "$R"; for f in gohankuuda_resident gohankuuda_memprobe GohanKuuda.app/Contents/MacOS/GohanKuuda GohanKuuda.app/Contents/Info.plist engine/build/s2cc engine/build/s2c_runtime.o engine/build/s2c_runtime_cpu.o engine/build/s2c_cpu.o; do echo "binary $f $(shasum -a 256 "$f" | cut -c1-64)"; done > BUILD_RECORD.txt )
echo "built: $R/GohanKuuda.app"
