#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xledx
# Builds dist/GohanKuuda.app and dist/GohanKuuda-<version>.zip. Needs Apple's command line tools; tested on macOS 14 and 15.
# The app runs on macOS 10.13 or later. It is signed on this Mac only ("ad hoc"), not with an Apple developer certificate.
set -eu
cd "$(dirname "$0")"; W=$PWD; O=$W/dist
[ ! -e "$O" ] || { echo "dist/ is there already. Move it away first."; exit 1; }
V=$(plutil -extract CFBundleShortVersionString raw app/Info.plist)
E=$O/engine; A=$O/GohanKuuda.app; R=$A/Contents/Resources; K=$R/kit
C="clang++ -std=c++17 -O2 -mmacosx-version-min=10.13 -Werror=unguarded-availability -Werror=unguarded-availability-new"
mkdir -p "$E/build" "$A/Contents/MacOS" "$R/samples" "$R/docs/examples" "$K/programs"
rsync -a --exclude '.*' engine/cuda engine/third_party "$E/"
chmod 755 "$E/cuda/tools/tileiras"   # files uploaded through a browser lose this

# 1. The converter, the runtime, the service, the memory probe and the menu
p=()
$C "$E/cuda/s2cc.cpp" -o "$E/build/s2cc" & p+=($!)
$C -I "$E/cuda/include" -I "$E/third_party/metal-cpp" -c "$E/cuda/runtime/s2c_runtime.cpp" -o "$E/build/s2c_runtime.o" & p+=($!)
$C -DS2C_METAL=0 -I "$E/cuda/include" -c "$E/cuda/runtime/s2c_runtime.cpp" -o "$E/build/s2c_runtime_cpu.o" & p+=($!)
$C -I "$E/cuda/include" -c "$E/cuda/runtime/s2c_cpu.cpp" -o "$E/build/s2c_cpu.o" & p+=($!)
$C -I app app/gohankuuda_resident.cpp -o "$K/gohankuuda_resident" & p+=($!)
$C -fobjc-arc app/gohankuuda_memprobe.mm -o "$K/gohankuuda_memprobe" -framework Metal -framework Foundation -framework CoreGraphics & p+=($!)
$C -fobjc-arc -I app -I engine/cuda/runtime app/GohanKuudaMenu.mm -o "$A/Contents/MacOS/GohanKuuda" -framework Cocoa -framework IOKit -framework DiskArbitration -framework QuartzCore & p+=($!)
for j in "${p[@]}"; do wait "$j"; done

# 2. The parts that the app copies to its working folder when it starts
rsync -a "$E" "$K/"
( cd "$K"; { echo "GohanKuuda $V, made $(date '+%Y-%m-%d %H:%M')"; for f in gohankuuda_resident gohankuuda_memprobe engine/build/s2cc engine/build/s2c_runtime.o engine/build/s2c_runtime_cpu.o engine/build/s2c_cpu.o; do echo "binary $f $(shasum -a 256 "$f" | cut -c1-64)"; done; } > BUILD_RECORD.txt )

# 3. The built-in computations, converted here so that they also run on a Mac without developer tools.
#    They are made in a separate folder and named without it, so that no path of this Mac gets into them.
export S2C_MACOS_MIN=10.13; T=$(mktemp -d "${TMPDIR:-/tmp}/gkbuild.XXXXXX"); trap 'find "$T" -depth -delete' EXIT
ditto "$E" "$T/e"; clang++ -std=c++17 -O1 -I app tools/prog_key.cpp -o "$T/key"; cp app/samples/*.cu app/gpu_check.cu "$T/"; cd "$T"; p=()
convert() { ./e/build/s2cc "$1.cu" -I. -o "$1" > "$1.log" 2>&1 || { echo "Could not convert $1.cu:"; cat "$1.log"; return 1; }; }
for f in sample_*.cu gpu_check.cu; do convert "${f%.cu}" & p+=($!); done
for j in "${p[@]}"; do wait "$j"; done
for f in sample_*.cu; do k=$(./key "$K/engine" "$T/$f"); [ ${#k} = 64 ]; cp "${f%.cu}" "$K/programs/$k"; printf %s "$(shasum -a 256 "$K/programs/$k" | cut -c1-64)" > "$K/programs/$k.sum"; chmod 755 "$K/programs/$k"; done
cp gpu_check "$K/gohankuuda_gpucheck"; chmod 755 "$K/gohankuuda_gpucheck"; cd "$W"
( cd "$K"; { echo "kit $V"; find . -type f ! -name KIT.txt ! -name BUILD_RECORD.txt -print0 | sort -z | xargs -0 shasum -a 256; } > KIT.txt )
cp app/gpu_check.cu "$K/"   # its source, only to be read: it is not copied to the working folder

# 4. The documents that can be read in the app. The specification loses only its link to the other language
cp app/Info.plist "$A/Contents/"; printf 'APPL????' > "$A/Contents/PkgInfo"; cp app/GohanKuuda.icns LICENSE NOTICE THIRD_PARTY_NOTICES.md "$R/"
cp app/samples/*.cu "$R/samples/"; cp app/docs/*.md ACKNOWLEDGMENTS*.md docs/test_images.png docs/demo_no[1-4].jpg "$R/docs/"; cp examples/gallery.cu examples/pseudo_vram_32g.cu "$R/docs/examples/"
for f in SPECIFICATION.md SPECIFICATION.ja.md; do grep -q "v$V" $f || { echo "$f is about another version than $V"; exit 1; }; awk '/^\[[^]]*\]\(SPECIFICATION[.a-z]*\.md\)$/ {getline; next} {print}' $f > "$R/docs/$f"; done

# 5. Check, sign, pack
[ "$(uname -m)" != x86_64 ] || for f in "$A/Contents/MacOS/GohanKuuda" "$K"/gohankuuda_resident "$K"/gohankuuda_memprobe "$K"/gohankuuda_gpucheck "$K/engine/build/s2cc" $(find "$K/programs" -type f ! -name '*.sum'); do otool -l "$f" | grep -A3 LC_VERSION_MIN_MACOSX | grep -q 'version 10.13' || { echo "Not made for macOS 10.13: $f"; exit 1; }; done
chmod -R u+rwX,go+rX,go-w "$A"; codesign -s - --force "$A"; codesign --verify --strict "$A"
mkdir "$T/GohanKuuda"; ditto --norsrc --noextattr --noacl "$A" "$T/GohanKuuda/GohanKuuda.app"; cp app/README.txt "$T/GohanKuuda/"
ditto -c -k --norsrc --noextattr --keepParent "$T/GohanKuuda" "$O/GohanKuuda-$V.zip"
echo "built: $A"; echo "packed: $O/GohanKuuda-$V.zip"
