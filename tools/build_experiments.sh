#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
: "${ANDROID_NDK_ROOT:?Set ANDROID_NDK_ROOT to NDK r26c or a compatible release}"
prefix="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28"
cc="$prefix-clang"
cxx="$prefix-clang++"
dest=build/experiments
mkdir -p "$dest"
"$cc" -std=c11 -O3 calculator/scripts/sample_board_power.c -o "$dest/sample_board_power"
"$cc" -std=c11 -D_GNU_SOURCE -O3 -shared -fPIC experiments/energy/io_marker.c -ldl -o "$dest/io_marker.so"
"$cxx" -std=c++17 -O3 -DNDEBUG -static-libstdc++ baseline/search.cpp -o "$dest/hnsw_search_arm64"
"$cxx" -std=c++17 -O3 -DNDEBUG -static-libstdc++ -Ihnswlib-master/hnswlib calculator/src/section76_updates.cpp -o "$dest/section76"
