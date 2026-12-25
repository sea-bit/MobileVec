#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ] || { [ "$#" -eq 3 ] && [ "$3" != --sq8-neon ]; }; then
    printf '%s\n' 'Usage: sh build_sec72_ivf_android.sh ANDROID_NDK BUILD_DIR [--sq8-neon]' >&2
    exit 2
fi

ndk=$(cd -- "$1" && pwd)
mkdir -p -- "$2"
build=$(cd -- "$2" && pwd)
baseline=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
toolchain="$ndk/build/cmake/android.toolchain.cmake"
llvm="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
openblas="$build/OpenBLAS-0.3.30"
faiss="$build/faiss-1.11.0"
variant=

source_archive() {
    url="$1"
    tarball="$2"
    digest="$3"
    extracted="$4"
    if [ ! -f "$tarball" ]; then
        curl -fsSL --retry 2 "$url" -o "$tarball.partial"
        mv -- "$tarball.partial" "$tarball"
    fi
    printf '%s  %s\n' "$digest" "$tarball" | sha256sum --check
    if [ ! -d "$extracted" ]; then
        tar -xzf "$tarball" -C "$build"
    fi
}

source_archive https://codeload.github.com/OpenMathLib/OpenBLAS/tar.gz/refs/tags/v0.3.30 \
    "$build/OpenBLAS-v0.3.30.tar.gz" \
    27342cff518646afb4c2b976d809102e368957974c250a25ccc965e53063c95d "$openblas"
source_archive https://codeload.github.com/facebookresearch/faiss/tar.gz/refs/tags/v1.11.0 \
    "$build/faiss-v1.11.0.tar.gz" \
    c5d517da6deb6a6d74290d7145331fc7474426025e2d826fa4a6d40670f4493c "$faiss"

if [ "$#" -eq 3 ]; then
    variant=-sq8-neon
    patched="$build/faiss-1.11.0$variant"
    if [ ! -d "$patched" ]; then
        cp -R "$faiss" "$patched"
        python3 - "$patched/faiss/impl/ScalarQuantizer.cpp" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
guard = "#if defined(__GNUC__) && __GNUC__ < 8"
if source.count(guard) != 1:
    raise ValueError("unexpected Faiss scalar quantizer compiler guard")
path.write_text(source.replace(guard, "#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 8"))
PY
    fi
    faiss="$patched"
fi

cmake -S "$openblas" -B "$build/openblas-android" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$toolchain" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DTARGET=ARMV8 \
    -DNOFORTRAN=ON -DC_LAPACK=ON -DUSE_THREAD=OFF -DBUILD_TESTING=OFF \
    -DBUILD_WITHOUT_LAPACKE=ON -DBUILD_SHARED_LIBS=OFF
cmake --build "$build/openblas-android" --target lib/libopenblas.a -j 6

blas="$build/openblas-android/lib/libopenblas.a"
faiss_build="$build/faiss-android$variant"
cmake -S "$faiss" -B "$faiss_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$toolchain" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_static \
    -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_MKL=OFF -DFAISS_ENABLE_PYTHON=OFF \
    -DFAISS_ENABLE_EXTRAS=OFF -DBUILD_TESTING=OFF -DFAISS_OPT_LEVEL=generic \
    -DBLAS_LIBRARIES="$blas" -DLAPACK_LIBRARIES="$blas"
cmake --build "$faiss_build" --target faiss -j 6

"$llvm/aarch64-linux-android29-clang++" -O3 -std=c++17 -fopenmp -static-openmp \
    -static-libstdc++ -I"$faiss" "$baseline/sec72_ivf_faiss.cpp" \
    "$faiss_build/faiss/libfaiss.a" "$blas" -o "$build/sec72_ivf_faiss$variant"
"$llvm/llvm-strip" --strip-unneeded "$build/sec72_ivf_faiss$variant"
