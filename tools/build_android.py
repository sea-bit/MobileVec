from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import os
import subprocess

root = Path(__file__).resolve().parents[1]
variants = root / "experiments/section74/variants"
paths = {
    name: variants / name for name in ("scalar", "neon", "fused", "replay", "fast", "bounded", "local")
}


def main():
    parser = argparse.ArgumentParser(description="Compile MobileVec CPU variants for Android arm64.")
    parser.add_argument(
        "variants", nargs="*", metavar="VARIANT", help="Default: all. Choices: " + ", ".join(paths)
    )
    parser.add_argument("--ndk", type=Path, default=os.environ.get("ANDROID_NDK_ROOT"))
    parser.add_argument("--host", default="linux-x86_64")
    parser.add_argument("--api", type=int, default=28)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=root / "build/variants")
    args = parser.parse_args()
    if not args.ndk:
        parser.error("Specify --ndk or ANDROID_NDK_ROOT")
    cxx = (
        args.ndk
        / "toolchains/llvm/prebuilt"
        / args.host
        / "bin"
        / f"aarch64-linux-android{args.api}-clang++"
    )
    if not cxx.is_file():
        parser.error(f"Cannot find {cxx}")
    names = list(dict.fromkeys(args.variants or paths))
    if set(names) - paths.keys():
        parser.error("Choose from " + ", ".join(paths))

    def build(name):
        source = paths[name] / "search.cpp"
        output = args.out / name / "calculator"
        output.parent.mkdir(parents=True, exist_ok=True)
        flags = ["-std=c++17", "-O3", "-DNDEBUG", "-fopenmp", "-static-libstdc++"]
        if name in ("bounded", "local"):
            flags.append("-march=armv8.2-a+dotprod")
        subprocess.run([cxx, *flags, "-I", root / "calculator/src", source, "-o", output], check=True)
        print(name, output, hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(build, names))


if __name__ == "__main__":
    main()
