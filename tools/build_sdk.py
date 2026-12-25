import argparse
import os
import subprocess
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Build the Android host or Hexagon v75 targets")
    p.add_argument("target", choices=["android", "dsp"])
    p.add_argument("--sdk", default=os.getenv("HEXAGON_SDK_ROOT"), type=Path)
    p.add_argument(
        "--ndk", default=os.getenv("ANDROID_NDK") or os.getenv("ANDROID_NDK_ROOT"), type=Path
    )
    p.add_argument("--tools", default=os.getenv("HEXAGON_TOOLS_ROOT"), type=Path)
    p.add_argument("--build-dir", type=Path)
    impl = p.add_mutually_exclusive_group()
    impl.add_argument("--search-source", type=Path)
    impl.add_argument("--shards", action="store_true", help="Use the single-query four-shard DSP host")
    p.add_argument("--jobs", default=4, type=int)
    args = p.parse_args()
    if not args.sdk:
        p.error("Set HEXAGON_SDK_ROOT or pass --sdk")
    sdk = args.sdk.resolve()
    cmake_root = sdk / "build/cmake"
    if not (cmake_root / "hexagon_fun.cmake").is_file():
        p.error(f"Hexagon SDK not found at {sdk}")
    host = args.target == "android"
    tools = (args.tools or sdk / "tools/HEXAGON_Tools/19.0.04").resolve()
    if not host and (args.search_source or args.shards):
        p.error("The search switches require the android target")
    output = args.target
    if args.shards:
        args.search_source = repo / "experiments/section74/variants/shards/search.cpp"
        output = "android-shards"
    build = (args.build_dir or repo / "build" / output).resolve()
    src = repo / "calculator"
    env = dict(os.environ, HEXAGON_SDK_ROOT=str(sdk), HEXAGON_CMAKE_ROOT=str(cmake_root))
    paths = [str(sdk / "tools/cmake-3.28.3-linux-x86_64/bin"), str(tools / "Tools/bin"), env["PATH"]]
    env["PATH"] = os.pathsep.join(paths)
    config = dict(CMAKE_BUILD_TYPE="Release", HEXAGON_SDK_ROOT=sdk, HEXAGON_CMAKE_ROOT=cmake_root)
    for kind in ("ARCHIVE", "LIBRARY", "RUNTIME"):
        config[f"CMAKE_{kind}_OUTPUT_DIRECTORY"] = build / "ship"
    if host:
        if not args.ndk:
            p.error("Set ANDROID_NDK or pass --ndk")
        env["ANDROID_NDK"] = str(args.ndk.resolve())
        config.update(
            CMAKE_SYSTEM_NAME="Android",
            OS_TYPE="HLOS",
            DSP_TYPE=3,
            ANDROID_ABI="arm64-v8a",
            ANDROID_NATIVE_API_LEVEL=26,
            ANDROID_STL="c++_static",
            ANDROID_NDK=args.ndk.resolve(),
            PREBUILT_LIB_DIR="android_aarch64",
            CMAKE_TOOLCHAIN_FILE=cmake_root / "android_toolchain.cmake",
            V="android_ReleaseG_aarch64",
            MOBILEVEC_SEARCH_SOURCE=(
                args.search_source or src / "src/mobilevec_paper_search.cpp"
            ).resolve(),
        )
    else:
        if not (tools / "Tools/bin/hexagon-clang").is_file():
            p.error("Set HEXAGON_TOOLS_ROOT or pass --tools for Hexagon Tools 19")
        env["HEXAGON_TOOLS_ROOT"] = str(tools)
        config.update(
            CMAKE_TOOLCHAIN_FILE=cmake_root / "hexagon_toolchain.cmake",
            DSP_VERSION="v75",
            HEXAGON_TOOLS_ROOT=tools,
            PREBUILT_LIB_DIR="hexagon_toolv19_v75",
            QURT_OS=0,
            V="hexagon_ReleaseG_toolv19_v75",
            ADD_SYMBOLS=1,
            DO_SYSTEM_INCLUDE=0,
        )
    flags = [f"-D{k}={v}" for k, v in config.items()]
    subprocess.run(["cmake", "-S", src, "-B", build, "-G", "Ninja", *flags], check=True, env=env)
    subprocess.run(["cmake", "--build", build, "--parallel", str(args.jobs)], check=True, env=env)
    print(f"Build directory  {build}")
    print(f"Runtime files    {build / 'ship'}")
    if host:
        print(
            "Use calculator and libcalculator.so alongside libcalculator_skel.so from the dsp target."
        )
        if args.shards:
            print(
                "Set CALC_EXP_BATCH_SIZE=1 and CALC_PAPER_MODE=serial or double. CALC_PAPER_DSP_SHARDS defaults to 4."
            )


if __name__ == "__main__":
    main()
