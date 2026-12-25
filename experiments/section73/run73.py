import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "calculator/scripts"))
from run_section73_payload import BUDGETS, arguments, configure

DIMS = {"sift": 128, "word2vec": 300, "msong": 420, "gist": 960}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            checksum.update(block)
    return checksum.hexdigest()


def stage(args, device):
    ds = args.dataset
    ndk = Path(os.environ["ANDROID_NDK_ROOT"])
    cxx = ndk / "toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++"
    binaries = {
        "section73_payload": ROOT / "calculator/src/section73_payload.cpp",
        "kernel_test": HERE / "kernel_test.cpp",
    }
    data = ROOT / "baseline/data" / ds
    assets = {
        name: args.out / name
        for name in (
            "float32.mvpay",
            "global_sq8.mvpay",
            "flat_route.mvroute",
            "pq_route.mvroute",
            "pq_pruned_route.mvroute",
            "centroid_truth.ivecs",
        )
    }
    assets["cluster_sq8.mvsq"] = args.cluster_sq
    for ext in ("query.fvecs", "groundtruth.ivecs"):
        name = f"{ds}_{ext}"
        assets[name] = data / name
    for path in assets.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    for name, source in binaries.items():
        assets[name] = args.out / name
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O3",
                "-static-libstdc++",
                f"-DSECTION73_DIM={DIMS[ds]}",
                source,
                "-o",
                assets[name],
            ],
            check=True,
        )
    device.shell("mkdir", "-p", device.remote)
    for name, path in assets.items():
        target = f"{device.remote}/{name}"
        subprocess.run(device.adb + ["push", path, target], check=True)
        if device.shell("sha256sum", target).split()[0] != digest(path):
            raise RuntimeError(f"Checksum mismatch for {target}")
        if name in binaries:
            device.shell("chmod", "755", target)
    print(device.shell("taskset", "40", f"{device.remote}/kernel_test").strip())


def main():
    parser = argparse.ArgumentParser(description="Run routing and payload ablations on Android.")
    arguments(parser)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--cluster-sq", type=Path)
    parser.add_argument("--budgets", nargs="+", type=int)
    args = parser.parse_args()
    device = configure(parser, args)
    budgets = args.budgets or BUDGETS[args.dataset]
    if min(budgets) < 1:
        parser.error("Probe budgets must be positive")
    if args.stage:
        if not args.cluster_sq or not os.environ.get("ANDROID_NDK_ROOT"):
            parser.error("--stage requires --cluster-sq and ANDROID_NDK_ROOT")
        stage(args, device)
    for budget in budgets:
        for route in ("pq_pruned", "flat", "pq"):
            repeats = args.repeats if route == "pq_pruned" else 1
            device.measure(
                args.out / f"p{budget}", budget, args.offset, args.queries, args.warmup, repeats, route
            )


if __name__ == "__main__":
    main()
