import argparse
import hashlib
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/section74"
BUNDLE = "/data/local/tmp/mobilevec/paper"
FIXTURE = "/data/local/tmp/mobilevec/data"
RUNTIME = "/data/local/tmp/mobilevec/section75/bin"
WORK = "/data/local/tmp/mobilevec/section74"
DATASETS = ("sift", "word2vec", "msong", "gist")
BUDGETS = ("fixed", "cv")
LIBRARIES = {
    "libcalculator.so": ROOT / "build/android/ship/libcalculator.so",
    "libcalculator_skel.so": ROOT / "build/dsp/ship/libcalculator_skel.so",
}
BASE = {"calculator": ROOT / "build/android/ship/calculator", **LIBRARIES}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def policy_name(dataset, scoring, budget):
    return f"sec74_samefloor_{dataset}_{scoring}_{budget}"


def shared_files(datasets, budgets=BUDGETS):
    files = {f"{RUNTIME}/{name}": path for name, path in BASE.items()}
    for ds in datasets:
        for scoring in ("direct", "weighted"):
            for budget in budgets:
                name = policy_name(ds, scoring, budget)
                files[f"{BUNDLE}/index/{name}.cv"] = OUT / "policies" / f"{ds}_{scoring}_{budget}.cv"
    return files


def check_files(files):
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")


def adb(serial, *cmd):
    return subprocess.check_output(["adb", "-s", serial, *cmd], text=True).strip()


def deploy(serial, files, push):
    check_files(files)
    if push:
        dirs = sorted({str(Path(path).parent) for path in files})
        adb(serial, "shell", "mkdir", "-p", *dirs)
    missing = []
    for target, source in files.items():
        found = adb(serial, "shell", f"if test -f {target}; then sha256sum {target}; fi")
        if not found and push:
            missing.append((target, source))
        elif not found or found.split()[0] != digest(source):
            raise RuntimeError(
                f"Missing or conflicting device file {target}. Prepare a clean workspace."
            )
    for target, source in missing:
        adb(serial, "push", str(source), target)
        if adb(serial, "shell", "sha256sum", target).split()[0] != digest(source):
            raise RuntimeError(f"Checksum mismatch for {target}")
    if push:
        for target in files:
            if target.endswith("/calculator"):
                adb(serial, "shell", "chmod", "755", target)


def main():
    parser = argparse.ArgumentParser(
        description="Check the RPC binaries and calibration policies before device runs."
    )
    parser.add_argument("--push", action="store_true", help="Install missing files on the device.")
    parser.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    args = parser.parse_args()
    files = shared_files(args.dataset or DATASETS)
    if args.push:
        if not args.serial:
            parser.error("Select a test device with --serial or ANDROID_SERIAL")
        deploy(args.serial, files, True)
    else:
        check_files(files)
    print("Checked", len(files), "files")


if __name__ == "__main__":
    main()
