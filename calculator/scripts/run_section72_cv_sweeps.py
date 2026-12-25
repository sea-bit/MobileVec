#!/usr/bin/env python3

import os
import argparse
import csv
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Run calibrated MobileVec budget sweeps on Android.")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL"),
        required=not os.environ.get("ANDROID_SERIAL"),
    )
    p.add_argument("--device-dir", default="/data/local/tmp/mobilevec/paper")
    p.add_argument("--references-only", action="store_true")
    p.add_argument("--sweeps-only", action="store_true")
    a = p.parse_args()
    if a.references_only and a.sweeps_only:
        p.error("select at most one schedule filter")
    with (a.out / "operating-points.csv").open() as f:
        rows = list(csv.DictReader(f))
    adb = ["adb", "-s", a.serial]
    device = f"{a.device_dir}/index/"
    files = [a.out / "policies" / (row["policy"] + ".cv") for row in rows]
    if not files or not all(f.is_file() for f in files):
        p.error("Generate the sweep policies first.")
    subprocess.run(adb + ["shell", "mkdir", "-p", device, f"{a.device_dir}/results"], check=True)
    subprocess.run(adb + ["push", *map(str, files), device], check=True, capture_output=True)
    runner = Path(__file__).resolve().with_name("run_paper_mobilevec.py")
    key = lambda r: (
        0 if r["role"] == "reference" else 1,
        ("sift", "gist", "msong", "word2vec").index(r["dataset"]),
    )
    failed = False
    for r in sorted(rows, key=key):
        ds, mode, role = r["dataset"], r["implementation"], r["role"]
        if role == "reference":
            if a.sweeps_only:
                continue
            repeats = 3
        else:
            if a.references_only:
                continue
            repeats = 1
        variant = "clip" if mode == "clip" else "eq17"
        label = f"{variant}_{role}"
        command = [
            sys.executable,
            "-u",
            str(runner),
            "--serial",
            a.serial,
            "--device-dir",
            a.device_dir,
            "--dataset",
            ds,
            "--policy",
            r["policy"],
            "--batch",
            r["batch"],
            "--output",
            str(a.out),
            "--label",
            label,
            "--repeats",
            str(repeats),
        ]
        if mode == "clip":
            command.append("--clip-offset")
        print(
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "start",
            ds,
            label,
            repeats,
            flush=True,
        )
        rc = subprocess.run(command).returncode
        print(
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "end",
            ds,
            label,
            rc,
            flush=True,
        )
        failed |= rc != 0
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
