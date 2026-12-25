#!/usr/bin/env python3

import os
import argparse
from pathlib import Path
import subprocess
from types import SimpleNamespace

from run_paper_mobilevec import run
from run_section74_cv import SPECS, dump, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--section74", type=Path, required=True)
    p.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL"),
        required=not os.environ.get("ANDROID_SERIAL"),
    )
    p.add_argument("--bundle", default="/data/local/tmp/mobilevec/paper")
    p.add_argument("--shared-runtime", default="/data/local/tmp/mobilevec/section75/bin")
    p.add_argument("--fixture", default="/data/local/tmp/mobilevec/data")
    p.add_argument("--remote", default="/data/local/tmp/mobilevec/section74")
    a = p.parse_args()
    raw = a.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    adb = ["adb", "-s", a.serial]
    subprocess.run(adb + ["shell", f"mkdir -p {a.remote}"], check=True)
    totals = []
    for ds, (offset, _, _, _, _) in SPECS.items():
        runs = {}
        n = 128 if ds == "sift" else 64
        for scoring in ("weighted", "direct"):
            for alloc in ("fixed", "cv"):
                policy = f"{ds}_{scoring}_{alloc}"
                local = a.section74 / "policies" / f"{policy}.cv"
                remote_policy = f"sec74_samefloor_{policy}"
                subprocess.run(
                    adb + ["push", str(local), f"{a.bundle}/index/{remote_policy}.cv"],
                    check=True,
                    capture_output=True,
                )
                args = SimpleNamespace(
                    dataset=ds,
                    output=raw,
                    serial=a.serial,
                    device_dir=a.bundle,
                    fixture=a.fixture,
                    runtime=a.shared_runtime,
                    results_dir=a.remote,
                    batch=1,
                    offset=offset,
                    clip_offset=scoring == "weighted",
                    n=n,
                    warmup=16,
                    verify=False,
                    label=policy,
                    policy=remote_policy,
                    mode="cpu",
                    direct=scoring == "direct",
                )
                logged = run(args, 1)
                assert int(logged["direct_l2"]) == int(args.direct)
                keys = range(10)
                top = lambda row: tuple(row[f"id{i}"] for i in keys)
                files = [
                    f
                    for f in (a.section74 / "raw").glob(f"{policy}_*.csv")
                    if not f.name.endswith(".neighbors.csv")
                ]
                same = {
                    int(v["qid"]): top(v)
                    for f in files
                    for v in read(f)
                    if offset <= int(v["qid"]) < offset + n
                }
                out = read(raw / logged["details"])
                diffs = sum(top(v) != same[int(v["qid"])] for v in out)
                baseline = (
                    runs[scoring, "fixed"]["scan_sq_bytes_per_q"]
                    if alloc == "cv"
                    else logged["scan_sq_bytes_per_q"]
                )
                runs[scoring, alloc] = logged
                totals.append(
                    dict(
                        scoring=scoring,
                        allocation=alloc,
                        host_device_top10_order_diffs=diffs,
                        scan_over_fixed=float(logged["scan_sq_bytes_per_q"]) / float(baseline),
                        **logged,
                    )
                )
                dump(a.out / "device_checks.csv", totals)
                print(ds, scoring, alloc, logged["r10"], logged["amortized_ms"], diffs, flush=True)


if __name__ == "__main__":
    main()
