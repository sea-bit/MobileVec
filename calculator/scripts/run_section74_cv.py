#!/usr/bin/env python3

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess

import calibrate_paper_mobilevec as calibration

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    "sift": (2000, 8000, 128, 1536, 1800),
    "word2vec": (200, 800, 96, 1536, 1800),
    "msong": (200, 800, 24, 384, 600),
    "gist": (200, 800, 48, 864, 1000),
}


def dump(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def fixed(path, ef, budget):
    path.write_text(f"MV_CV1 16 2 0.9 {ef} 1\n1e30 {budget} 1 {budget}\n")


def invoke(a, ds, phase, start, n, **opts):
    stem = f"{ds}_{phase}_{start}"
    target = a.out / "raw" / stem
    work = a.index_root
    files = a.data_root / ds
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith(("CALC_PAPER_", "CALC_EXP_"))},
        CALC_PAPER_MODE="cpu",
        OMP_NUM_THREADS="1",
        CALC_PAPER_ROUTE=str(work / f"{ds}.mvroute"),
        CALC_PAPER_SQ=str(work / f"{ds}.mvsq"),
        CALC_PAPER_DIRECT=str(int(phase.startswith("direct"))),
        CALC_PAPER_CLIP_OFFSET=str(int(not phase.startswith("direct"))),
        CALC_EXP_QUERY_FILE=str(files / f"{ds}_query.fvecs"),
        CALC_EXP_GT_FILE=str(files / f"{ds}_groundtruth.ivecs"),
        CALC_EXP_QUERY_OFFSET=str(start),
        CALC_EXP_QUERY_LIMIT=str(n),
        CALC_EXP_BATCH_SIZE="4",
    )
    for k, v in opts.items():
        env[f"CALC_PAPER_{k}"] = str(v)
    with target.with_suffix(".log").open("w") as log:
        log.write(json.dumps({k: v for k, v in env.items() if k.startswith("CALC_")}) + "\n")
        log.flush()
        subprocess.run([a.engine], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(stem, n, flush=True)
    return target


def select_policy(a, ds, mode, traces):
    nc, _, _, widest, ef = SPECS[ds]
    prefix = a.out / "policies" / f"{ds}_{mode}"
    budget, cv, scanned, hits, ids = calibration.read(traces, nc)
    if widest != budget[-1]:
        raise ValueError(f"{ds} grid mismatch")
    choices = [
        dict(
            budget=int(b), recall=float(hits[:, i].mean() / 10), mean_scans=float(scanned[:, i].mean())
        )
        for i, b in enumerate(budget)
    ]
    adaptive = prefix.with_name(prefix.name + "_cv.cv")
    bounds, floor, bins = calibration.fit(budget, cv, scanned, hits, ids, [a.target], 0.9, 2, 4, True)
    if floor is None:
        print(f"{ds} {mode}: calibration target unreachable, using the best recall policy", flush=True)
    adaptive.write_text(
        f"MV_CV1 16 2 0.9 {ef} 4\n"
        + "".join(
            f"{u:.12g} {b['initial']} {b['step']} {b['maximum']}\n"
            for u, b in zip([*bounds, 1e30], bins)
        )
    )
    matched = next(
        (p for p in choices if p["recall"] >= a.target),
        max(choices, key=lambda p: (p["recall"], -p["budget"])),
    )
    fixed(prefix.with_name(prefix.name + "_fixed.cv"), ef, matched["budget"])
    if mode == "weighted":
        fixed(prefix.with_name(prefix.name + "_wide.cv"), ef, widest)
    dump(prefix.with_name(prefix.name + "_fixed_grid.csv"), choices)


def run_holdout(a, ds, phase, start, n, audit=False):
    stem = f"{ds}_{phase}_{start}"
    target = a.out / "raw" / stem
    opts = dict(CV=a.out / "policies" / f"{ds}_{phase}.cv", DETAILS=target.with_suffix(".csv"))
    if audit:
        opts["AUDIT_NEIGHBORS"] = target.with_suffix(".neighbors.csv")
    return invoke(a, ds, phase, start, n, **opts)


def main():
    p = argparse.ArgumentParser(
        description="Calibrate CV and fixed search budgets on a fresh index and run paired queries."
    )
    p.add_argument("--engine", type=Path, default=ROOT / "build/host/mobilevec_host")
    p.add_argument("--index-root", type=Path, default=ROOT / "out/indexes")
    p.add_argument("--data-root", type=Path, default=ROOT / "baseline/data")
    p.add_argument("--out", type=Path, default=ROOT / "out/section74")
    p.add_argument("--datasets", nargs="+", choices=SPECS, default=list(SPECS))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--target", type=float, default=0.98)
    p.add_argument("--calibrate-only", action="store_true")
    a = p.parse_args()
    if not 0 < a.target <= 1 or a.jobs < 1:
        p.error("Use 0 < target <= 1 and a positive job count")
    for sub in ("raw", "policies"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        for ds in dict.fromkeys(a.datasets):
            nc, nh, step, wide, ef = SPECS[ds]
            for mode in ("weighted", "direct"):
                chunk = 250 if ds == "sift" else 50
                jobs = [
                    pool.submit(
                        invoke,
                        a,
                        ds,
                        mode + "_cal",
                        start,
                        min(chunk, nc - start),
                        TRACE=a.out / "raw" / f"{ds}_{mode}_cal_{start}.csv",
                        TRACE_STEP=step,
                        TRACE_MAX=wide,
                        EF=ef,
                    )
                    for start in range(0, nc, chunk)
                ]
                select_policy(a, ds, mode, [f.result().with_suffix(".csv") for f in jobs])
                if a.calibrate_only:
                    continue
                chunk = 400 if ds == "sift" else 100
                policies = ("fixed", "cv", "wide") if mode == "weighted" else ("fixed", "cv")
                jobs = [
                    pool.submit(
                        run_holdout,
                        a,
                        ds,
                        f"{mode}_{policy}",
                        start,
                        min(chunk, nc + nh - start),
                        mode == "weighted" and policy == "cv",
                    )
                    for policy in policies
                    for start in range(nc, nc + nh, chunk)
                ]
                for task in as_completed(jobs):
                    task.result()


if __name__ == "__main__":
    main()
