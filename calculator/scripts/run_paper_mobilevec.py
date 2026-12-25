#!/usr/bin/env python3

import os
import argparse
import csv
from pathlib import Path
import shlex
import subprocess
import time


def build_command(args, iteration):
    original = f"{args.fixture}/{args.dataset}"
    bundle = args.device_dir
    runtime = getattr(args, "runtime", None) or f"{bundle}/bin"
    results_dir = getattr(args, "results_dir", None) or f"{bundle}/results"
    stem = f"{args.dataset}_{args.mode}_b{args.batch}_{args.offset}_{args.n}_{args.label}_r{iteration}"
    details = f"{results_dir}/{stem}.csv"
    env = {
        "LD_LIBRARY_PATH": runtime + ":/vendor/lib64",
        "ADSP_LIBRARY_PATH": runtime,
        "DSP_LIBRARY_PATH": runtime,
        "OMP_NUM_THREADS": "1",
        "CALC_PAPER_ROUTE": f"{bundle}/index/{args.dataset}.mvroute",
        "CALC_PAPER_SQ": f"{bundle}/index/{args.dataset}.mvsq",
        "CALC_PAPER_CV": f"{bundle}/index/{args.policy or args.dataset}.cv",
        "CALC_PAPER_MODE": args.mode,
        "CALC_PAPER_VERIFY_ABSDIFF": int(args.verify),
        "CALC_PAPER_CLIP_OFFSET": int(args.clip_offset),
        "CALC_EXP_QUERY_FILE": f"{original}/{args.dataset}_query.fvecs",
        "CALC_EXP_GT_FILE": f"{original}/{args.dataset}_groundtruth.ivecs",
        "CALC_EXP_BATCH_SIZE": args.batch,
        "CALC_EXP_QUERY_OFFSET": args.offset,
        "CALC_EXP_QUERY_LIMIT": args.n,
        "CALC_EXP_WARMUP_QUERIES": args.warmup,
        "CALC_PAPER_DETAILS": details,
    }
    timing = getattr(args, "batch_events", False)
    if timing:
        env["CALC_PAPER_BATCH_EVENTS"] = f"{results_dir}/{stem}.events.csv"
    if getattr(args, "energy", False):
        env["CALC_PAPER_ENERGY_WINDOW"] = 1
    if not getattr(args, "prefetch", True):
        env["CALC_PAPER_PREFETCH"] = 0
    if getattr(args, "direct", False):
        env["CALC_PAPER_DIRECT"] = 1
    command = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    command += " " + shlex.join(
        ["taskset", "40", f"{runtime}/calculator", "-d", "3", "-U", "1", "-q", "1"]
    )
    return command, env, stem


def run(args, iteration):
    command, env, stem = build_command(args, iteration)
    details = env["CALC_PAPER_DETAILS"]
    timing = "CALC_PAPER_BATCH_EVENTS" in env
    adb = ["adb"] + (["-s", args.serial] if args.serial else [])
    result = subprocess.run(adb + ["shell", command], capture_output=True, text=True)
    (args.output / f"{stem}.log").write_text(f"$ {command}\n" + result.stdout + result.stderr)
    rows = [s for s in result.stdout.splitlines() if s.startswith("MOBILEVEC_PAPER,")]
    if result.returncode or len(rows) != 1:
        raise RuntimeError(f"{stem}: no successful benchmark, see log")
    row = dict(x.split("=", 1) for x in rows[0].split(",")[1:])
    assert (
        int(row["queries"]) == args.n
        and int(row["offset"]) == args.offset
        and int(row["rss_reset"]) == 1
    )
    if args.mode != "cpu":
        assert int(row["dsp_batches"]) > 0 and float(row["dsp_avg_workers"]) > 0
        assert (
            abs(
                int(row["dsp_candidates"]) * int(row["dim"]) / args.n
                - float(row["scan_sq_bytes_per_q"])
            )
            < 0.01
        )
    if args.clip_offset:
        assert row.get("clip_offset") == "1"
    if timing:
        windows = [s for s in result.stdout.splitlines() if s.startswith("MOBILEVEC_QUERY_WINDOW,")]
        assert len(windows) == 1
        _, begin, end, n = windows[0].split(",")
        assert int(n) == args.n
        name = f"{stem}_events.csv"
        subprocess.run(
            adb + ["pull", env["CALC_PAPER_BATCH_EVENTS"], str(args.output / name)],
            capture_output=True,
            check=True,
        )
        row.update(events=name, window_start=begin, window_end=end)
    local = args.output / f"{stem}_per_query.csv"
    subprocess.run(adb + ["pull", details, str(local)], capture_output=True, check=True)
    with local.open() as f:
        lines = list(csv.DictReader(f))
    assert [int(x["qid"]) for x in lines] == list(range(args.offset, args.offset + args.n))
    assert abs(sum(int(x["hits10"]) for x in lines) / (10 * args.n) - float(row["r10"])) < 1e-7
    return {"dataset": args.dataset, "iteration": iteration, "details": local.name, **row}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    p.add_argument("--device-dir", default="/data/local/tmp/mobilevec/paper")
    p.add_argument("--fixture", default="/data/local/tmp/mobilevec/data")
    p.add_argument("--dataset", choices=("sift", "word2vec", "msong", "gist"), required=True)
    p.add_argument("--mode", choices=("double", "serial", "cpu"), default="double")
    p.add_argument("--policy")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--offset", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--warmup", type=int, default=128)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--clip-offset",
        action="store_true",
        help="Add a per-cluster clipping penalty to the coarse-ranking score. The default scorer follows Eq. (17).",
    )
    p.add_argument("--label", default="holdout")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.offset is None:
        a.offset = 2000 if a.dataset == "sift" else 200
    if a.n is None:
        a.n = 8000 if a.dataset == "sift" else 800
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / f"{a.dataset}_{a.mode}_b{a.batch}_{a.offset}_{a.n}_{a.label}.csv"
    with path.open("x", newline="") as fp:
        writer = None
        for i in range(1, a.repeats + 1):
            if i > 1:
                time.sleep(2)
            row = run(a, i)
            if writer is None:
                writer = csv.DictWriter(fp, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            fp.flush()
            print(a.dataset, i, row["r10"], row["amortized_ms"], row["qps"], flush=True)


if __name__ == "__main__":
    main()
