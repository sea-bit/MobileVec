#!/usr/bin/env python3

import os
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess

ROUTES = {
    "float32_hnsw": "flat_route",
    "pq_hnsw_unpruned": "pq_route",
    "pq_hnsw_pruned": "pq_pruned_route",
}
BUDGETS = (128, 256, 512, 1024, 1536)
STAGE = "/data/local/tmp/mobilevec/section73/sift"
PAPER = "/data/local/tmp/mobilevec/paper"
FIXTURE = STAGE


def main():
    p = argparse.ArgumentParser(description="Measure SIFT centroid recall with DSP retrieval.")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "out/section73/sift")
    p.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL"),
        required=not os.environ.get("ANDROID_SERIAL"),
    )
    p.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    p.add_argument("--queries", type=int, default=8000)
    p.add_argument("--label", default="holdout")
    p.add_argument("--warmup", type=int, default=128)
    a = p.parse_args()
    adb = ["adb", "-s", a.serial]
    out = a.out
    policies = out / "policies"
    policies.mkdir(parents=True, exist_ok=True)
    for b in a.budgets:
        (policies / f"budget_{b}.cv").write_text(f"MV_CV1 16 2 0.9 {b} 1\n1e30 {b} {b} {b}\n")
    subprocess.run(
        adb + ["push", *[str(policies / f"budget_{b}.cv") for b in a.budgets], STAGE + "/"],
        capture_output=True,
        check=True,
    )

    with (out / f"routing_{a.label}.csv").open("x", newline="") as csvfile:
        writer = None
        for b in a.budgets:
            for label, index in ROUTES.items():
                name = f"route_{label}_{b}_{a.label}"
                remote_csv = f"{STAGE}/{name}.csv"
                env = {
                    "LD_LIBRARY_PATH": PAPER + "/bin:/vendor/lib64",
                    "ADSP_LIBRARY_PATH": PAPER + "/bin",
                    "DSP_LIBRARY_PATH": PAPER + "/bin",
                    "OMP_NUM_THREADS": "1",
                    "CALC_PAPER_ROUTE": f"{STAGE}/{index}.mvroute",
                    "CALC_PAPER_SQ": f"{STAGE}/cluster_sq8.mvsq",
                    "CALC_PAPER_CV": f"{STAGE}/budget_{b}.cv",
                    "CALC_PAPER_MODE": "double",
                    "CALC_PAPER_CLIP_OFFSET": "0",
                    "CALC_PAPER_CENTROID_TRUTH": f"{STAGE}/centroid_truth.ivecs",
                    "CALC_PAPER_DETAILS": remote_csv,
                    "CALC_EXP_QUERY_FILE": f"{FIXTURE}/sift_query.fvecs",
                    "CALC_EXP_GT_FILE": f"{FIXTURE}/sift_groundtruth.ivecs",
                    "CALC_EXP_BATCH_SIZE": "4",
                    "CALC_EXP_QUERY_OFFSET": "2000",
                    "CALC_EXP_QUERY_LIMIT": str(a.queries),
                    "CALC_EXP_WARMUP_QUERIES": str(a.warmup),
                }
                cmd = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
                cmd += " " + shlex.join(
                    ["taskset", "40", PAPER + "/bin/calculator", "-d", "3", "-U", "1", "-q", "1"]
                )
                print(
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "start",
                    label,
                    b,
                    flush=True,
                )
                run = subprocess.run(adb + ["shell", cmd], capture_output=True, text=True)
                (out / f"{name}.log").write_text(cmd + "\n" + run.stdout + run.stderr)
                line = next(
                    (s for s in run.stdout.splitlines() if s.startswith("MOBILEVEC_PAPER,")), None
                )
                if run.returncode or line is None:
                    raise RuntimeError(f"{name} failed: see log")
                record = dict(x.split("=", 1) for x in line.split(",")[1:])
                assert int(record["dsp_batches"]) > 0 and int(record["rss_reset"]) == 1
                assert int(record["queries"]) == a.queries and float(record["avg_probes"]) == b
                assert int(record["ef_search"]) == b and float(record["avg_rounds"]) == 1
                local = out / f"{name}_per_query.csv"
                subprocess.run(adb + ["pull", remote_csv, str(local)], capture_output=True, check=True)
                with local.open() as f:
                    rows = list(csv.DictReader(f))
                assert [int(r["qid"]) for r in rows] == list(range(2000, 2000 + a.queries))
                for hit, rate in (
                    ("hits10", "r10"),
                    ("centroid_hits10", "centroid_r10"),
                    ("centroid_top10_in_probes", "centroid_top10_coverage"),
                ):
                    assert (
                        abs(sum(int(r[hit]) for r in rows) / (10 * a.queries) - float(record[rate]))
                        < 1e-7
                    )
                row = {"route": label, "candidate_clusters": b, "details": local.name, **record}
                if writer is None:
                    writer = csv.DictWriter(csvfile, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                csvfile.flush()
                print(label, b, "centroid", record["centroid_r10"], "vector", record["r10"], flush=True)


if __name__ == "__main__":
    main()
