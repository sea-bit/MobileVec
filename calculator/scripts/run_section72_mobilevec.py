#!/usr/bin/env python3

import argparse
import csv
import re
import shlex
import subprocess
from pathlib import Path

from run_calculator_device_sweep import RESULT_FIELDS

DATASETS = {
    "sift": (
        "balanced_cluster_centers_new.fvecs",
        "balanced_cluster_labels_new.ivecs",
        "cluster_sq_codes_8bit_with_meta_10000.fvecs",
        2000,
        8000,
    ),
    **{
        name: (
            f"cluster_centers_{name}_10000.fvecs",
            f"cluster_labels_{name}_10000.ivecs",
            f"cluster_sq_codes_8bit_with_meta_10000_{name}.fvecs",
            200,
            800,
        )
        for name in ("word2vec", "msong", "gist")
    },
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", required=True)
    p.add_argument("--device-dir", required=True, help="Staged root with bin/ and dataset folders")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--probes", type=int, nargs="+", required=True)
    p.add_argument(
        "--mode", choices=("double_buffer", "no_double_buffer", "cpu_only"), default="double_buffer"
    )
    p.add_argument("--cpu-mask", default="40")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--max-candidates", type=int, default=100000)
    p.add_argument("--rerank-percent", type=int, default=20)
    p.add_argument("--base", help="Staged original fvecs for exact reranking")
    p.add_argument("--host-sq-malloc", action="store_true", help="Use host heap for the stored SQ index")
    p.add_argument("--query-offset", type=int)
    p.add_argument("--query-limit", type=int)
    p.add_argument("--warmup", type=int)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--run-label", help="Suffix to distinguish separate runs in the same output directory"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.run_label and not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_label):
        p.error("--run-label accepts letters, digits, underscores and hyphens")
    return args


def main():
    args = parse_args()
    centers, labels, sq, offset, query_limit = DATASETS[args.dataset]
    if args.query_offset is not None:
        offset = args.query_offset
    if args.query_limit is not None:
        query_limit = args.query_limit
    warmup = args.warmup if args.warmup is not None else offset
    dataset_root = f"{args.device_dir}/{args.dataset}"
    launcher = f"{args.device_dir}/bin"
    args.output.mkdir(parents=True, exist_ok=True)
    tag = f"mobilevec_{args.dataset}_{args.mode}_batch{args.batch}_offset{offset}_n{query_limit}"
    if args.run_label:
        tag = f"{tag}_{args.run_label}"
    with (args.output / f"{tag}.csv").open("x", newline="") as output:
        writer = None
        for probes in args.probes:
            for rep in range(1, args.repeats + 1):
                log_tag = f"{tag}_p{probes}_r{rep}"
                env = {
                    "LD_LIBRARY_PATH": f"{launcher}:/vendor/lib64",
                    "DSP_LIBRARY_PATH": launcher,
                    "ADSP_LIBRARY_PATH": launcher,
                    "OMP_NUM_THREADS": "1",
                    "CALC_EXP_CENTERS_FILE": f"{dataset_root}/{centers}",
                    "CALC_EXP_CLUSTER_SQ_FILE": f"{dataset_root}/{sq}",
                    "CALC_EXP_ASSIGN_FILE": f"{dataset_root}/{labels}",
                    "CALC_EXP_QUERY_FILE": f"{dataset_root}/{args.dataset}_query.fvecs",
                    "CALC_EXP_GT_FILE": f"{dataset_root}/{args.dataset}_groundtruth.ivecs",
                    "CALC_EXP_QUERY_OFFSET": str(offset),
                    "CALC_EXP_QUERY_LIMIT": str(query_limit),
                    "CALC_EXP_WARMUP_QUERIES": str(warmup),
                    "CALC_EXP_QUERY_WINDOW_METRICS": "1",
                    "CALC_EXP_RESULTS_CSV": f"{args.device_dir}/results/{log_tag}.csv",
                    "CALC_EXP_MODES": args.mode,
                    "CALC_EXP_BATCH_SIZE": str(args.batch),
                    "CALC_EXP_ACTUAL_CAND": str(probes),
                    "CALC_EXP_MAX_CANDIDATES_PER_QUERY": str(args.max_candidates),
                    "CALC_EXP_RERANK_CANDIDATES": str(args.max_candidates),
                    "CALC_EXP_RERANK_PERCENT": str(args.rerank_percent),
                }
                if args.base:
                    env["CALC_EXP_BASE_FILE"] = args.base
                    env["CALC_EXP_EXACT_RERANK"] = "1"
                if args.host_sq_malloc:
                    env["CALC_EXP_HOST_SQ_MALLOC"] = "1"
                command = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
                command += " " + shlex.join(
                    ["taskset", args.cpu_mask, f"{launcher}/calculator", "-d", "3", "-U", "1", "-q", "1"]
                )
                result = subprocess.run(
                    ["adb", "-s", args.serial, "shell", command],
                    check=False,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                log = args.output / f"{log_tag}.log"
                log.write_text(f"$ {command}\n{result.stdout}")
                lines = result.stdout.splitlines()
                experiment = next(
                    (line.split(",")[1:] for line in lines if line.startswith("EXPERIMENT_RESULT,")), ()
                )
                extra = next(
                    (line.split(",")[1:] for line in lines if line.startswith("SECTION72_METRICS,")), ()
                )
                if result.returncode or len(experiment) != len(RESULT_FIELDS) or not extra:
                    raise RuntimeError(f"Experiment failed, see {log}")
                row = {"dataset": args.dataset, "repeat": rep, "exact_rerank": int(bool(args.base))}
                row.update(zip(RESULT_FIELDS, experiment))
                row.update(item.split("=", 1) for item in extra)
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                output.flush()
                print(
                    f"{log_tag} R@10={row['recall_at_10']} latency={row['avg_response_ms']} ms QPS={row['qps']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
