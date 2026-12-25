#!/usr/bin/env python3

import argparse
import csv
import subprocess
import time
from pathlib import Path
from typing import Tuple

RESULT_FIELDS = [
    "mode",
    "query_count",
    "batch_size",
    "actual_cand",
    "rerank_candidates",
    "recall_at_10",
    "recall_at_1",
    "total_latency_ms",
    "avg_latency_ms",
    "cpu_prepare_ms",
    "cpu_post_ms",
    "host_dsp_call_ms",
    "dsp_kernel_ms",
    "fastrpc_cache_overhead_ms",
    "candidate_read_bytes",
    "candidate_read_bandwidth_gbps",
    "diff_write_bytes",
    "diff_write_bandwidth_gbps",
    "dsp_prefetch",
    "double_buffer",
    "worker_count",
    "worker_min_queries",
    "worker_max_queries",
    "worker_avg_queries",
    "worker_min_us",
    "worker_max_us",
    "worker_avg_us",
]

DATASETS = {
    "ukbench": {
        "dir": "/data/local/tmp/calculator_data/ukbench",
        "sq": "cluster_sq_codes_8bit_with_meta_10000_ukbench.fvecs",
        "cand": "ukbench_top1500_candidates.txt",
        "query": "ukbench_query.fvecs",
        "assign": "cluster_labels_ukbench_10000.ivecs",
        "gt": "ukbench_groundtruth.ivecs",
    },
    "msong": {
        "dir": "/data/local/tmp/calculator_data/msong",
        "sq": "cluster_sq_codes_8bit_with_meta_10000_msong.fvecs",
        "cand": "msong_top1500_candidates.txt",
        "query": "msong_query.fvecs",
        "assign": "cluster_labels_msong_10000.ivecs",
        "gt": "msong_groundtruth.ivecs",
    },
    "gist_cap800": {
        "dir": "/data/local/tmp/calculator_data/gist_cap800",
        "sq": "cluster_sq_codes_8bit_with_meta_10000_gist.fvecs",
        "cand": "gist_top1500_candidates.txt",
        "query": "gist_query.fvecs",
        "assign": "cluster_labels_gist_10000.ivecs",
        "gt": "gist_groundtruth.ivecs",
    },
    "word2vec_cap800": {
        "dir": "/data/local/tmp/calculator_data/word2vec_cap800",
        "sq": "cluster_sq_codes_8bit_with_meta_10000_word2vec.fvecs",
        "cand": "word2vec_top1500_candidates.txt",
        "query": "word2vec_query.fvecs",
        "assign": "cluster_labels_word2vec_10000.ivecs",
        "gt": "word2vec_groundtruth.ivecs",
    },
    "word2vec_plain": {
        "dir": "/data/local/tmp/calculator_data/word2vec_plain",
        "sq": "cluster_sq_codes_8bit_with_meta_10000_word2vec.fvecs",
        "cand": "word2vec_top1500_candidates.txt",
        "query": "word2vec_query.fvecs",
        "assign": "cluster_labels_word2vec_10000.ivecs",
        "gt": "word2vec_groundtruth.ivecs",
    },
}

BASE_FILES = {
    "ukbench": "/data/local/tmp/calculator_data/ukbench_base.fvecs",
    "msong": "/data/local/tmp/calculator_data/msong_base.fvecs",
    "gist_cap800": "/data/local/tmp/calculator_data/gist_base.fvecs",
    "word2vec_cap800": "/data/local/tmp/calculator_data/word2vec_base.fvecs",
    "word2vec_plain": "/data/local/tmp/calculator_data/word2vec_base.fvecs",
}


def parse_point(text: str) -> Tuple[int, int, int, int]:
    parts = text.split(":")
    if len(parts) not in (2, 4):
        raise argparse.ArgumentTypeError(
            "point must be actual:rerank or actual:rerank:max_candidates:batch"
        )
    actual = int(parts[0])
    rerank = int(parts[1])
    max_candidates = int(parts[2]) if len(parts) == 4 else 200000
    batch = int(parts[3]) if len(parts) == 4 else 1
    return actual, rerank, max_candidates, batch


def run_point(
    dataset: str, point: Tuple[int, int, int, int], query_limit: int, mode: str, exact_rerank: bool
) -> dict:
    actual, rerank, max_candidates, batch = point
    spec = DATASETS[dataset]
    base = spec["dir"]
    env = {
        "LD_LIBRARY_PATH": "/data/local/tmp/calculator_bench:$LD_LIBRARY_PATH",
        "DSP_LIBRARY_PATH": "/data/local/tmp/calculator_bench",
        "ADSP_LIBRARY_PATH": "/data/local/tmp/calculator_bench",
        "CALC_EXP_CLUSTER_SQ_FILE": f"{base}/{spec['sq']}",
        "CALC_EXP_CANDIDATE_FILE": f"{base}/{spec['cand']}",
        "CALC_EXP_QUERY_FILE": f"{base}/{spec['query']}",
        "CALC_EXP_ASSIGN_FILE": f"{base}/{spec['assign']}",
        "CALC_EXP_GT_FILE": f"{base}/{spec['gt']}",
        "CALC_EXP_QUERY_LIMIT": str(query_limit),
        "CALC_EXP_BATCH_SIZE": str(batch),
        "CALC_EXP_ACTUAL_CAND": str(actual),
        "CALC_EXP_RERANK_CANDIDATES": str(rerank),
        "CALC_EXP_MAX_CANDIDATES_PER_QUERY": str(max_candidates),
        "CALC_EXP_MODES": mode,
    }
    if exact_rerank:
        env["CALC_EXP_EXACT_RERANK"] = "1"
        env["CALC_EXP_BASE_FILE"] = BASE_FILES[dataset]
    exports = "; ".join(
        f"export {key}='{value}'"
        for key, value in env.items()
        if key in ("LD_LIBRARY_PATH", "DSP_LIBRARY_PATH", "ADSP_LIBRARY_PATH")
    )
    assignments = " ".join(
        f"{key}='{value}'" for key, value in env.items() if not key.startswith(("LD_", "DSP_", "ADSP_"))
    )
    shell_cmd = f"{exports}; {assignments} /data/local/tmp/calculator_bench/calculator -d 3 -U 1 -q 1"
    start = time.time()
    proc = subprocess.run(
        ["adb", "shell", shell_cmd],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = time.time() - start

    result_line = None
    for line in proc.stdout.splitlines():
        if line.startswith("EXPERIMENT_RESULT,"):
            result_line = line
    if proc.returncode != 0 or result_line is None:
        raise RuntimeError(
            f"run failed for {dataset} {point}\nreturncode={proc.returncode}\n{proc.stdout}"
        )

    values = result_line.split(",")[1:]
    row = {"dataset": dataset, "elapsed_s": f"{elapsed:.3f}"}
    row.update(dict(zip(RESULT_FIELDS, values)))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run calculator device sweeps over adb.")
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--query-limit", type=int, default=200)
    parser.add_argument("--mode", default="double_buffer")
    parser.add_argument("--exact-rerank", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--point", action="append", type=parse_point, required=True)
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "elapsed_s"] + RESULT_FIELDS
    write_header = not out.exists()
    with out.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for point in args.point:
            print(
                f"running {args.dataset} actual={point[0]} rerank={point[1]} max={point[2]} batch={point[3]}",
                flush=True,
            )
            row = run_point(args.dataset, point, args.query_limit, args.mode, args.exact_rerank)
            writer.writerow(row)
            handle.flush()
            print(
                f"done recall@10={row['recall_at_10']} recall@1={row['recall_at_1']} "
                f"avg_ms={row['avg_latency_ms']} qps={1000.0 / float(row['avg_latency_ms']):.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
