#!/usr/bin/env python3

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


from run_incremental_insert_ratio_experiment import (
    CALC_ROOT,
    DATASETS,
    DEVICE_DATA_DIR,
    DEVICE_RESULTS_DIR,
    FULL_RESULT_FIELDS,
    adb_pull,
    adb_push,
    adb_shell,
    build_prefix_sq_and_assignment,
    build_shell_command,
    dataset_files,
    f,
    load_labels,
    log,
    push_common_dataset_files,
    push_split_files,
    read_fvecs_memmap,
    read_sq_header_minmax,
    write_csv,
)

DEFAULT_RUN_TAG = "insert_query_sweep_p80_p90"
QS_DEVICE_BENCH_DIR = "/data/local/tmp/calculator_bench_qsweep"
DEFAULT_RATIOS = [0.8, 0.9]
DEFAULT_QUERY_SWEEPS: Dict[str, List[int]] = {
    "sift": [20, 40, 80, 160, 400, 1000, 1500],
    "gist_cap800": [20, 50, 100, 200, 350, 500],
    "word2vec_plain": [20, 50, 100, 200],
    "ukbench": [10, 20, 40, 80, 160, 300],
    "msong": [20, 50, 100, 200, 350, 500],
}


def qps(query_count: str, total_latency_ms: str) -> str:
    qc = f({"v": query_count}, "v")
    total = f({"v": total_latency_ms}, "v")
    if qc <= 0.0 or total <= 0.0:
        return "0.000000"
    return f"{qc * 1000.0 / total:.6f}"


def existing_keys(path: Path, key_fields: Sequence[str]) -> Dict[Tuple[str, ...], Dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    out: Dict[Tuple[str, ...], Dict[str, str]] = {}
    for row in rows:
        if row.get("status") == "ok":
            out[tuple(row.get(k, "") for k in key_fields)] = row
    return out


def append_or_replace_csv(path: Path, rows: List[Dict[str, str]], key_fields: Sequence[str]) -> None:
    by_key: Dict[Tuple[str, ...], Dict[str, str]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                by_key[tuple(row.get(k, "") for k in key_fields)] = row
    for row in rows:
        by_key[tuple(row.get(k, "") for k in key_fields)] = row
    write_csv(path, list(by_key.values()))


def make_sweep_spec(spec: Dict[str, object], actual_cand: int) -> Dict[str, object]:
    out = dict(spec)
    max_candidates = int(spec["max_candidates_per_query"])
    out["actual_cand"] = int(actual_cand)
    out["rerank_candidates"] = max_candidates
    return out


def push_bench_binaries() -> None:
    adb_push(
        CALC_ROOT.parent / "build/android" / "ship" / "calculator",
        f"{QS_DEVICE_BENCH_DIR}/calculator",
    )
    adb_push(
        CALC_ROOT.parent / "build/android" / "ship" / "libcalculator.so",
        f"{QS_DEVICE_BENCH_DIR}/libcalculator.so",
    )


def sweep_base_env(
    sq: str,
    candidate: str,
    query: str,
    assign: str,
    gt: str,
    base: str,
    spec: Dict[str, object],
    query_limit: int,
) -> Dict[str, str]:
    return {
        "LD_LIBRARY_PATH": QS_DEVICE_BENCH_DIR,
        "DSP_LIBRARY_PATH": QS_DEVICE_BENCH_DIR,
        "ADSP_LIBRARY_PATH": QS_DEVICE_BENCH_DIR,
        "CALC_EXP_CLUSTER_SQ_FILE": sq,
        "CALC_EXP_CANDIDATE_FILE": candidate,
        "CALC_EXP_QUERY_FILE": query,
        "CALC_EXP_ASSIGN_FILE": assign,
        "CALC_EXP_GT_FILE": gt,
        "CALC_EXP_BASE_FILE": base,
        "CALC_EXP_EXACT_RERANK": "1",
        "CALC_EXP_HOST_SQ_MALLOC": "1",
        "CALC_EXP_QUERY_LIMIT": str(query_limit),
        "CALC_EXP_BATCH_SIZE": str(spec["batch_size"]),
        "CALC_EXP_ACTUAL_CAND": str(spec["actual_cand"]),
        "CALC_EXP_RERANK_CANDIDATES": str(spec["rerank_candidates"]),
        "CALC_EXP_MAX_CANDIDATES_PER_QUERY": str(spec["max_candidates_per_query"]),
    }


def run_full_point(
    dataset: str,
    actual_cand: int,
    spec: Dict[str, object],
    device_files: Dict[str, str],
    run_dir: Path,
    query_limit: int,
) -> Dict[str, str]:
    env = sweep_base_env(
        device_files["sq"],
        device_files["candidate"],
        device_files["query"],
        device_files["assign"],
        device_files["gt"],
        device_files["base"],
        spec,
        query_limit,
    )
    env["CALC_EXP_MODES"] = "cpu_only"
    shell_cmd = build_shell_command(env, f"{QS_DEVICE_BENCH_DIR}/calculator")
    log(f"running full query sweep: {dataset} actual_cand={actual_cand}")
    start = time.time()
    proc = adb_shell(shell_cmd, check=False, capture_output=True)
    elapsed = time.time() - start
    stdout_path = run_dir / "logs" / f"{dataset}_full_ac{actual_cand}_stdout.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")

    result_line = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("EXPERIMENT_RESULT,"):
            result_line = line
    row = {
        "dataset": dataset,
        "actual_cand": str(actual_cand),
        "max_candidates_per_query": str(spec["max_candidates_per_query"]),
        "rerank_candidates": str(spec["rerank_candidates"]),
        "query_limit_requested": str(query_limit),
        "elapsed_wall_s": f"{elapsed:.3f}",
    }
    if proc.returncode != 0 or result_line is None:
        row.update(
            {
                "status": "failed",
                "error": f"full point failed returncode={proc.returncode}; see {stdout_path}",
            }
        )
        return row

    values = result_line.split(",")[1:]
    row.update({"status": "ok"})
    row.update(dict(zip(FULL_RESULT_FIELDS, values)))
    row["qps"] = qps(row.get("query_count", "0"), row.get("total_latency_ms", "0"))
    adb_pull(
        f"{DEVICE_RESULTS_DIR}/heterogeneous_ablation_results.csv",
        run_dir / "raw" / f"{dataset}_full_ac{actual_cand}_results.csv",
        check=False,
    )
    return row


def run_incremental_point(
    dataset: str,
    split_name: str,
    actual_cand: int,
    spec: Dict[str, object],
    device_files: Dict[str, str],
    run_dir: Path,
    query_limit: int,
) -> Dict[str, str]:
    output_prefix = f"{DEVICE_RESULTS_DIR}/query_sweep_{dataset}_{split_name}_ac{actual_cand}"
    env = sweep_base_env(
        device_files["sq"],
        device_files["candidate"],
        device_files["query"],
        device_files["assign"],
        device_files["gt"],
        device_files["base"],
        spec,
        query_limit,
    )
    env.update(
        {
            "CALC_UPDATE_EXP": "1",
            "CALC_UPDATE_SEARCH_MODE": "cpu_only",
            "CALC_UPDATE_MODE": "insert",
            "CALC_UPDATE_INSERT_FILE": device_files["insert"],
            "CALC_UPDATE_INSERT_LABEL_FILE": device_files["insert_label"],
            "CALC_UPDATE_FORCE_MERGE": "0",
            "CALC_UPDATE_MERGE_THRESHOLD": "0",
            "CALC_UPDATE_OUTPUT_PREFIX": output_prefix,
        }
    )
    shell_cmd = build_shell_command(env, f"{QS_DEVICE_BENCH_DIR}/calculator")
    log(f"running insert query sweep: {dataset}/{split_name} actual_cand={actual_cand}")
    adb_shell(
        f"rm -f {DEVICE_RESULTS_DIR}/dynamic_update_results.csv", check=False, capture_output=True
    )
    start = time.time()
    proc = adb_shell(shell_cmd, check=False, capture_output=True)
    elapsed = time.time() - start
    stdout_path = run_dir / "logs" / f"{dataset}_{split_name}_ac{actual_cand}_incremental_stdout.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")
    row = {
        "dataset": dataset,
        "split": split_name,
        "actual_cand": str(actual_cand),
        "max_candidates_per_query": str(spec["max_candidates_per_query"]),
        "rerank_candidates": str(spec["rerank_candidates"]),
        "query_limit_requested": str(query_limit),
        "elapsed_wall_s": f"{elapsed:.3f}",
    }
    if proc.returncode != 0:
        row.update(
            {
                "status": "failed",
                "error": f"incremental point failed returncode={proc.returncode}; see {stdout_path}",
            }
        )
        return row
    result_line = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("DYNAMIC_UPDATE_RESULT,"):
            result_line = line
    if result_line is None:
        row.update(
            {
                "status": "failed",
                "error": f"dynamic result line missing; see {stdout_path}",
            }
        )
        return row

    local_csv = run_dir / "raw" / f"{dataset}_{split_name}_ac{actual_cand}_dynamic_update_results.csv"
    adb_pull(f"{DEVICE_RESULTS_DIR}/dynamic_update_results.csv", local_csv, check=False)
    if not local_csv.exists():
        row.update({"status": "failed", "error": f"dynamic csv missing; see {stdout_path}"})
        return row
    with local_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        row.update({"status": "failed", "error": f"dynamic csv empty; see {local_csv}"})
        return row
    row.update(rows[0])
    row.update(
        {"dataset": dataset, "split": split_name, "status": "ok", "elapsed_wall_s": f"{elapsed:.3f}"}
    )
    if "after_qps" not in row:
        row["after_qps"] = qps(row.get("query_count", "0"), row.get("after_total_latency_ms", "0"))
    if "before_qps" not in row:
        row["before_qps"] = qps(row.get("query_count", "0"), row.get("before_total_latency_ms", "0"))
    return row


def enrich_incremental_row(
    row: Dict[str, str], full: Dict[str, str], manifest: Dict[str, object]
) -> None:
    full_r10 = f(full, "recall_at_10")
    full_r1 = f(full, "recall_at_1")
    row["initial_ratio"] = f"{float(manifest['prefix_n']) / float(manifest['full_nbase']):.6f}"
    row["insert_ratio"] = f"{float(manifest['insert_count']) / float(manifest['full_nbase']):.6f}"
    row["full_nbase"] = str(manifest["full_nbase"])
    row["prefix_n"] = str(manifest["prefix_n"])
    row["insert_count_expected"] = str(manifest["insert_count"])
    if full.get("status") == "ok" and row.get("status") == "ok":
        row["full_recall_at_10"] = full.get("recall_at_10", "")
        row["full_recall_at_1"] = full.get("recall_at_1", "")
        row["full_avg_latency_ms"] = full.get("avg_latency_ms", "")
        row["full_qps"] = full.get("qps", "")
        row["recall10_after_minus_full"] = f"{f(row, 'recall_after') - full_r10:.6f}"
        row["recall1_after_minus_full"] = f"{f(row, 'recall1_after') - full_r1:.6f}"
        row["after_qps_minus_full"] = f"{f(row, 'after_qps') - f(full, 'qps'):.6f}"
        row["after_latency_minus_full_ms"] = (
            f"{f(row, 'after_avg_latency_ms') - f(full, 'avg_latency_ms'):.6f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep query parameters for full index vs dynamic suffix insert index."
    )
    parser.add_argument(
        "--datasets", nargs="*", default=list(DATASETS.keys()), choices=list(DATASETS.keys())
    )
    parser.add_argument(
        "--ratios", nargs="*", type=float, default=DEFAULT_RATIOS, help="initial base ratios"
    )
    parser.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    parser.add_argument("--query-limit", type=int, default=200)
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--force-push", action="store_true")
    parser.add_argument("--skip-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = CALC_ROOT.parent / "out" / "incremental_insert_query_sweep" / args.run_tag
    prepared_root = run_dir / "prepared"
    run_dir.mkdir(parents=True, exist_ok=True)
    adb_shell(
        f"mkdir -p {QS_DEVICE_BENCH_DIR} {DEVICE_DATA_DIR} {DEVICE_RESULTS_DIR}",
        check=True,
        capture_output=False,
    )
    push_bench_binaries()

    full_csv = run_dir / "query_sweep_full_results.csv"
    inc_csv = run_dir / "query_sweep_incremental_results.csv"
    full_done = {} if args.no_resume else existing_keys(full_csv, ["dataset", "actual_cand"])
    inc_done = {} if args.no_resume else existing_keys(inc_csv, ["dataset", "split", "actual_cand"])
    full_rows: List[Dict[str, str]] = list(full_done.values())
    incremental_rows: List[Dict[str, str]] = list(inc_done.values())
    manifests: List[Dict[str, object]] = []

    for dataset in args.datasets:
        spec = DATASETS[dataset]
        query_points = DEFAULT_QUERY_SWEEPS[dataset]
        files = dataset_files(spec)
        base = read_fvecs_memmap(files["base"])
        dim, bits, sq_nbase, n_clusters, full_mins, full_maxs = read_sq_header_minmax(files["sq"])
        if dim != base.shape[1] or sq_nbase != base.shape[0]:
            raise RuntimeError(f"{dataset}: SQ/base mismatch sq=({sq_nbase},{dim}) base={base.shape}")
        labels = load_labels(files, dim, sq_nbase, n_clusters)
        query_limit = min(int(args.query_limit), int(spec["query_limit"]))

        log(f"{dataset}: preparing insert ratios {args.ratios}")
        prepared_by_split: Dict[str, Dict[str, object]] = {}
        for ratio in args.ratios:
            if ratio <= 0.0 or ratio >= 1.0:
                raise ValueError(f"ratio must be in (0,1): {ratio}")
            split_name = f"p{int(round(ratio * 100))}"
            prefix_n = int(base.shape[0] * ratio)
            prepared = build_prefix_sq_and_assignment(
                dataset=dataset,
                base=base,
                labels=labels,
                full_mins=full_mins,
                full_maxs=full_maxs,
                bits=bits,
                prefix_n=prefix_n,
                output_dir=prepared_root / dataset / split_name,
                force=args.force_prepare,
            )
            prepared_by_split[split_name] = prepared
            manifest = dict(prepared["manifest"])
            manifest["initial_ratio"] = ratio
            manifests.append(manifest)

        if args.skip_run:
            continue

        common_device_files = push_common_dataset_files(dataset, files, spec, args.force_push)
        full_by_actual: Dict[int, Dict[str, str]] = {
            int(row["actual_cand"]): row
            for row in full_rows
            if row.get("dataset") == dataset and row.get("status") == "ok"
        }
        for actual_cand in query_points:
            if (dataset, str(actual_cand)) in full_done:
                log(f"skip full done: {dataset} actual_cand={actual_cand}")
                continue
            sweep_spec = make_sweep_spec(spec, actual_cand)
            row = run_full_point(
                dataset, actual_cand, sweep_spec, common_device_files, run_dir, query_limit
            )
            full_rows.append(row)
            if row.get("status") == "ok":
                full_by_actual[actual_cand] = row
            append_or_replace_csv(full_csv, [row], ["dataset", "actual_cand"])
            log(
                f"{dataset}/full/ac{actual_cand}: status={row.get('status')} "
                f"R@10={row.get('recall_at_10')} R@1={row.get('recall_at_1')} QPS={row.get('qps')}"
            )

        for split_name, prepared in prepared_by_split.items():
            device_files = push_split_files(
                spec, split_name, prepared, common_device_files, args.force_push
            )
            manifest = dict(prepared["manifest"])
            for actual_cand in query_points:
                if (dataset, split_name, str(actual_cand)) in inc_done:
                    log(f"skip incremental done: {dataset}/{split_name} actual_cand={actual_cand}")
                    continue
                sweep_spec = make_sweep_spec(spec, actual_cand)
                row = run_incremental_point(
                    dataset, split_name, actual_cand, sweep_spec, device_files, run_dir, query_limit
                )
                full = full_by_actual.get(actual_cand, {})
                enrich_incremental_row(row, full, manifest)
                incremental_rows.append(row)
                append_or_replace_csv(inc_csv, [row], ["dataset", "split", "actual_cand"])
                log(
                    f"{dataset}/{split_name}/ac{actual_cand}: status={row.get('status')} "
                    f"after R@10={row.get('recall_after')} full R@10={row.get('full_recall_at_10')} "
                    f"after R@1={row.get('recall1_after')} QPS={row.get('after_qps')}"
                )

        (run_dir / "prepare_manifest_all.json").write_text(
            json.dumps(manifests, indent=2), encoding="utf-8"
        )

    log(f"wrote query sweep results to {run_dir}")


if __name__ == "__main__":
    main()
