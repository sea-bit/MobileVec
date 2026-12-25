#!/usr/bin/env python3

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CALC_ROOT = SCRIPT_DIR.parent
BASELINE_ROOT = CALC_ROOT.parent / "baseline"
DEFAULT_RUN_TAG = "all_datasets"
DEVICE_BENCH_DIR = "/data/local/tmp/calculator_bench"
DEVICE_DATA_DIR = "/data/local/tmp/calculator_data"
DEVICE_RESULTS_DIR = "/data/local/tmp/calculator_results"

sys.path.insert(0, str(SCRIPT_DIR))
from calculator_candidate_tools import read_candidates, read_fvecs_memmap, read_ivecs


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def write_fvecs(path: Path, data: np.ndarray) -> None:
    data = np.asarray(data, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for row in data:
            np.asarray([data.shape[1]], dtype=np.int32).tofile(handle)
            np.asarray(row, dtype=np.float32).tofile(handle)


def write_delete_ids(path: Path, ids: Sequence[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for vid in ids:
            handle.write(f"{int(vid)}\n")


def unique_sorted_ints(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.int32).reshape(-1)
    if values.size == 0:
        return values
    return np.unique(values)


def pick_safe_ids(
    labels: np.ndarray, candidate_clusters: np.ndarray, gt_ids: np.ndarray, count: int
) -> np.ndarray:
    if count <= 0:
        return np.empty((0,), dtype=np.int32)

    labels = np.asarray(labels, dtype=np.int32).reshape(-1)
    gt_ids = unique_sorted_ints(gt_ids)
    blocked_clusters = np.zeros(int(labels.max()) + 1, dtype=bool)
    blocked_clusters[unique_sorted_ints(candidate_clusters)] = True

    safe_mask = ~blocked_clusters[labels]
    if gt_ids.size > 0:
        safe_mask[gt_ids] = False

    safe_ids = np.nonzero(safe_mask)[0].astype(np.int32)
    if safe_ids.size < count:
        raise RuntimeError(f"not enough safe ids: need {count}, have {safe_ids.size}")

    order = np.lexsort((safe_ids, labels[safe_ids]))
    safe_ids = safe_ids[order]
    if safe_ids.size > count * 8:
        sample_idx = np.linspace(0, safe_ids.size - 1, num=count * 8, dtype=np.int64)
        safe_ids = unique_sorted_ints(safe_ids[sample_idx])
        order = np.lexsort((safe_ids, labels[safe_ids]))
        safe_ids = safe_ids[order]

    if safe_ids.size < count:
        raise RuntimeError(f"safe id pool shrank unexpectedly: need {count}, have {safe_ids.size}")

    pick_idx = np.linspace(0, safe_ids.size - 1, num=count, dtype=np.int64)
    return safe_ids[pick_idx]


def adb_run(
    args: Sequence[str], *, check: bool = True, capture_output: bool = False, text: bool = True
):
    proc = subprocess.run(
        list(args),
        check=False,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.STDOUT if capture_output else None,
        text=text,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(args)}\n{proc.stdout if capture_output else ''}")
    return proc


def adb_shell(cmd: str, *, check: bool = True, capture_output: bool = False):
    return adb_run(["adb", "shell", cmd], check=check, capture_output=capture_output)


def adb_push(src: Path, dst: str) -> None:
    adb_run(["adb", "push", str(src), dst], check=True, capture_output=False)


def adb_pull(src: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    adb_run(["adb", "pull", src, str(dst)], check=True, capture_output=False)


def build_shell_command(env: Dict[str, str], binary: str) -> str:
    path_exports = []
    normal_exports = []
    for key, value in env.items():
        if key == "LD_LIBRARY_PATH":
            path_exports.append(f"export {key}={value}:$LD_LIBRARY_PATH")
        elif key in ("DSP_LIBRARY_PATH", "ADSP_LIBRARY_PATH"):
            path_exports.append(f"export {key}={value}")
        else:
            normal_exports.append(f"export {key}='{value}'")
    exports = "; ".join(path_exports + normal_exports)
    return f"{exports}; {binary} -d 3 -U 1 -q 1"


DATASETS = {
    "gist_cap800": {
        "short": "gist",
        "generated_dir": CALC_ROOT / "generated" / "gist_cap800",
        "base_file": BASELINE_ROOT / "data" / "gist" / "gist_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "gist" / "gist_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "gist" / "gist_groundtruth.ivecs",
        "device_dir": "gist_cap800",
        "actual_cand": 500,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 200000,
        "rerank_candidates": 200000,
        "count": 32,
    },
    "word2vec_plain": {
        "short": "word2vec",
        "generated_dir": CALC_ROOT / "generated" / "word2vec",
        "base_file": BASELINE_ROOT / "data" / "word2vec" / "word2vec_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "word2vec" / "word2vec_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "word2vec" / "word2vec_groundtruth.ivecs",
        "device_dir": "word2vec_plain",
        "actual_cand": 500,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 200000,
        "rerank_candidates": 200000,
        "count": 32,
    },
    "ukbench": {
        "short": "ukbench",
        "generated_dir": CALC_ROOT / "generated" / "ukbench",
        "base_file": BASELINE_ROOT / "data" / "ukbench" / "ukbench_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "ukbench" / "ukbench_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "ukbench" / "ukbench_groundtruth.ivecs",
        "device_dir": "ukbench",
        "actual_cand": 300,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 200000,
        "rerank_candidates": 200000,
        "count": 32,
    },
    "msong": {
        "short": "msong",
        "generated_dir": CALC_ROOT / "generated" / "msong",
        "base_file": BASELINE_ROOT / "data" / "msong" / "msong_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "msong" / "msong_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "msong" / "msong_groundtruth.ivecs",
        "device_dir": "msong",
        "actual_cand": 500,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 200000,
        "rerank_candidates": 200000,
        "count": 32,
    },
}


def local_file_for_dataset(generated_dir: Path, filename: str) -> Path:
    path = generated_dir / filename
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def prepare_dataset(dataset: str, run_dir: Path, count: int) -> Dict[str, object]:
    spec = DATASETS[dataset]
    generated_dir = spec["generated_dir"]
    metadata_path = generated_dir / f"{spec['short']}_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    query_limit = min(int(spec["query_limit"]), int(metadata["nquery"]))

    candidate_path = Path(metadata["files"]["candidate_clusters"])
    assign_path = Path(metadata["files"]["assignments"])
    query_path = Path(metadata["query_file"])
    base_path = Path(spec["base_file"])
    gt_path = Path(spec["gt_file"])
    vec_to_cluster_path = generated_dir / f"{spec['short']}_vec_to_cluster.int32"

    labels = np.memmap(vec_to_cluster_path, dtype=np.int32, mode="r")
    candidates = read_candidates(candidate_path, query_count=query_limit)
    gts = read_ivecs(gt_path)[:query_limit]
    gt_ids = unique_sorted_ints(gts)
    candidate_clusters = unique_sorted_ints(candidates[:query_limit])
    safe_ids = pick_safe_ids(labels, candidate_clusters, gt_ids, count * 2)
    insert_ids = safe_ids[:count]
    delete_ids = safe_ids[count : 2 * count]

    base = read_fvecs_memmap(base_path)
    insert_vectors = np.ascontiguousarray(base[insert_ids], dtype=np.float32)

    workload_dir = run_dir / dataset
    insert_path = workload_dir / "insert.fvecs"
    delete_path = workload_dir / "delete_ids.txt"
    write_fvecs(insert_path, insert_vectors)
    write_delete_ids(delete_path, delete_ids)

    selection = {
        "dataset": dataset,
        "short": spec["short"],
        "query_limit": query_limit,
        "insert_count": int(count),
        "delete_count": int(count),
        "actual_cand": int(spec["actual_cand"]),
        "batch_size": int(spec["batch_size"]),
        "max_candidates_per_query": int(spec["max_candidates_per_query"]),
        "rerank_candidates": int(spec["rerank_candidates"]),
        "insert_ids": [int(x) for x in insert_ids.tolist()],
        "delete_ids": [int(x) for x in delete_ids.tolist()],
        "candidate_clusters": [int(x) for x in candidate_clusters.tolist()[:64]],
        "safe_pool_size": int(labels.size - gt_ids.size),
    }
    (workload_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return {
        "spec": spec,
        "metadata": metadata,
        "query_limit": query_limit,
        "candidate_path": candidate_path,
        "assign_path": assign_path,
        "query_path": query_path,
        "base_path": base_path,
        "gt_path": gt_path,
        "insert_path": insert_path,
        "delete_path": delete_path,
        "insert_ids": insert_ids,
        "delete_ids": delete_ids,
        "selection": selection,
    }


def ensure_device_layout() -> None:
    adb_shell(
        f"mkdir -p {DEVICE_BENCH_DIR} {DEVICE_DATA_DIR} {DEVICE_RESULTS_DIR}",
        check=True,
        capture_output=False,
    )


def push_static_binaries() -> None:
    adb_push(
        CALC_ROOT.parent / "build/android" / "ship" / "calculator", f"{DEVICE_BENCH_DIR}/calculator"
    )
    adb_push(
        CALC_ROOT.parent / "build/android" / "ship" / "libcalculator.so",
        f"{DEVICE_BENCH_DIR}/libcalculator.so",
    )
    adb_push(
        CALC_ROOT.parent / "build/dsp" / "ship" / "libcalculator_skel.so",
        f"{DEVICE_BENCH_DIR}/libcalculator_skel.so",
    )


def push_dataset_files(dataset: str, prepared: Dict[str, object]) -> Dict[str, str]:
    spec = prepared["spec"]
    generated_dir = spec["generated_dir"]
    device_dir = f"{DEVICE_DATA_DIR}/{spec['device_dir']}"
    adb_shell(f"mkdir -p {device_dir}", check=True, capture_output=False)

    metadata = prepared["metadata"]
    local_files = {
        "sq": Path(metadata["files"]["cluster_sq"]),
        "cand": Path(metadata["files"]["candidate_clusters"]),
        "query": prepared["query_path"],
        "assign": prepared["assign_path"],
        "gt": prepared["gt_path"],
        "base": prepared["base_path"],
        "insert": prepared["insert_path"],
        "delete": prepared["delete_path"],
    }
    device_files = {
        "sq": f"{device_dir}/{Path(metadata['files']['cluster_sq']).name}",
        "cand": f"{device_dir}/{Path(metadata['files']['candidate_clusters']).name}",
        "query": f"{device_dir}/{prepared['query_path'].name}",
        "assign": f"{device_dir}/{prepared['assign_path'].name}",
        "gt": f"{device_dir}/{prepared['gt_path'].name}",
        "base": f"{DEVICE_DATA_DIR}/{prepared['base_path'].name}",
        "insert": f"{device_dir}/update_insert.fvecs",
        "delete": f"{device_dir}/update_delete_ids.txt",
    }

    for key in ("sq", "cand", "query", "assign", "gt", "base", "insert", "delete"):
        log(f"pushing {dataset} {key}: {local_files[key]} -> {device_files[key]}")
        adb_push(local_files[key], device_files[key])

    return device_files


def run_dynamic_update(
    dataset: str,
    prepared: Dict[str, object],
    device_files: Dict[str, str],
    update_mode: str,
    search_mode: str,
    exact_rerank: bool,
    run_dir: Path,
) -> Dict[str, str]:
    spec = prepared["spec"]
    csv_fields = None
    env = {
        "LD_LIBRARY_PATH": DEVICE_BENCH_DIR,
        "DSP_LIBRARY_PATH": DEVICE_BENCH_DIR,
        "ADSP_LIBRARY_PATH": DEVICE_BENCH_DIR,
        "CALC_UPDATE_EXP": "1",
        "CALC_UPDATE_SEARCH_MODE": search_mode,
        "CALC_UPDATE_MODE": update_mode,
        "CALC_UPDATE_DELETE_FILE": device_files["delete"],
        "CALC_UPDATE_INSERT_FILE": device_files["insert"],
        "CALC_UPDATE_FORCE_MERGE": "1",
        "CALC_EXP_CLUSTER_SQ_FILE": device_files["sq"],
        "CALC_EXP_CANDIDATE_FILE": device_files["cand"],
        "CALC_EXP_QUERY_FILE": device_files["query"],
        "CALC_EXP_ASSIGN_FILE": device_files["assign"],
        "CALC_EXP_GT_FILE": device_files["gt"],
        "CALC_EXP_BASE_FILE": device_files["base"],
        "CALC_EXP_QUERY_LIMIT": str(prepared["query_limit"]),
        "CALC_EXP_BATCH_SIZE": str(spec["batch_size"]),
        "CALC_EXP_ACTUAL_CAND": str(spec["actual_cand"]),
        "CALC_EXP_RERANK_CANDIDATES": str(spec["rerank_candidates"]),
        "CALC_EXP_MAX_CANDIDATES_PER_QUERY": str(spec["max_candidates_per_query"]),
    }
    if exact_rerank:
        env["CALC_EXP_EXACT_RERANK"] = "1"
    else:
        env["CALC_EXP_EXACT_RERANK"] = "0"

    shell_cmd = build_shell_command(env, f"{DEVICE_BENCH_DIR}/calculator")
    log(f"running {dataset} with mode={search_mode} exact_rerank={exact_rerank}")
    start = time.time()
    proc = adb_shell(shell_cmd, check=False, capture_output=True)
    elapsed = time.time() - start
    if proc.returncode != 0:
        raise RuntimeError(
            f"device run failed for {dataset}\nreturncode={proc.returncode}\nstdout:\n{proc.stdout}"
        )

    local_csv = run_dir / f"{dataset}_dynamic_update_results.csv"
    local_manifest = run_dir / f"{dataset}_dynamic_update_manifest.txt"
    adb_pull(f"{DEVICE_RESULTS_DIR}/dynamic_update_results.csv", local_csv)
    adb_pull(f"{DEVICE_RESULTS_DIR}/dynamic_update_manifest.txt", local_manifest)

    with local_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        row = next(reader)

    row.update(
        {
            "dataset": dataset,
            "search_mode": search_mode,
            "exact_rerank": str(int(exact_rerank)),
            "query_limit": str(prepared["query_limit"]),
            "actual_cand": str(spec["actual_cand"]),
            "batch_size": str(spec["batch_size"]),
            "max_candidates_per_query": str(spec["max_candidates_per_query"]),
            "rerank_candidates": str(spec["rerank_candidates"]),
            "insert_count_requested": str(len(prepared["insert_ids"])),
            "delete_count_requested": str(len(prepared["delete_ids"])),
            "insert_ids": " ".join(str(int(x)) for x in prepared["insert_ids"].tolist()),
            "delete_ids": " ".join(str(int(x)) for x in prepared["delete_ids"].tolist()),
            "elapsed_wall_s": f"{elapsed:.3f}",
        }
    )
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run dynamic update experiments across calculator datasets."
    )
    parser.add_argument(
        "--datasets", nargs="*", default=list(DATASETS.keys()), choices=list(DATASETS.keys())
    )
    parser.add_argument("--count", type=int, default=32, help="insert/delete count per workload")
    parser.add_argument(
        "--search-mode",
        default="cpu_only",
        choices=["cpu_only", "dsp_diff_only", "no_double_buffer", "double_buffer"],
    )
    parser.add_argument("--exact-rerank", action="store_true", default=True)
    parser.add_argument("--no-exact-rerank", action="store_false", dest="exact_rerank")
    parser.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    parser.add_argument("--skip-push", action="store_true")
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["insert", "delete", "mixed"],
        choices=["insert", "delete", "mixed"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = CALC_ROOT.parent / "out" / "dynamic_update" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    workload_root = run_dir / "workloads"
    workload_root.mkdir(parents=True, exist_ok=True)

    ensure_device_layout()
    push_static_binaries()

    combined_rows: List[Dict[str, str]] = []
    selections: List[Dict[str, object]] = []

    for dataset in args.datasets:
        prepared = prepare_dataset(dataset, workload_root, args.count)
        selections.append(prepared["selection"])
        device_files = (
            push_dataset_files(dataset, prepared)
            if not args.skip_push
            else {
                "sq": "",
                "cand": "",
                "query": "",
                "assign": "",
                "gt": "",
                "base": "",
                "insert": "",
                "delete": "",
            }
        )
        for mode in args.modes:
            if mode == "insert":
                prepared_run = dict(prepared)
                prepared_run["delete_ids"] = np.empty((0,), dtype=np.int32)
            elif mode == "delete":
                prepared_run = dict(prepared)
                prepared_run["insert_ids"] = np.empty((0,), dtype=np.int32)
            else:
                prepared_run = dict(prepared)

            row = run_dynamic_update(
                dataset,
                prepared_run,
                device_files,
                mode,
                args.search_mode,
                args.exact_rerank,
                run_dir,
            )
            row["mode"] = mode
            combined_rows.append(row)
            log(
                f"done {dataset}/{mode}: "
                f"recall_before={row['recall_before']} recall_after={row['recall_after']} "
                f"merge_ms={row['merge_ms']} persistent_delta={row['persistent_size_delta_bytes']}"
            )

    combined_csv = run_dir / "dynamic_update_results_all.csv"
    if combined_rows:
        fieldnames = list(combined_rows[0].keys())
        with combined_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(combined_rows)

    manifest_path = run_dir / "dynamic_update_manifest_all.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_tag": args.run_tag,
                "datasets": args.datasets,
                "count": args.count,
                "search_mode": args.search_mode,
                "exact_rerank": args.exact_rerank,
                "modes": args.modes,
                "selections": selections,
                "result_csv": str(combined_csv),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"wrote combined CSV: {combined_csv}")
    log(f"wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
