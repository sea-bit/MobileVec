#!/usr/bin/env python3

import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CALC_ROOT = SCRIPT_DIR.parent
BASELINE_ROOT = CALC_ROOT.parent / "baseline"
DEVICE_BENCH_DIR = "/data/local/tmp/calculator_bench"
DEVICE_DATA_DIR = "/data/local/tmp/calculator_data"
DEVICE_RESULTS_DIR = "/data/local/tmp/calculator_results"
DEFAULT_RUN_TAG = "all_datasets"

FULL_RESULT_FIELDS = [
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

DATASETS: Dict[str, Dict[str, object]] = {
    "sift": {
        "display": "SIFT",
        "short": "sift",
        "base_file": BASELINE_ROOT / "data" / "sift" / "sift_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "sift" / "sift_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "sift" / "sift_groundtruth.ivecs",
        "full_sq": CALC_ROOT / "data" / "cluster_sq_codes_8bit_with_meta_10000.fvecs",
        "full_assign": CALC_ROOT / "data" / "balanced_cluster_labels_new.ivecs",
        "full_candidate": CALC_ROOT / "data" / "balanced_pq_hnsw_topk_results_faiss_top1500.txt",
        "label_file": None,
        "device_dir": "sift_incremental",
        "actual_cand": 1500,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 200000,
        "rerank_candidates": 200000,
    },
    "gist_cap800": {
        "display": "GIST",
        "short": "gist",
        "base_file": BASELINE_ROOT / "data" / "gist" / "gist_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "gist" / "gist_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "gist" / "gist_groundtruth.ivecs",
        "generated_dir": CALC_ROOT / "generated" / "gist_cap800",
        "metadata_name": "gist_metadata.json",
        "label_file": CALC_ROOT / "generated" / "gist_cap800" / "gist_vec_to_cluster.int32",
        "device_dir": "gist_cap800_incremental",
        "actual_cand": 500,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 200000,
        "rerank_candidates": 200000,
    },
    "word2vec_plain": {
        "display": "Word2Vec",
        "short": "word2vec",
        "base_file": BASELINE_ROOT / "data" / "word2vec" / "word2vec_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "word2vec" / "word2vec_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "word2vec" / "word2vec_groundtruth.ivecs",
        "generated_dir": CALC_ROOT / "generated" / "word2vec",
        "metadata_name": "word2vec_metadata.json",
        "label_file": CALC_ROOT / "generated" / "word2vec" / "word2vec_vec_to_cluster.int32",
        "device_dir": "word2vec_plain_incremental",
        "actual_cand": 500,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 200000,
        "rerank_candidates": 200000,
    },
    "ukbench": {
        "display": "UKBench",
        "short": "ukbench",
        "base_file": BASELINE_ROOT / "data" / "ukbench" / "ukbench_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "ukbench" / "ukbench_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "ukbench" / "ukbench_groundtruth.ivecs",
        "generated_dir": CALC_ROOT / "generated" / "ukbench",
        "metadata_name": "ukbench_metadata.json",
        "label_file": CALC_ROOT / "generated" / "ukbench" / "ukbench_vec_to_cluster.int32",
        "device_dir": "ukbench_incremental",
        "actual_cand": 300,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 25000,
        "rerank_candidates": 25000,
    },
    "msong": {
        "display": "MSong",
        "short": "msong",
        "base_file": BASELINE_ROOT / "data" / "msong" / "msong_base.fvecs",
        "query_file": BASELINE_ROOT / "data" / "msong" / "msong_query.fvecs",
        "gt_file": BASELINE_ROOT / "data" / "msong" / "msong_groundtruth.ivecs",
        "generated_dir": CALC_ROOT / "generated" / "msong",
        "metadata_name": "msong_metadata.json",
        "label_file": CALC_ROOT / "generated" / "msong" / "msong_vec_to_cluster.int32",
        "device_dir": "msong_incremental",
        "actual_cand": 500,
        "batch_size": 1,
        "query_limit": 200,
        "max_candidates_per_query": 25000,
        "rerank_candidates": 25000,
    },
}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def adb_run(
    args: Sequence[str], *, check: bool = True, capture_output: bool = False
) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        list(args),
        check=False,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.STDOUT if capture_output else None,
        text=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(args)}\n{proc.stdout or ''}")
    return proc


def adb_shell(
    cmd: str, *, check: bool = True, capture_output: bool = False
) -> subprocess.CompletedProcess:
    return adb_run(["adb", "shell", cmd], check=check, capture_output=capture_output)


def adb_push(src: Path, dst: str) -> None:
    adb_run(["adb", "push", str(src), dst], check=True, capture_output=True)


def adb_pull(src: str, dst: Path, *, check: bool = True) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    adb_run(["adb", "pull", src, str(dst)], check=check, capture_output=True)


def device_file_size(path: str) -> Optional[int]:
    proc = adb_shell(f"stat -c %s {path}", check=False, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    text = proc.stdout.strip().replace("\r", "")
    try:
        return int(text.splitlines()[-1])
    except ValueError:
        return None


def ensure_device_file(local: Path, remote: str, *, force: bool = False) -> None:
    local_size = local.stat().st_size
    remote_size = None if force else device_file_size(remote)
    if remote_size == local_size:
        log(f"device file exists: {remote}")
        return
    log(f"pushing {local} -> {remote}")
    adb_push(local, remote)


def read_fvecs_memmap(path: Path) -> np.ndarray:
    ints = np.memmap(path, dtype=np.int32, mode="r")
    if ints.size == 0:
        raise ValueError(f"empty fvecs file: {path}")
    dim = int(ints[0])
    row_width = dim + 1
    if ints.size % row_width != 0:
        raise ValueError(f"invalid fvecs layout: {path}")
    rows = ints.reshape(-1, row_width)
    sample = rows[: min(len(rows), 4096), 0]
    if not np.all(sample == dim):
        raise ValueError(f"inconsistent fvecs dimensions: {path}")
    return rows[:, 1:].view(np.float32).reshape(-1, dim)


def read_sq_header_minmax(path: Path) -> Tuple[int, int, int, int, np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        header = np.fromfile(handle, dtype=np.int32, count=4)
        if header.size != 4:
            raise ValueError(f"invalid SQ header: {path}")
        dim, bits, nbase, n_clusters = [int(x) for x in header]
        mins = np.empty((n_clusters, dim), dtype=np.float32)
        maxs = np.empty((n_clusters, dim), dtype=np.float32)
        for cid in range(n_clusters):
            mins[cid] = np.fromfile(handle, dtype=np.float32, count=dim)
            maxs[cid] = np.fromfile(handle, dtype=np.float32, count=dim)
    return dim, bits, nbase, n_clusters, mins, maxs


def labels_from_sq(path: Path, dim: int, nbase: int, n_clusters: int) -> np.memmap:
    labels_offset = 4 * 4 + 2 * n_clusters * dim * 4
    return np.memmap(path, dtype=np.int32, mode="r", offset=labels_offset, shape=(nbase,))


def write_fvecs_slice(
    path: Path, base: np.ndarray, start: int, end: int, chunk_rows: int = 8192
) -> None:
    dim = base.shape[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = np.array([dim], dtype=np.int32).view(np.uint8)
    with path.open("wb") as handle:
        for chunk_start in range(start, end, chunk_rows):
            chunk_end = min(chunk_start + chunk_rows, end)
            data = np.ascontiguousarray(base[chunk_start:chunk_end], dtype=np.float32)
            out = np.empty((chunk_end - chunk_start, 4 + dim * 4), dtype=np.uint8)
            out[:, :4] = header_bytes
            out[:, 4:] = data.view(np.uint8).reshape(chunk_end - chunk_start, dim * 4)
            handle.write(out.tobytes(order="C"))


def build_prefix_sq_and_assignment(
    dataset: str,
    base: np.ndarray,
    labels: np.ndarray,
    full_mins: np.ndarray,
    full_maxs: np.ndarray,
    bits: int,
    prefix_n: int,
    output_dir: Path,
    force: bool,
) -> Dict[str, object]:
    dim = base.shape[1]
    n_clusters = full_mins.shape[0]
    split_name = output_dir.name
    sq_path = output_dir / f"{dataset}_{split_name}_cluster_sq.fvecs"
    assign_path = output_dir / f"{dataset}_{split_name}_assignments.ivecs"
    insert_path = output_dir / f"{dataset}_{split_name}_insert.fvecs"
    insert_label_path = output_dir / f"{dataset}_{split_name}_insert_labels.int32"
    manifest_path = output_dir / "prepare_manifest.json"

    if (
        not force
        and sq_path.exists()
        and assign_path.exists()
        and insert_path.exists()
        and insert_label_path.exists()
        and manifest_path.exists()
    ):
        return {
            "sq_path": sq_path,
            "assign_path": assign_path,
            "insert_path": insert_path,
            "insert_label_path": insert_label_path,
            "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
        }

    if output_dir.exists() and force:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix_labels = np.asarray(labels[:prefix_n], dtype=np.int32)
    counts = np.bincount(prefix_labels, minlength=n_clusters).astype(np.int32)
    order = np.argsort(prefix_labels, kind="stable")
    mins = np.array(full_mins, dtype=np.float32, copy=True)
    maxs = np.array(full_maxs, dtype=np.float32, copy=True)
    codes_raw_path = output_dir / f"{dataset}_{split_name}_codes.uint8"
    codes = np.memmap(codes_raw_path, dtype=np.uint8, mode="w+", shape=(prefix_n, dim))

    offset = 0
    log(f"{dataset}/{split_name}: encoding prefix SQ for {prefix_n} vectors")
    with assign_path.open("wb") as assign_handle:
        for cid in range(n_clusters):
            count = int(counts[cid])
            np.array([count], dtype=np.int32).tofile(assign_handle)
            if count == 0:
                continue

            ids = np.asarray(order[offset : offset + count], dtype=np.int32)
            ids.tofile(assign_handle)
            offset += count

            vecs = np.ascontiguousarray(base[ids], dtype=np.float32)
            cmin = vecs.min(axis=0)
            cmax = vecs.max(axis=0)
            span = cmax - cmin
            span[span < 1e-6] = 1e-6
            mins[cid] = cmin
            maxs[cid] = cmin + span
            normalized = (vecs - cmin) / span
            np.clip(normalized, 0.0, 1.0, out=normalized)
            codes[ids] = np.rint(normalized * 255.0).astype(np.uint8)

            if cid % 1000 == 0 or cid + 1 == n_clusters:
                log(f"{dataset}/{split_name}: encoded cluster {cid + 1}/{n_clusters}")

    codes.flush()

    log(f"{dataset}/{split_name}: writing SQ file")
    with sq_path.open("wb") as sq_handle:
        np.array([dim, bits, prefix_n, n_clusters], dtype=np.int32).tofile(sq_handle)
        for cid in range(n_clusters):
            mins[cid].tofile(sq_handle)
            maxs[cid].tofile(sq_handle)
        prefix_labels.tofile(sq_handle)
        with codes_raw_path.open("rb") as src:
            shutil.copyfileobj(src, sq_handle, length=16 * 1024 * 1024)
    codes_raw_path.unlink()

    log(f"{dataset}/{split_name}: writing insert suffix fvecs and labels")
    write_fvecs_slice(insert_path, base, prefix_n, base.shape[0])
    np.asarray(labels[prefix_n : base.shape[0]], dtype=np.int32).tofile(insert_label_path)

    empty_clusters = int(np.sum(counts == 0))
    manifest = {
        "dataset": dataset,
        "split": split_name,
        "full_nbase": int(base.shape[0]),
        "prefix_n": int(prefix_n),
        "insert_count": int(base.shape[0] - prefix_n),
        "dim": int(dim),
        "bits": int(bits),
        "num_clusters": int(n_clusters),
        "empty_clusters": empty_clusters,
        "cluster_size_min": int(counts.min()) if counts.size else 0,
        "cluster_size_max": int(counts.max()) if counts.size else 0,
        "cluster_size_avg": float(counts.mean()) if counts.size else 0.0,
        "sq_path": str(sq_path),
        "assign_path": str(assign_path),
        "insert_path": str(insert_path),
        "insert_label_path": str(insert_label_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "sq_path": sq_path,
        "assign_path": assign_path,
        "insert_path": insert_path,
        "insert_label_path": insert_label_path,
        "manifest": manifest,
    }


def dataset_files(spec: Dict[str, object]) -> Dict[str, Path]:
    if "generated_dir" in spec:
        metadata_path = Path(spec["generated_dir"]) / str(spec["metadata_name"])
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return {
            "sq": Path(metadata["files"]["cluster_sq"]),
            "assign": Path(metadata["files"]["assignments"]),
            "candidate": Path(metadata["files"]["candidate_clusters"]),
            "query": Path(spec["query_file"]),
            "gt": Path(spec["gt_file"]),
            "base": Path(spec["base_file"]),
            "label": Path(spec["label_file"]),
        }
    return {
        "sq": Path(spec["full_sq"]),
        "assign": Path(spec["full_assign"]),
        "candidate": Path(spec["full_candidate"]),
        "query": Path(spec["query_file"]),
        "gt": Path(spec["gt_file"]),
        "base": Path(spec["base_file"]),
        "label": None,
    }


def load_labels(files: Dict[str, Path], dim: int, nbase: int, n_clusters: int) -> np.ndarray:
    label_path = files.get("label")
    if label_path is not None and label_path.exists():
        labels = np.memmap(label_path, dtype=np.int32, mode="r")
        if labels.shape[0] != nbase:
            raise ValueError(
                f"label count mismatch: {label_path} has {labels.shape[0]}, expected {nbase}"
            )
        return labels
    return labels_from_sq(files["sq"], dim, nbase, n_clusters)


def build_shell_command(env: Dict[str, str], binary: str) -> str:
    exports = []
    for key, value in env.items():
        if key == "LD_LIBRARY_PATH":
            exports.append(f"export {key}={value}:$LD_LIBRARY_PATH")
        elif key in ("DSP_LIBRARY_PATH", "ADSP_LIBRARY_PATH"):
            exports.append(f"export {key}={value}")
        else:
            exports.append(f"export {key}='{value}'")
    return "; ".join(exports) + f"; {binary} -d 3 -U 1 -q 1"


def base_env(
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
        "LD_LIBRARY_PATH": DEVICE_BENCH_DIR,
        "DSP_LIBRARY_PATH": DEVICE_BENCH_DIR,
        "ADSP_LIBRARY_PATH": DEVICE_BENCH_DIR,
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


def run_full_baseline(
    dataset: str,
    spec: Dict[str, object],
    device_files: Dict[str, str],
    run_dir: Path,
    query_limit: int,
) -> Dict[str, str]:
    env = base_env(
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
    shell_cmd = build_shell_command(env, f"{DEVICE_BENCH_DIR}/calculator")
    log(f"running full baseline: {dataset}")
    start = time.time()
    proc = adb_shell(shell_cmd, check=False, capture_output=True)
    elapsed = time.time() - start
    stdout_path = run_dir / "logs" / f"{dataset}_full_stdout.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")

    result_line = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("EXPERIMENT_RESULT,"):
            result_line = line
    if proc.returncode != 0 or result_line is None:
        return {
            "dataset": dataset,
            "status": "failed",
            "error": f"full baseline failed returncode={proc.returncode}; see {stdout_path}",
            "elapsed_wall_s": f"{elapsed:.3f}",
        }

    values = result_line.split(",")[1:]
    row = {"dataset": dataset, "status": "ok", "elapsed_wall_s": f"{elapsed:.3f}"}
    row.update(dict(zip(FULL_RESULT_FIELDS, values)))
    adb_pull(
        f"{DEVICE_RESULTS_DIR}/heterogeneous_ablation_results.csv",
        run_dir / "raw" / f"{dataset}_full_results.csv",
        check=False,
    )
    return row


def run_incremental_split(
    dataset: str,
    spec: Dict[str, object],
    split_name: str,
    device_files: Dict[str, str],
    run_dir: Path,
    query_limit: int,
) -> Dict[str, str]:
    output_prefix = f"{DEVICE_RESULTS_DIR}/incremental_{dataset}_{split_name}"
    env = base_env(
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
    shell_cmd = build_shell_command(env, f"{DEVICE_BENCH_DIR}/calculator")
    log(f"running incremental insert: {dataset}/{split_name}")
    start = time.time()
    proc = adb_shell(shell_cmd, check=False, capture_output=True)
    elapsed = time.time() - start
    stdout_path = run_dir / "logs" / f"{dataset}_{split_name}_incremental_stdout.log"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")

    if proc.returncode != 0:
        return {
            "dataset": dataset,
            "split": split_name,
            "status": "failed",
            "error": f"incremental run failed returncode={proc.returncode}; see {stdout_path}",
            "elapsed_wall_s": f"{elapsed:.3f}",
        }

    local_csv = run_dir / "raw" / f"{dataset}_{split_name}_dynamic_update_results.csv"
    adb_pull(f"{DEVICE_RESULTS_DIR}/dynamic_update_results.csv", local_csv, check=False)
    if not local_csv.exists():
        return {
            "dataset": dataset,
            "split": split_name,
            "status": "failed",
            "error": f"dynamic csv missing; see {stdout_path}",
            "elapsed_wall_s": f"{elapsed:.3f}",
        }
    with local_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {
            "dataset": dataset,
            "split": split_name,
            "status": "failed",
            "error": f"dynamic csv empty; see {local_csv}",
            "elapsed_wall_s": f"{elapsed:.3f}",
        }
    row = dict(rows[0])
    row.update(
        {"dataset": dataset, "split": split_name, "status": "ok", "elapsed_wall_s": f"{elapsed:.3f}"}
    )
    return row


def push_common_dataset_files(
    dataset: str, files: Dict[str, Path], spec: Dict[str, object], force_push: bool
) -> Dict[str, str]:
    device_dir = f"{DEVICE_DATA_DIR}/{spec['device_dir']}/full"
    adb_shell(f"mkdir -p {device_dir} {DEVICE_DATA_DIR}", check=True, capture_output=False)
    device_files = {
        "sq": f"{device_dir}/{files['sq'].name}",
        "candidate": f"{device_dir}/{files['candidate'].name}",
        "query": f"{device_dir}/{files['query'].name}",
        "assign": f"{device_dir}/{files['assign'].name}",
        "gt": f"{device_dir}/{files['gt'].name}",
        "base": f"{DEVICE_DATA_DIR}/{files['base'].name}",
    }
    for key in ("sq", "candidate", "query", "assign", "gt"):
        ensure_device_file(files[key], device_files[key], force=force_push)
    ensure_device_file(files["base"], device_files["base"], force=force_push)
    return device_files


def push_split_files(
    spec: Dict[str, object],
    split_name: str,
    prepared: Dict[str, object],
    common_device_files: Dict[str, str],
    force_push: bool,
) -> Dict[str, str]:
    device_dir = f"{DEVICE_DATA_DIR}/{spec['device_dir']}/{split_name}"
    adb_shell(f"mkdir -p {device_dir}", check=True, capture_output=False)
    device_files = dict(common_device_files)
    device_files.update(
        {
            "sq": f"{device_dir}/{Path(prepared['sq_path']).name}",
            "assign": f"{device_dir}/{Path(prepared['assign_path']).name}",
            "insert": f"{device_dir}/{Path(prepared['insert_path']).name}",
            "insert_label": f"{device_dir}/{Path(prepared['insert_label_path']).name}",
        }
    )
    ensure_device_file(Path(prepared["sq_path"]), device_files["sq"], force=force_push)
    ensure_device_file(Path(prepared["assign_path"]), device_files["assign"], force=force_push)
    ensure_device_file(Path(prepared["insert_path"]), device_files["insert"], force=force_push)
    ensure_device_file(
        Path(prepared["insert_label_path"]), device_files["insert_label"], force=force_push
    )
    return device_files


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def f(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prefix-index + suffix-insert recall comparison experiments."
    )
    parser.add_argument(
        "--datasets", nargs="*", default=list(DATASETS.keys()), choices=list(DATASETS.keys())
    )
    parser.add_argument(
        "--ratios", nargs="*", type=float, default=[0.9, 0.8], help="initial base ratios"
    )
    parser.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    parser.add_argument("--query-limit", type=int, default=200)
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--force-push", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--skip-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = CALC_ROOT.parent / "out" / "incremental_insert_ratio" / args.run_tag
    prepared_root = run_dir / "prepared"
    run_dir.mkdir(parents=True, exist_ok=True)
    adb_shell(
        f"mkdir -p {DEVICE_BENCH_DIR} {DEVICE_DATA_DIR} {DEVICE_RESULTS_DIR}",
        check=True,
        capture_output=False,
    )

    full_rows: Dict[str, Dict[str, str]] = {}
    combined_rows: List[Dict[str, str]] = []
    manifests: List[Dict[str, object]] = []

    for dataset in args.datasets:
        spec = DATASETS[dataset]
        files = dataset_files(spec)
        base = read_fvecs_memmap(files["base"])
        dim, bits, sq_nbase, n_clusters, full_mins, full_maxs = read_sq_header_minmax(files["sq"])
        if dim != base.shape[1] or sq_nbase != base.shape[0]:
            raise RuntimeError(f"{dataset}: SQ/base mismatch sq=({sq_nbase},{dim}) base={base.shape}")
        labels = load_labels(files, dim, sq_nbase, n_clusters)
        query_limit = min(int(args.query_limit), int(spec["query_limit"]))

        log(f"{dataset}: preparing ratios {args.ratios}")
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
        if not args.skip_full:
            full_row = run_full_baseline(dataset, spec, common_device_files, run_dir, query_limit)
            full_rows[dataset] = full_row
            log(
                f"{dataset}: full status={full_row.get('status')} "
                f"R@10={full_row.get('recall_at_10')} R@1={full_row.get('recall_at_1')}"
            )

        for split_name, prepared in prepared_by_split.items():
            device_files = push_split_files(
                spec, split_name, prepared, common_device_files, args.force_push
            )
            row = run_incremental_split(dataset, spec, split_name, device_files, run_dir, query_limit)
            manifest = dict(prepared["manifest"])
            row.update(
                {
                    "initial_ratio": f"{manifest['prefix_n'] / manifest['full_nbase']:.6f}",
                    "insert_ratio": f"{manifest['insert_count'] / manifest['full_nbase']:.6f}",
                    "full_nbase": str(manifest["full_nbase"]),
                    "prefix_n": str(manifest["prefix_n"]),
                    "insert_count_expected": str(manifest["insert_count"]),
                    "actual_cand": str(spec["actual_cand"]),
                    "batch_size": str(spec["batch_size"]),
                    "max_candidates_per_query": str(spec["max_candidates_per_query"]),
                    "rerank_candidates": str(spec["rerank_candidates"]),
                    "query_limit_requested": str(query_limit),
                }
            )
            if (
                dataset in full_rows
                and full_rows[dataset].get("status") == "ok"
                and row.get("status") == "ok"
            ):
                row["full_recall_at_10"] = full_rows[dataset]["recall_at_10"]
                row["full_recall_at_1"] = full_rows[dataset]["recall_at_1"]
                row["recall10_after_minus_full"] = (
                    f"{f(row, 'recall_after') - f(full_rows[dataset], 'recall_at_10'):.6f}"
                )
                row["recall1_after_minus_full"] = (
                    f"{f(row, 'recall1_after') - f(full_rows[dataset], 'recall_at_1'):.6f}"
                )
            combined_rows.append(row)
            log(
                f"{dataset}/{split_name}: status={row.get('status')} "
                f"before={row.get('recall_before')} after={row.get('recall_after')} "
                f"before@1={row.get('recall1_before')} after@1={row.get('recall1_after')}"
            )

        write_csv(run_dir / "full_baseline_results.csv", list(full_rows.values()))
        write_csv(run_dir / "incremental_insert_ratio_results.csv", combined_rows)
        (run_dir / "prepare_manifest_all.json").write_text(
            json.dumps(manifests, indent=2), encoding="utf-8"
        )

    write_csv(run_dir / "full_baseline_results.csv", list(full_rows.values()))
    write_csv(run_dir / "incremental_insert_ratio_results.csv", combined_rows)
    (run_dir / "prepare_manifest_all.json").write_text(
        json.dumps(manifests, indent=2), encoding="utf-8"
    )
    log(f"wrote results to {run_dir}")


if __name__ == "__main__":
    main()
