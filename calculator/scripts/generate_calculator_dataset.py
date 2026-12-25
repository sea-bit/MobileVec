#!/usr/bin/env python3

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_fvecs_memmap(path: Path) -> np.ndarray:
    ints = np.memmap(path, dtype=np.int32, mode="r")
    if ints.size == 0:
        raise ValueError(f"empty fvecs file: {path}")
    dim = int(ints[0])
    row_width = dim + 1
    if ints.size % row_width != 0:
        raise ValueError(f"invalid fvecs layout: {path}")
    rows = ints.reshape(-1, row_width)
    if not np.all(rows[: min(len(rows), 4096), 0] == dim):
        raise ValueError(f"inconsistent fvecs dimensions: {path}")
    return rows[:, 1:].view(np.float32).reshape(-1, dim)


def write_fvecs(path: Path, data: np.ndarray) -> None:
    data = np.asarray(data, dtype=np.float32)
    dim = data.shape[1]
    with path.open("wb") as handle:
        for row in data:
            np.array([dim], dtype=np.int32).tofile(handle)
            row.astype(np.float32, copy=False).tofile(handle)


def select_training_sample(base: np.ndarray, sample_size: int, seed: int) -> np.ndarray:
    nbase = base.shape[0]
    if sample_size >= nbase:
        return np.ascontiguousarray(base, dtype=np.float32)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(nbase, size=sample_size, replace=False))
    return np.ascontiguousarray(base[indices], dtype=np.float32)


def fit_kmeans(
    sample: np.ndarray,
    n_clusters: int,
    batch_size: int,
    max_iter: int,
    n_init: int,
    reassignment_ratio: float,
    seed: int,
) -> MiniBatchKMeans:
    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        init="k-means++",
        batch_size=batch_size,
        max_iter=max_iter,
        n_init=n_init,
        init_size=max(n_clusters * 3, batch_size),
        reassignment_ratio=reassignment_ratio,
        random_state=seed,
        verbose=0,
    )
    model.fit(sample)
    return model


def predict_labels(
    model: MiniBatchKMeans,
    base: np.ndarray,
    output_path: Path,
    chunk_size: int,
) -> np.memmap:
    nbase = base.shape[0]
    labels = np.memmap(output_path, dtype=np.int32, mode="w+", shape=(nbase,))
    for start in range(0, nbase, chunk_size):
        end = min(start + chunk_size, nbase)
        batch = np.ascontiguousarray(base[start:end], dtype=np.float32)
        labels[start:end] = model.predict(batch)
        if (start // chunk_size) % 10 == 0:
            log(f"predicted labels for {end}/{nbase} base vectors")
    labels.flush()
    return labels


def write_candidate_file(
    queries: np.ndarray,
    centers: np.ndarray,
    output_path: Path,
    topk: int,
    chunk_size: int,
) -> None:
    centers = np.ascontiguousarray(centers, dtype=np.float32)
    center_norms = np.sum(centers * centers, axis=1)
    with output_path.open("w", encoding="utf-8") as handle:
        for start in range(0, queries.shape[0], chunk_size):
            end = min(start + chunk_size, queries.shape[0])
            q = np.ascontiguousarray(queries[start:end], dtype=np.float32)
            q_norms = np.sum(q * q, axis=1, keepdims=True)
            dists = q_norms + center_norms[None, :] - 2.0 * (q @ centers.T)
            local_topk = min(topk, centers.shape[0])
            part = np.argpartition(dists, local_topk - 1, axis=1)[:, :local_topk]
            row_ids = np.arange(end - start)[:, None]
            sorted_idx = np.argsort(dists[row_ids, part], axis=1)
            top_ids = part[row_ids, sorted_idx]
            for row in top_ids:
                handle.write(",".join(str(int(x)) for x in row))
                handle.write("\n")
            log(f"wrote candidate clusters for {end}/{queries.shape[0]} queries")


def build_sq_and_assignments(
    dataset: str,
    base: np.ndarray,
    centers: np.ndarray,
    labels: np.memmap,
    output_dir: Path,
    sq_path: Path,
    assign_path: Path,
) -> dict:
    nbase, dim = base.shape
    n_clusters = centers.shape[0]
    counts = np.bincount(labels, minlength=n_clusters).astype(np.int32)
    order = np.argsort(labels, kind="stable")
    mins = np.full((n_clusters, dim), np.inf, dtype=np.float32)
    maxs = np.full((n_clusters, dim), -np.inf, dtype=np.float32)
    codes_raw_path = output_dir / f"{dataset}_codes.uint8"
    codes = np.memmap(codes_raw_path, dtype=np.uint8, mode="w+", shape=(nbase, dim))

    offset = 0
    with assign_path.open("wb") as handle:
        for cid in range(n_clusters):
            count = int(counts[cid])
            np.array([count], dtype=np.int32).tofile(handle)
            if count == 0:
                continue

            ids = np.asarray(order[offset : offset + count], dtype=np.int32)
            ids.tofile(handle)
            offset += count

            vecs = np.ascontiguousarray(base[ids], dtype=np.float32)
            cmin = vecs.min(axis=0)
            cmax = vecs.max(axis=0)
            span = cmax - cmin
            span[span < 1e-6] = 1e-6
            mins[cid] = cmin
            maxs[cid] = cmax

            normalized = (vecs - cmin) / span
            np.clip(normalized, 0.0, 1.0, out=normalized)
            cluster_codes = np.rint(normalized * 255.0).astype(np.uint8)
            codes[ids] = cluster_codes

            if cid % 500 == 0 or cid + 1 == n_clusters:
                log(f"encoded cluster {cid + 1}/{n_clusters}")

    empty = counts == 0
    if np.any(empty):
        mins[empty] = centers[empty]
        maxs[empty] = centers[empty] + 1e-6

    codes.flush()

    with sq_path.open("wb") as handle:
        np.array([dim, 8, nbase, n_clusters], dtype=np.int32).tofile(handle)
        for cid in range(n_clusters):
            mins[cid].tofile(handle)
            maxs[cid].tofile(handle)
        np.asarray(labels, dtype=np.int32).tofile(handle)
        with codes_raw_path.open("rb") as src:
            shutil.copyfileobj(src, handle, length=16 * 1024 * 1024)

    codes_raw_path.unlink()

    count_stats = {
        "min": int(counts.min()) if counts.size else 0,
        "max": int(counts.max()) if counts.size else 0,
        "avg": float(counts.mean()) if counts.size else 0.0,
        "p50": float(np.percentile(counts, 50)) if counts.size else 0.0,
        "p95": float(np.percentile(counts, 95)) if counts.size else 0.0,
        "p99": float(np.percentile(counts, 99)) if counts.size else 0.0,
        "empty_clusters": int(np.sum(empty)),
    }
    return count_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate calculator SQ/assignment/candidate files from baseline datasets."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--clusters", type=int, default=10000)
    parser.add_argument("--candidate-topk", type=int, default=1500)
    parser.add_argument("--train-sample", type=int, default=300000)
    parser.add_argument("--predict-chunk", type=int, default=10000)
    parser.add_argument("--candidate-query-chunk", type=int, default=64)
    parser.add_argument("--kmeans-batch-size", type=int, default=4096)
    parser.add_argument("--kmeans-max-iter", type=int, default=100)
    parser.add_argument("--kmeans-n-init", type=int, default=1)
    parser.add_argument("--reassignment-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = args.dataset
    base_path = Path(args.base)
    query_path = Path(args.query)
    output_dir = Path(args.output_dir)

    if output_dir.exists():
        if not args.force:
            raise SystemExit(f"output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.clusters <= 0:
        raise SystemExit("--clusters must be positive")
    if args.candidate_topk <= 0:
        raise SystemExit("--candidate-topk must be positive")

    sq_path = output_dir / f"cluster_sq_codes_8bit_with_meta_{args.clusters}_{dataset}.fvecs"
    assign_path = output_dir / f"cluster_labels_{dataset}_{args.clusters}.ivecs"
    candidate_path = output_dir / f"{dataset}_top{args.candidate_topk}_candidates.txt"
    centers_path = output_dir / f"cluster_centers_{dataset}_{args.clusters}.fvecs"
    labels_path = output_dir / f"{dataset}_vec_to_cluster.int32"
    metadata_path = output_dir / f"{dataset}_metadata.json"

    log(f"loading base vectors from {base_path}")
    base = read_fvecs_memmap(base_path)
    log(f"loading queries from {query_path}")
    queries = read_fvecs_memmap(query_path)

    if base.shape[1] != queries.shape[1]:
        raise SystemExit(f"dimension mismatch: base={base.shape[1]} query={queries.shape[1]}")

    train_sample = min(args.train_sample, base.shape[0])
    if train_sample < args.clusters:
        raise SystemExit(f"train sample {train_sample} must be >= clusters {args.clusters}")
    log(f"sampling {train_sample} base vectors for MiniBatchKMeans")
    sample = select_training_sample(base, train_sample, args.seed)

    log("training MiniBatchKMeans")
    train_start = time.time()
    model = fit_kmeans(
        sample=sample,
        n_clusters=args.clusters,
        batch_size=args.kmeans_batch_size,
        max_iter=args.kmeans_max_iter,
        n_init=args.kmeans_n_init,
        reassignment_ratio=args.reassignment_ratio,
        seed=args.seed,
    )
    centers = np.ascontiguousarray(model.cluster_centers_, dtype=np.float32)
    train_seconds = time.time() - train_start
    log(f"trained {args.clusters} clusters in {train_seconds:.2f}s")

    log("writing cluster centers")
    write_fvecs(centers_path, centers)

    log("predicting base cluster labels")
    labels = predict_labels(model, base, labels_path, args.predict_chunk)

    log("writing query candidate-cluster lists")
    write_candidate_file(
        queries=queries,
        centers=centers,
        output_path=candidate_path,
        topk=args.candidate_topk,
        chunk_size=args.candidate_query_chunk,
    )

    log("encoding SQ codes and writing assignments")
    count_stats = build_sq_and_assignments(
        dataset=dataset,
        base=base,
        centers=centers,
        labels=labels,
        output_dir=output_dir,
        sq_path=sq_path,
        assign_path=assign_path,
    )

    metadata = {
        "dataset": dataset,
        "base_file": str(base_path),
        "query_file": str(query_path),
        "output_dir": str(output_dir),
        "nbase": int(base.shape[0]),
        "nquery": int(queries.shape[0]),
        "dim": int(base.shape[1]),
        "clusters": int(args.clusters),
        "candidate_topk": int(args.candidate_topk),
        "train_sample": int(train_sample),
        "train_seconds": float(train_seconds),
        "cluster_size_stats": count_stats,
        "files": {
            "cluster_sq": str(sq_path),
            "assignments": str(assign_path),
            "candidate_clusters": str(candidate_path),
            "centers": str(centers_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"done: metadata written to {metadata_path}")


if __name__ == "__main__":
    main()
