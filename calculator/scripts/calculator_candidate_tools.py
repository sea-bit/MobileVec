#!/usr/bin/env python3

import argparse
import csv
import time
from pathlib import Path
from typing import List, Optional

import numpy as np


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


def read_ivecs(path: Path) -> np.ndarray:
    ints = np.memmap(path, dtype=np.int32, mode="r")
    if ints.size == 0:
        raise ValueError(f"empty ivecs file: {path}")
    dim = int(ints[0])
    row_width = dim + 1
    if ints.size % row_width != 0:
        raise ValueError(f"invalid ivecs layout: {path}")
    rows = ints.reshape(-1, row_width)
    if not np.all(rows[: min(len(rows), 4096), 0] == dim):
        raise ValueError(f"inconsistent ivecs dimensions: {path}")
    return np.asarray(rows[:, 1:], dtype=np.int32)


def read_candidates(path: Path, query_count: Optional[int] = None) -> np.ndarray:
    rows: List[List[int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append([int(token) for token in line.split(",") if token])
    if query_count is not None and len(rows) < query_count:
        raise ValueError(f"candidate rows {len(rows)} < query_count {query_count}: {path}")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"inconsistent candidate width: {path}")
    return np.asarray(rows, dtype=np.int32)


def generate_candidates(args: argparse.Namespace) -> None:
    centers = read_fvecs_memmap(Path(args.centers))
    queries = read_fvecs_memmap(Path(args.query))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    topk = min(args.topk, centers.shape[0])

    centers = np.ascontiguousarray(centers, dtype=np.float32)
    center_norms = np.sum(centers * centers, axis=1)
    with output_path.open("w", encoding="utf-8") as handle:
        for start in range(0, queries.shape[0], args.query_chunk):
            end = min(start + args.query_chunk, queries.shape[0])
            q = np.ascontiguousarray(queries[start:end], dtype=np.float32)
            q_norms = np.sum(q * q, axis=1, keepdims=True)
            dists = q_norms + center_norms[None, :] - 2.0 * (q @ centers.T)
            part = np.argpartition(dists, topk - 1, axis=1)[:, :topk]
            row_ids = np.arange(end - start)[:, None]
            sorted_idx = np.argsort(dists[row_ids, part], axis=1)
            top_ids = part[row_ids, sorted_idx]
            for row in top_ids:
                handle.write(",".join(str(int(x)) for x in row))
                handle.write("\n")
            log(f"wrote candidate clusters for {end}/{queries.shape[0]} queries")


def analyze_oracle(args: argparse.Namespace) -> None:
    candidates = read_candidates(Path(args.candidates))
    gt = read_ivecs(Path(args.groundtruth))
    labels = np.memmap(Path(args.vec_to_cluster), dtype=np.int32, mode="r")
    query_count = (
        min(args.query_limit, candidates.shape[0], gt.shape[0])
        if args.query_limit > 0
        else min(candidates.shape[0], gt.shape[0])
    )
    gt_k = min(args.gt_k, gt.shape[1])
    candidates = candidates[:query_count]
    gt = gt[:query_count, :gt_k]

    counts = np.bincount(np.asarray(labels, dtype=np.int32), minlength=int(candidates.max()) + 1).astype(
        np.int64
    )
    candidate_counts = counts[candidates]
    cumulative_before = np.cumsum(candidate_counts, axis=1) - candidate_counts

    rows = []
    for actual_cand in args.actual_cands:
        actual_cand = min(actual_cand, candidates.shape[1])
        top_candidates = candidates[:, :actual_cand]
        top_cumulative_before = cumulative_before[:, :actual_cand]

        recall10_total = 0.0
        recall1_total = 0.0
        avg_items = 0.0
        clipped_queries = 0

        for q in range(query_count):
            cand_map = {int(cid): int(pos) for pos, cid in enumerate(top_candidates[q])}
            found10 = 0
            for rank in range(gt_k):
                vid = int(gt[q, rank])
                if vid < 0 or vid >= labels.shape[0]:
                    continue
                cid = int(labels[vid])
                pos = cand_map.get(cid)
                if pos is None:
                    continue
                before = int(top_cumulative_before[q, pos])
                if before >= args.max_candidates:
                    continue
                if before + int(counts[cid]) > args.max_candidates:
                    continue
                found10 += 1
            recall10_total += found10 / float(gt_k)

            vid0 = int(gt[q, 0])
            if 0 <= vid0 < labels.shape[0]:
                cid0 = int(labels[vid0])
                pos0 = cand_map.get(cid0)
                if pos0 is not None:
                    before0 = int(top_cumulative_before[q, pos0])
                    if (
                        before0 < args.max_candidates
                        and before0 + int(counts[cid0]) <= args.max_candidates
                    ):
                        recall1_total += 1.0

            items = int(min(int(np.sum(candidate_counts[q, :actual_cand])), args.max_candidates))
            avg_items += items
            if items >= args.max_candidates:
                clipped_queries += 1

        rows.append(
            {
                "actual_cand": actual_cand,
                "candidate_topk": candidates.shape[1],
                "query_count": query_count,
                "gt_k": gt_k,
                "max_candidates": args.max_candidates,
                "oracle_recall_at_10": recall10_total / query_count,
                "oracle_recall_at_1": recall1_total / query_count,
                "avg_collected_items": avg_items / query_count,
                "clipped_queries": clipped_queries,
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log(f"wrote oracle CSV: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculator candidate generation and oracle analysis tools."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate-candidates")
    gen.add_argument("--centers", required=True)
    gen.add_argument("--query", required=True)
    gen.add_argument("--output", required=True)
    gen.add_argument("--topk", type=int, default=10000)
    gen.add_argument("--query-chunk", type=int, default=32)
    gen.set_defaults(func=generate_candidates)

    oracle = subparsers.add_parser("oracle")
    oracle.add_argument("--candidates", required=True)
    oracle.add_argument("--groundtruth", required=True)
    oracle.add_argument("--vec-to-cluster", required=True)
    oracle.add_argument("--output", required=True)
    oracle.add_argument("--actual-cands", type=int, nargs="+", required=True)
    oracle.add_argument("--max-candidates", type=int, default=60000)
    oracle.add_argument("--query-limit", type=int, default=0)
    oracle.add_argument("--gt-k", type=int, default=10)
    oracle.set_defaults(func=analyze_oracle)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
