#!/usr/bin/env python3

import argparse
import collections
from contextlib import ExitStack
import json
from pathlib import Path
import struct

import faiss
import numpy as np


def align(value, alignment=128):
    return (value + alignment - 1) // alignment * alignment


def write_layer(f, lists, count):
    offsets = np.zeros(count + 1, dtype="<u4")
    linear = []
    for u in range(count):
        linear.extend(lists.get(u, ()))
        offsets[u + 1] = len(linear)
    offsets.tofile(f)
    np.asarray(linear, dtype="<u4").tofile(f)


def route(centers, m, out, degree0=32, degree=16, ablation=None):
    count, dim = centers.shape
    if dim % m:
        raise ValueError("PQ subquantizer count must divide the centroid dimension")
    pq = faiss.ProductQuantizer(dim, m, 8)
    pq.cp.seed = 20261201
    pq.train(centers)
    codes = pq.compute_codes(centers)
    reconstructed = pq.decode(codes)
    graph = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_L2)
    graph.hnsw.efConstruction = 160
    graph.add(centers)
    levels = faiss.vector_to_array(graph.hnsw.levels)
    indices = faiss.vector_to_array(graph.hnsw.neighbors)
    strides = faiss.vector_to_array(graph.hnsw.offsets)
    layer_count = int(levels.max())
    ends = [graph.hnsw.cum_nb_neighbors(l) for l in range(layer_count + 1)]
    entry = graph.hnsw.entry_point
    restored = 0
    with ExitStack() as stack:
        f = stack.enter_context(out.open("wb"))
        before_pruning = []
        if ablation:
            flat_path, pq_path = ablation
            ff = stack.enter_context(flat_path.open("wb"))
            pf = stack.enter_context(pq_path.open("wb"))
            ff.write(struct.pack("<8I", 0x3152514D, dim, 0, count, layer_count, entry, 64, 32))
            pf.write(struct.pack("<8I", 0x3152514D, dim, m, count, layer_count, entry, 64, 32))
            centers.astype("<f4", copy=False).tofile(ff)
            faiss.vector_to_array(pq.centroids).astype("<f4", copy=False).tofile(pf)
            codes.tofile(pf)
            before_pruning = [ff, pf]
        f.write(struct.pack("<8I", 0x3152514D, dim, m, count, layer_count, entry, degree0, degree))
        faiss.vector_to_array(pq.centroids).astype("<f4", copy=False).tofile(f)
        codes.tofile(f)
        for layer in range(layer_count):
            original, bounded = {}, {}
            limit = degree if layer else degree0
            for u in np.flatnonzero(levels > layer):
                a = indices[int(strides[u]) + ends[layer] : int(strides[u]) + ends[layer + 1]]
                a = a[a >= 0]
                original[int(u)] = a.tolist()
                if len(a) == 0:
                    bounded[int(u)] = []
                    continue
                z = reconstructed[a] - reconstructed[u]
                s = np.einsum("ij,ij->i", z, z)
                pairs = np.maximum(s[:, None] + s[None, :] - 2 * (z @ z.T), 0)
                kept = []
                for j in np.argsort(s, kind="stable"):
                    if not kept or np.all(pairs[j, kept] >= s[j]):
                        kept.append(j)
                        if len(kept) == limit:
                            break
                bounded[int(u)] = a[kept].tolist()
            if layer == 0:
                pending = collections.deque([entry])
                reached = {entry}
                while pending:
                    u = pending.popleft()
                    for v in bounded[u]:
                        if v not in reached:
                            reached.add(v)
                            pending.append(v)
                while len(reached) != count:
                    rescue = next(
                        (
                            (u, v)
                            for u in sorted(reached)
                            if len(bounded[u]) < limit
                            for v in original[u]
                            if v not in reached
                        ),
                        None,
                    )
                    if rescue is None:
                        rescue = next(
                            (
                                (u, v)
                                for v in range(count)
                                if v not in reached
                                for u in original[v]
                                if u in reached and len(bounded[u]) < limit
                            ),
                            None,
                        )
                    if rescue is None:
                        eligible = np.array([u for u in sorted(reached) if len(bounded[u]) < limit])
                        if len(eligible) == 0:
                            raise ValueError(f"Cannot repair connectivity at {len(reached)}/{count}")
                        v = next(u for u in range(count) if u not in reached)
                        diffs = reconstructed[eligible] - reconstructed[v]
                        u = int(eligible[np.argmin(np.einsum("ij,ij->i", diffs, diffs))])
                        rescue = (u, v)
                    u, v = rescue
                    bounded[u].append(v)
                    restored += 1
                    reached.add(v)
                    pending.append(v)
                    while pending:
                        for v in bounded[pending.popleft()]:
                            if v not in reached:
                                reached.add(v)
                                pending.append(v)
            for stream in before_pruning:
                write_layer(stream, original, count)
            write_layer(f, bounded, count)
    return {
        "dim": dim,
        "centroids": count,
        "pq_subquantizers": m,
        "pq_bits": 8,
        "HNSW_M_build": 32,
        "efConstruction": 160,
        "degree_level0": degree0,
        "degree_upper": degree,
        "connectivity_rescues": restored,
        "layers": layer_count,
        "route_bytes": out.stat().st_size,
    }


def payload(labels, source, out, expected_dim, expected_clusters):
    data = np.memmap(source, dtype="u1", mode="r")
    dim, bits, n, clusters = data[:16].view("<i4")
    if dim != expected_dim or clusters != expected_clusters or bits != 8:
        raise ValueError("Source SQ header does not match route index")
    meta_end = 16 + 8 * dim * clusters
    code_start = meta_end + 4 * n
    if len(data) != code_start + n * dim:
        raise ValueError("Unexpected source SQ byte count")
    meta = data[16:meta_end].view("<f4").reshape(clusters, 2, dim).copy()
    if not np.isfinite(meta).all() or np.any(meta[:, 1, :] < meta[:, 0, :]):
        raise ValueError("Invalid SQ quantization ranges")
    v2c = data[meta_end:code_start].view("<i4")
    codes = data[code_start:].reshape(n, dim)
    ids, offsets = np.empty(n, dtype="<u4"), np.zeros(clusters + 1, dtype="<u4")
    with labels.open("rb") as f:
        for cid in range(clusters):
            k = struct.unpack("<I", f.read(4))[0]
            x = np.fromfile(f, dtype="<u4", count=k)
            if len(x) != k or np.any(x >= n) or np.any(v2c[x] != cid):
                raise ValueError(f"Invalid cluster ids for cluster {cid}")
            lo, hi = int(offsets[cid]), int(offsets[cid]) + k
            ids[lo:hi] = x
            offsets[cid + 1] = hi
        if f.read(1) or offsets[-1] != n or not np.all(np.bincount(ids, minlength=n) == 1):
            raise ValueError("Labels must partition every vector exactly once")
    step = (meta[:, 1, :] - meta[:, 0, :]) / 255.0

    for cid in range(clusters):
        z = step[cid] == 0
        if z.any() and np.any(codes[ids[offsets[cid] : offsets[cid + 1]]][:, z]):
            raise ValueError(f"Nonzero SQ code in constant dimension of cluster {cid}")
    step[step == 0] = 1.0
    meta[:, 1, :] = step
    with out.open("wb") as f:
        f.write(struct.pack("<8I", 0x3153514D, dim, n, clusters, 0, 0, 0, 0))
        offsets.tofile(f)
        ids.tofile(f)
        meta.astype("<f4", copy=False).tofile(f)
        f.write(b"\0" * (align(f.tell()) - f.tell()))
        for a in range(0, n, 16384):
            codes[ids[a : a + 16384]].tofile(f)
    return {
        "vectors": int(n),
        "largest_cluster": int(np.diff(offsets).max()),
        "payload_bytes": out.stat().st_size,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("centers", type=Path)
    p.add_argument("assignments", type=Path)
    p.add_argument("sq", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--subquantizers", type=int, required=True)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    faiss.omp_set_num_threads(a.threads)
    d = int(np.fromfile(a.centers, "<i4", count=1)[0])
    rows = np.memmap(a.centers, dtype="<f4", mode="r").reshape(-1, d + 1)
    if not np.all(rows.view("<i4")[:, 0] == d) or not np.isfinite(rows[:, 1:]).all():
        raise ValueError("Invalid centroid file")
    rp = a.out.with_suffix(".mvroute")
    sq = a.out.with_suffix(".mvsq")
    rt = route(np.ascontiguousarray(rows[:, 1:]), a.subquantizers, rp)
    info = payload(a.assignments, a.sq, sq, d, len(rows))
    package = {**rt, **info, "inputs": list(map(str, (a.centers, a.assignments, a.sq)))}
    a.out.with_suffix(".json").write_text(json.dumps(package, indent=2) + "\n")
    print(json.dumps(package), flush=True)


if __name__ == "__main__":
    main()
