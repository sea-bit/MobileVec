#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct

import faiss
import numpy as np

from build_paper_mobilevec import align, route


def vectors(file):
    d = int(np.fromfile(file, dtype="<i4", count=1)[0])
    x = np.memmap(file, dtype="<f4", mode="r").reshape(-1, d + 1)
    assert d > 0 and np.all(x[:, 0].view("<i4") == d)
    return x[:, 1:]


def payload_layout(sq_path):
    head = np.fromfile(sq_path, dtype="<u4", count=8)
    assert int(head[0]) == 0x3153514D
    dim, n, c = map(int, head[1:4])
    ids = np.fromfile(sq_path, dtype="<u4", offset=32, count=c + 1 + n)
    offsets, rows = ids[: c + 1], ids[c + 1 :]
    assert (
        len(rows) == n
        and offsets[0] == 0
        and offsets[-1] == n
        and np.all(np.diff(offsets.astype(np.int64)) >= 0)
    )
    assert np.all(np.bincount(rows, minlength=n) == 1)
    return dim, n, c, offsets, rows


def pack_payloads(out, base, sq):
    d, n, c, offsets, rows = payload_layout(sq)
    assert base.shape == (n, d)
    minima = np.full(d, np.inf, np.float32)
    maxima = np.full(d, -np.inf, np.float32)
    for j in range(0, n, 16384):
        x = base[j : j + 16384]
        minima = np.minimum(minima, np.min(x, axis=0))
        maxima = np.maximum(maxima, np.max(x, axis=0))
    step = (maxima - minima) / 255.0
    assert np.isfinite(step).all()
    step[step == 0] = 1
    for name, enc in (("float32", 0), ("global_sq8", 1)):
        path = out / f"{name}.mvpay"
        with path.open("wb") as f:
            f.write(struct.pack("<8I", 0x3150574D, d, n, c, enc, 0, 0, 0))
            offsets.tofile(f)
            rows.tofile(f)
            if enc:
                minima.astype("<f4", copy=False).tofile(f)
                step.astype("<f4", copy=False).tofile(f)
            f.write(b"\0" * (align(f.tell()) - f.tell()))
            for i in range(0, n, 16384):
                v = base[rows[i : i + 16384]]
                if enc:
                    v = np.rint(np.clip((v - minima) / step, 0, 255)).astype("u1")
                else:
                    v = v.astype("<f4", copy=False)
                v.tofile(f)
    ans = []
    for name, codes, params, size in (
        ("float32", 4 * n * d, 0, (out / "float32.mvpay").stat().st_size),
        ("global_sq8", n * d, 8 * d, (out / "global_sq8.mvpay").stat().st_size),
        ("cluster_sq8", n * d, 8 * c * d, sq.stat().st_size),
    ):
        ans.append(
            {
                "encoding": name,
                "vector_bytes": codes,
                "quantization_bytes": params,
                "cluster_id_and_offset_bytes": 4 * (n + c + 1),
                "total_bytes": size,
                "header_and_alignment_bytes": size - codes - params - 4 * (n + c + 1),
            }
        )
    return ans


def read_route(path):
    blob = path.read_bytes()
    magic, d, m, n, levels, entry, d0, d1 = struct.unpack_from("<8I", blob)
    assert magic == 0x3152514D
    vectors = n * (m if m else 4 * d)
    book = 4 * 256 * d if m else 0
    start = 32 + vectors + book
    graph = blob[start:]
    pos = start
    links = 0
    for _ in range(levels):
        count = struct.unpack_from("<I", blob, pos + 4 * n)[0]
        links += count
        pos += 4 * (n + 1 + count)
    assert pos == len(blob)
    row = {
        "centroid_bytes": vectors,
        "codebook_bytes": book,
        "adjacency_edge_bytes": 4 * links,
        "other_bytes": 32 + 4 * levels * (n + 1),
        "total_bytes": len(blob),
        "centroids": n,
        "layers": levels,
        "edge_count": links,
        "degree_bottom": d0,
        "degree_upper": d1,
        "entry": entry,
        "graph_sha256": hashlib.sha256(graph).hexdigest(),
        "file_sha256": hashlib.sha256(blob).hexdigest(),
    }
    return row, graph


def csvfile(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = {"sift": (128, 32), "word2vec": (300, 60), "msong": (420, 84), "gist": (960, 192)}


def main():
    p = argparse.ArgumentParser(
        description="Build routing and payload variants from the same cluster partition."
    )
    p.add_argument("--dataset", choices=CONFIG, default="sift")
    p.add_argument("--centers", type=Path, required=True)
    p.add_argument("--cluster-sq", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    ds = args.dataset
    dim, m = CONFIG[ds]
    data = ROOT / "baseline/data" / ds
    out = args.out or ROOT / "out/section73" / ds
    out.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(1)
    centers = np.ascontiguousarray(vectors(args.centers))
    xq = np.ascontiguousarray(vectors(data / f"{ds}_query.fvecs"))
    base = vectors(data / f"{ds}_base.fvecs")
    d, n, c, offsets, rows = payload_layout(args.cluster_sq)
    if dim != d or centers.shape != (c, d) or xq.shape[1] != d or base.shape != (n, d):
        p.error("Mismatched dataset, centroid or payload dimensions")
    flat, pq, pqp = [out / (name + ".mvroute") for name in ("flat_route", "pq_route", "pq_pruned_route")]
    meta = route(centers, m, pqp, ablation=(flat, pq))
    stats = [read_route(f) for f in (flat, pq, pqp)]
    assert stats[0][1] == stats[1][1]
    end = 32 + stats[1][0]["codebook_bytes"] + stats[1][0]["centroid_bytes"]
    assert pq.read_bytes()[32:end] == pqp.read_bytes()[32:end]
    meta.update(faiss_version=faiss.__version__, builder_threads=1, centroid_source=str(args.centers))
    (out / "routing_build.json").write_text(json.dumps(meta, indent=2) + "\n")
    csvfile(
        out / "route_bytes.csv",
        [{"route": path.stem, **stat[0]} for path, stat in zip((flat, pq, pqp), stats)],
    )
    truth = faiss.IndexFlatL2(dim)
    truth.add(centers)
    _, hits = truth.search(xq, 10)
    np.c_[np.full(len(xq), 10), hits].astype("<i4").tofile(out / "centroid_truth.ivecs")
    records = pack_payloads(out, base, args.cluster_sq)
    records[0]["mse"] = 0.0
    for record, path, pc in ((records[1], out / "global_sq8.mvpay", 1), (records[2], args.cluster_sq, c)):
        start = 32 + 4 * (c + 1 + n)
        params = np.memmap(path, "<f4", mode="r", offset=start, shape=(pc, 2, d))
        values = np.memmap(path, "u1", mode="r", offset=align(start + 8 * pc * d), shape=(n, d))
        sumsq = 0.0
        for cluster in range(c):
            i, h = map(int, offsets[cluster : cluster + 2])
            lo, step = params[cluster % pc].astype(np.float64)
            diff = lo + step * values[i:h] - base[rows[i:h]]
            sumsq += np.sum(np.square(diff), dtype=np.float64)
        record["mse"] = sumsq / (n * d)
    csvfile(out / "payload_bytes.csv", records)
    print(out)


if __name__ == "__main__":
    main()
