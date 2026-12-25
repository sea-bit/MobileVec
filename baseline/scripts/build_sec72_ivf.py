#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import time

import faiss
import numpy as np


def read_fvecs(path):
    source = np.memmap(path, dtype="<i4", mode="r")
    dim = int(source[0])
    if dim <= 0 or len(source) % (dim + 1):
        raise ValueError("invalid fvecs shape")
    source = source.reshape(-1, dim + 1)
    if not np.all(source[:, 0] == dim):
        raise ValueError("inconsistent fvecs dimension")
    return source[:, 1:].view("<f4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nlist", type=int, default=1000)
    parser.add_argument("--training-rows", type=int, default=65536)
    parser.add_argument("--pq-subquantizers", type=int)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--build-threads", type=int, default=4)
    args = parser.parse_args()

    source = read_fvecs(args.base)
    dim = source.shape[1]
    subquantizers = args.pq_subquantizers
    if subquantizers is None:
        subquantizers = max(divisor for divisor in range(1, 17) if dim % divisor == 0)
    if args.nlist <= 0 or args.build_threads <= 0 or subquantizers <= 0 or dim % subquantizers:
        parser.error("invalid nlist, thread count, or PQ subquantizers")
    ntraining = min(len(source), args.training_rows)
    if ntraining < max(args.nlist, 256):
        parser.error("training must supply at least max(nlist, 256) vectors")

    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {name: args.output / (name + ".faiss") for name in ("flat", "pq", "sq8")}
    manifest = args.output / "indexes.json"
    if any(p.exists() for p in [*outputs.values(), manifest]):
        parser.error("output already contains an IVF index or manifest")

    faiss.omp_set_num_threads(args.build_threads)
    rng = np.random.default_rng(args.seed)
    sample_ids = rng.choice(len(source), ntraining, replace=False)
    sample = np.ascontiguousarray(source[sample_ids])
    centroids = faiss.IndexFlatL2(dim)
    clustering = faiss.Clustering(dim, args.nlist)
    clustering.seed = args.seed
    clustering.niter = 20
    clustering.train(sample, centroids)
    print("centroids ready", flush=True)

    sizes = {}
    for name in outputs:
        quantizer = faiss.clone_index(centroids)
        if name == "flat":
            index = faiss.IndexIVFFlat(quantizer, dim, args.nlist, faiss.METRIC_L2)
        elif name == "pq":
            index = faiss.IndexIVFPQ(quantizer, dim, args.nlist, subquantizers, 8)
            index.pq.cp.seed = args.seed
            index.use_precomputed_table = 1
        else:
            index = faiss.IndexIVFScalarQuantizer(
                quantizer, dim, args.nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2, True
            )
        start = time.monotonic()
        index.train(sample)
        for begin in range(0, len(source), 8192):
            batch = np.ascontiguousarray(source[begin : begin + 8192])
            index.add(batch)
        temporary = outputs[name].with_suffix(".tmp")
        faiss.write_index(index, os.fspath(temporary))
        os.replace(temporary, outputs[name])
        sizes[name] = {"index_bytes": outputs[name].stat().st_size, "code_bytes": index.code_size}
        print(name, sizes[name], "seconds", round(time.monotonic() - start, 2), flush=True)

    manifest.write_text(
        json.dumps(
            {
                "faiss_build_version": faiss.__version__,
                "base_file": str(args.base.resolve()),
                "base_vectors": len(source),
                "dimension": dim,
                "metric": "squared_l2",
                "nlist": args.nlist,
                "training_rows": ntraining,
                "clustering_iterations": clustering.niter,
                "seed": args.seed,
                "build_threads": args.build_threads,
                "pq_subquantizers": subquantizers,
                "pq_bits": 8,
                "sq8_residual": True,
                "indexes": sizes,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
