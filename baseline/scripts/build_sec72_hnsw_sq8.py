#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import time

import faiss
import numpy as np

from build_sec72_ivf import read_fvecs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--build-threads", type=int, default=6)
    parser.add_argument("--training-rows", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if min(args.M, args.ef_construction, args.build_threads, args.training_rows) <= 0:
        parser.error("M, ef-construction, build threads, and training rows must be positive")
    manifest = args.output.with_suffix(args.output.suffix + ".json")
    if args.output.exists() or manifest.exists():
        parser.error("output or manifest already exists")

    source = read_fvecs(args.base)
    nbase, dim = source.shape
    ntrain = min(nbase, args.training_rows)
    rng = np.random.default_rng(args.seed)
    sample = np.ascontiguousarray(source[rng.choice(nbase, ntrain, replace=False)])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    faiss.omp_set_num_threads(args.build_threads)
    index = faiss.IndexHNSWSQ(dim, faiss.ScalarQuantizer.QT_8bit, args.M, faiss.METRIC_L2)
    index.hnsw.efConstruction = args.ef_construction
    started = time.monotonic()
    index.train(sample)
    for start in range(0, nbase, 100000):
        index.add(np.ascontiguousarray(source[start : start + 100000]))
        print(index.ntotal, round(time.monotonic() - started, 2), flush=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    faiss.write_index(index, str(temporary))
    os.replace(temporary, args.output)
    manifest.write_text(
        json.dumps(
            {
                "faiss_build_version": faiss.__version__,
                "base_file": str(args.base.resolve()),
                "base_vectors": nbase,
                "dimension": dim,
                "metric": "squared_l2",
                "scalar_quantizer": "QT_8bit",
                "M": args.M,
                "ef_construction": args.ef_construction,
                "build_threads": args.build_threads,
                "training_rows": ntrain,
                "training_seed": args.seed,
                "index_bytes": args.output.stat().st_size,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
