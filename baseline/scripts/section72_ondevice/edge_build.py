#!/usr/bin/env python3

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("edge_source")
    ap.add_argument("base_fvecs")
    ap.add_argument("outdir", type=Path)
    ap.add_argument("tree", type=int)
    ap.add_argument("--leaf", type=int, default=50)
    ap.add_argument("--count", type=int, default=1_000_000)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.edge_source) / "src"))
    from Edge_ANN import Edge_ANN

    torch.set_num_threads(args.threads)
    np.random.seed(20261201 + args.tree)
    torch.manual_seed(20261201 + args.tree)
    dim = int(np.fromfile(args.base_fvecs, dtype="<i4", count=1)[0])
    mmap = np.memmap(args.base_fvecs, dtype="<f4", mode="c").reshape(-1, dim + 1)
    x = torch.from_numpy(np.ascontiguousarray(mmap[: args.count, 1:]))
    args.outdir.mkdir(exist_ok=True, parents=True)
    out = args.outdir / f"tree{args.tree:03d}"
    n, ids = [Path(str(out) + suffix) for suffix in (".nodes.tmp", ".ids.tmp")]
    for f in (n, ids):
        f.unlink(missing_ok=True)
    start = time.monotonic()
    index = Edge_ANN(args.leaf, x, np.arange(x.shape[0]), "euclidean")
    index.build()
    index.store_model(index.root, str(n), str(ids))
    os.rename(n, out.with_suffix(".nodes"))
    os.rename(ids, out.with_suffix(".ids"))
    print(
        f"tree={args.tree},records={x.shape[0]},build_and_write_s={time.monotonic() - start:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
