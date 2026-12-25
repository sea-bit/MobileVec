#!/usr/bin/env python3

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct

import numpy as np


def check(a, ds):
    case = a.plans / ds / "longitudinal_drift.mv76"
    b = case.read_bytes()
    _, d, n, initial, _, _, cal, qeval, _, _ = struct.unpack_from("<10I", b)
    x = np.memmap(a.data / ds / f"{ds}_base.fvecs", mode="r", dtype="<f4").reshape(-1, d + 1)[:, 1:]
    q = np.memmap(a.data / ds / f"{ds}_query.fvecs", mode="r", dtype="<f4").reshape(-1, d + 1)[:, 1:]
    pos = 40

    def read(count, dtype="<u4"):
        nonlocal pos
        z = np.frombuffer(b, dtype=dtype, count=count, offset=pos)
        pos += 4 * count
        return z

    nquery = cal + qeval
    parents = read(n)
    qids = read(nquery)
    shift = read(d, "<f4")
    gt0 = read(nquery * 10).reshape(nquery, 10)
    nr = int(read(1)[0])
    alive = np.zeros(n, dtype=bool)
    alive[:initial] = True
    checked = []
    for r in range(nr + 1):
        gt = gt0
        if r:
            _, rm, add = read(3)
            alive[read(rm)] = False
            alive[read(add)] = True
            gt = read(nquery * 10).reshape(nquery, 10)
        live = np.flatnonzero(alive)
        for qi in (0, cal, qeval + cal - 1):
            mini = []
            for i in range(0, len(live), 2048):
                ids = live[i : i + 2048]
                chunk = x[parents[ids]].copy()
                chunk[ids >= initial] += shift
                delta = chunk.astype("float64") - q[qids[qi]]
                l2 = np.einsum("ij,ij->i", delta, delta)
                order = np.lexsort((ids, l2))[:10]
                mini.extend(zip(l2[order], ids[order]))
            top = [int(v) for _, v in sorted(mini)[:10]]
            if top != list(gt[qi]):
                raise RuntimeError(
                    f"{ds} round {r}, query {qids[qi]} discrepancy in exact truth: {top} / {gt[qi]}"
                )
            checked.append(dict(round=r, source_qid=int(qids[qi]), live_vectors=len(live)))
    return dict(dataset=ds, plan=case.name, checks=checked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plans", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with ThreadPoolExecutor(4) as pool:
        all_rows = list(pool.map(lambda ds: check(a, ds), ("sift", "word2vec", "msong", "gist")))
    a.out.write_text(json.dumps(all_rows, indent=2) + "\n")
    print("Exact Float64 validation", sum(len(v["checks"]) for v in all_rows), "queries")


if __name__ == "__main__":
    main()
