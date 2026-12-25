#!/usr/bin/env python3

import argparse
import array
from pathlib import Path
import struct

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tree_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--trees", type=int, required=True)
    ap.add_argument("--count", type=int, default=1_000_000)
    ap.add_argument("--leaf", type=int, default=50)
    a = ap.parse_args()
    roots = array.array("I")
    leaf_ids = array.array("I")
    nodes = bytearray()
    for t in range(a.trees):
        stem = a.tree_dir / f"tree{t:03d}"
        first = len(leaf_ids)
        with stem.with_suffix(".nodes").open() as nf, stem.with_suffix(".ids").open() as lf:

            def pack_node():
                pos = len(nodes)
                nodes.extend(b"\0" * 20)
                x = next(nf).split()
                if x:
                    if len(x) != 3:
                        raise ValueError("Expected two anchor IDs and an offset")
                    left, right = pack_node(), pack_node()
                    record = (left, right, int(x[0]), int(x[1]), float(x[2]))
                else:
                    ids = [int(v) for v in next(lf).split()]
                    if not 0 < len(ids) <= a.leaf:
                        raise ValueError("Invalid leaf size")
                    record = (len(leaf_ids), len(ids), -1, -1, 0.0)
                    leaf_ids.extend(ids)
                struct.pack_into("<iiiif", nodes, pos, *record)
                return pos // 20

            roots.append(pack_node())
            if next(nf, None) is not None or next(lf, None) is not None:
                raise ValueError("Unconsumed tree records")
        labels = np.frombuffer(leaf_ids, dtype=np.uint32, offset=first * 4)
        if len(labels) != a.count or labels.max() >= a.count or not np.all(np.bincount(labels) == 1):
            raise ValueError(f"Tree {t}: each base vector must appear in exactly one leaf")
        del labels
    with a.out.open("wb") as out:
        out.write(
            struct.pack(
                "<8I", 0x45444745, a.count, 128, a.leaf, len(roots), len(nodes) // 20, len(leaf_ids), 0
            )
        )
        roots.tofile(out)
        out.write(nodes)
        leaf_ids.tofile(out)
    print(
        f"trees={len(roots)} nodes={len(nodes) // 20} leaf_ids={len(leaf_ids)} bytes={a.out.stat().st_size}"
    )


if __name__ == "__main__":
    main()
