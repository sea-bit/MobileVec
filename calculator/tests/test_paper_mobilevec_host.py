#!/usr/bin/env python3

import csv
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def u32(*x):
    return struct.pack("<" + "I" * len(x), *x)


def f32(*x):
    return struct.pack("<" + "f" * len(x), *x)


def check(exe, root):
    route = root / "toy.mvroute"
    book = [[0.0] * 256 for _ in range(4)]
    for j in range(4):
        book[0][j] = float(j * 50 + 11)
    neighbors = [v for u in range(4) for v in range(4) if u != v]
    route.write_bytes(
        u32(0x3152514D, 4, 4, 4, 1, 0, 3, 3)
        + f32(*[x for row in book for x in row])
        + bytes(x for j in range(4) for x in (j, 0, 0, 0))
        + u32(0, 3, 6, 9, 12)
        + u32(*neighbors)
    )
    payload = root / "toy.mvsq"
    raw = u32(0x3153514D, 4, 96, 4, 0, 0, 0, 0) + u32(0, 24, 48, 72, 96) + u32(*range(96))
    raw += f32(*([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] * 4))
    raw += bytes((128 - len(raw) % 128) % 128)
    values = [c * 50 + j for c in range(4) for j in range(24)]
    raw += bytes(v for x in values for v in (x, 0, 0, 0))
    payload.write_bytes(raw)
    query = root / "query.fvecs"
    test = [2, 55, 100, 151]
    query.write_bytes(b"".join(u32(4) + f32(x, 0, 0, 0) for x in test))
    truth = root / "truth.ivecs"
    truth.write_bytes(
        b"".join(u32(10, *sorted(range(96), key=lambda v: ((values[v] - x) ** 2, v))[:10]) for x in test)
    )
    cv = root / "toy.cv"
    cv.write_text("MV_CV1 2 1 1 4 1\n1e30 1 1 4\n")
    out = root / "per_query.csv"
    env = {
        **os.environ,
        "CALC_PAPER_ROUTE": str(route),
        "CALC_PAPER_SQ": str(payload),
        "CALC_PAPER_CV": str(cv),
        "CALC_EXP_QUERY_FILE": str(query),
        "CALC_EXP_GT_FILE": str(truth),
        "CALC_PAPER_DETAILS": str(out),
        "CALC_PAPER_MODE": "cpu",
        "CALC_PAPER_TRACE": "",
        "CALC_PAPER_CLIP_OFFSET": "0",
        "CALC_EXP_BATCH_SIZE": "2",
        "CALC_EXP_QUERY_OFFSET": "0",
        "CALC_EXP_QUERY_LIMIT": "4",
        "CALC_EXP_WARMUP_QUERIES": "0",
    }
    run = subprocess.run([exe], env=env, text=True, capture_output=True, check=True)
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(r["hits10"] == "10" and r["hit1"] == "1" for r in rows), run.stdout
    assert all(
        r["probes"] == "2" and r["scanned"] == "48" and r["rounds"] == "2" and r["stop"] == "stable"
        for r in rows
    ), rows
    audit = root / "neighbor_audit.csv"
    run = subprocess.run(
        [exe],
        env={**env, "CALC_PAPER_AUDIT_NEIGHBORS": str(audit)},
        text=True,
        capture_output=True,
        check=True,
    )
    with audit.open() as f:
        neighbors = list(csv.DictReader(f))
    assert len(neighbors) == 40 and all(r["stage"] == "returned" for r in neighbors), run.stdout
    run = subprocess.run(
        [exe], env={**env, "CALC_PAPER_DIRECT": "1"}, text=True, capture_output=True, check=True
    )
    with out.open() as f:
        direct = list(csv.DictReader(f))
    assert all(r["hits10"] == "10" and r["reranked"] == r["scanned"] == "48" for r in direct), run.stdout
    assert all(a[f"id{i}"] == b[f"id{i}"] for a, b in zip(rows, direct) for i in range(10)), run.stdout
    cv.write_text("MV_CV1 2 1 1 4 2\n0.1 1 1 1\n1e30 2 1 2\n")
    run = subprocess.run([exe], env=env, text=True, capture_output=True)
    assert run.returncode != 0 and "Non-monotone CV" in run.stderr, run
    print(
        "PASS PQ routing, SQ8 reconstruction, CV expansion/stability, direct L2 parity, truth audit, monotonicity"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="test-paper-mobilevec-") as folder:
        check(str(Path(sys.argv[1]).resolve()), Path(folder))
