#!/usr/bin/env python3

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np


def read(files, nq):
    records = []
    for source in files:
        with source.open() as f:
            records.extend(csv.DictReader(f))
    rows = sorted(records, key=lambda r: (int(r["qid"]), int(r["probes"])))
    budget = sorted({int(r["probes"]) for r in rows})
    if not budget or len(rows) != nq * len(budget):
        raise ValueError(f"incomplete trace: {len(rows)} rows for {nq} queries")
    if not np.array_equal(np.array([int(r["qid"]) for r in rows]).reshape(nq, -1)[:, 0], np.arange(nq)):
        raise ValueError("calibration must be exactly the first nq queries")
    number = lambda k: np.array([int(r[k]) for r in rows]).reshape(nq, -1)
    if not np.all(number("probes") == budget):
        raise ValueError("traces do not share one probe grid")
    cv = np.array([float(r["cv"]) for r in rows]).reshape(nq, -1)
    if not np.all(cv == cv[:, :1]):
        raise ValueError("CV changed within a query trace")
    return (
        np.array(budget),
        cv[:, 0],
        number("scanned"),
        number("hits10"),
        np.stack([number(f"id{i}") for i in range(10)], axis=-1),
    )


def fit(budget, cv, scanned, hits, ids, floors, eta, patience, cap_steps, allow_below):
    n, ngrid = scanned.shape
    boundaries = np.quantile(cv, [0.25, 0.5, 0.75])
    if not np.all(np.diff(boundaries) > 0):
        raise ValueError("CV quantiles have ties")
    which = np.searchsorted(boundaries, cv, side="right")
    meets = {}
    for i in range(ngrid):
        for j in range(i + 1, ngrid):
            a, b = ids[:, i], ids[:, j]
            meets[i, j] = (np.any(a[:, :, None] == b[:, None, :], axis=2) & (a != 2**32 - 1)).sum(
                axis=1
            ) >= eta * 10
    choices = [dict() for _ in range(4)]
    ar = np.arange(n)
    for lo, hi, step in itertools.product(range(ngrid), range(ngrid), range(1, cap_steps + 1)):
        if hi < lo or (hi == lo and step != 1):
            continue
        final = np.full(n, hi)
        rounds = np.ones(n, dtype=int)
        still = np.ones(n, dtype=bool)
        streak = np.zeros(n, dtype=int)
        j = lo
        while j < hi and still.any():
            k = min(j + step, hi)
            rounds[still] += 1
            streak = np.where(meets[j, k], streak + 1, 0)
            end = still & (streak >= patience)
            final[end] = k
            still[end] = False
            j = k
        h = hits[ar, final]
        s = scanned[ar, final]
        for q, store in enumerate(choices):
            select = which == q
            if not select.any():
                raise ValueError("calibration interval without queries")
            row = {
                "initial": int(budget[lo]),
                "step": int(step * (budget[1] - budget[0])),
                "maximum": int(budget[hi]),
                "recall": float(h[select].mean() / 10),
                "mean_scanned": float(s[select].mean()),
                "mean_probes": float(budget[final[select]].mean()),
                "mean_rounds": float(rounds[select].mean()),
                "ncal": int(select.sum()),
            }
            prev = store.get((lo, hi, step))
            assert prev is None
            store[lo, hi, step] = row
    for floor in [*floors, *([None] if allow_below else [])]:
        feasible = [
            [(key, v) for key, v in c.items() if floor is None or v["recall"] + 1e-12 >= floor]
            for c in choices
        ]

        def objective(v):
            return (
                0 if floor is not None else -v["recall"] * v["ncal"],
                v["mean_scanned"] * v["ncal"],
                v["mean_rounds"] * v["ncal"],
            )

        stage = {key: (objective(v), [v]) for key, v in feasible[0]}
        for group in feasible[1:]:
            nxt = {}
            for key, v in group:
                best = min(
                    (r for (lo, hi, _), r in stage.items() if lo >= key[0] and hi >= key[1]),
                    key=lambda r: r[0],
                    default=None,
                )
                if best is not None:
                    nxt[key] = (tuple(a + b for a, b in zip(best[0], objective(v))), best[1] + [v])
            stage = nxt
        if stage:
            best = min(stage.values(), key=lambda r: r[0])[1]
            return boundaries, floor, best
    maxima = [round(max(x["recall"] for x in c.values()), 5) for c in choices]
    raise ValueError(f"no monotone policy at any requested floor; best per-bin recall {maxima}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, nargs="+", required=True)
    ap.add_argument("--queries", type=int, required=True)
    ap.add_argument("--ef", type=int, required=True)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.99, 0.9875, 0.985, 0.9825, 0.98])
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--eta", type=float, default=0.9)
    ap.add_argument("--max-step-multiples", type=int, default=4)
    ap.add_argument(
        "--allow-below",
        action="store_true",
        help="If the target is unreachable, export a clearly flagged best-recall diagnostic policy",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    budget, cv, scanned, hits, ids = read(args.traces, args.queries)
    if len(budget) < 2 or len(set(np.diff(budget))) != 1 or budget[0] != budget[1] - budget[0]:
        raise ValueError("expected a fixed-increment probe grid starting at one increment")
    boundaries, floor, bins = fit(
        budget,
        cv,
        scanned,
        hits,
        ids,
        args.levels,
        args.eta,
        args.patience,
        args.max_step_multiples,
        args.allow_below,
    )
    upper = list(map(float, boundaries)) + [1e30]
    with args.out.open("w") as f:
        f.write(f"MV_CV1 {args.r} {args.patience} {args.eta} {args.ef} {len(bins)}\n")
        for b, u in zip(bins, upper):
            f.write(f"{u:.12g} {b['initial']} {b['step']} {b['maximum']}\n")
    if floor is None:
        print("Calibration target unreachable. Saved the best available policy.", flush=True)
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
