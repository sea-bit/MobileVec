#!/usr/bin/env python3

import argparse
import csv
from fractions import Fraction
from pathlib import Path
import shutil

DATA = {"sift": 4, "word2vec": 2, "msong": 2, "gist": 1}


def scaled(source, dest, factor):
    head, *bins = source.read_text().splitlines()
    _, _, _, _, ef, n = head.split()
    ef = int(ef)
    assert int(n) == len(bins)
    f = Fraction(factor)
    budget = lambda x: max(1, (2 * int(x) * f.numerator + f.denominator) // (2 * f.denominator))
    out = []
    for row in bins:
        boundary, n0, step, nmax = row.split()
        hi = min(ef, budget(nmax))
        lo = min(hi, budget(n0))
        out.append(f"{boundary} {lo} {budget(step)} {hi}")
    dest.write_text(head + "\n" + "\n".join(out) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Scale calibrated CV budgets for a device sweep.")
    parser.add_argument(
        "calibrated", type=Path, help="Directory containing DATASET.cv or DATASET_clip.cv"
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--datasets", choices=DATA, nargs="+", default=list(DATA))
    parser.add_argument("--modes", choices=("eq17", "clip"), nargs="+", default=["eq17"])
    parser.add_argument("--factors", nargs="+", help="Positive budget multipliers")
    args = parser.parse_args()
    policies = args.out / "policies"
    policies.mkdir(exist_ok=True, parents=True)
    extra = {
        "sift": ("0.2", "0.55", "0.85"),
        "gist": ("0.2", "0.55", "0.85"),
        "msong": ("0.2", "1.25", "1.5"),
        "word2vec": ("1.5", "2", "3"),
    }
    rows = []
    for ds in args.datasets:
        for mode in args.modes:
            source = args.calibrated / (ds + ("_clip" if mode == "clip" else "") + ".cv")
            if not source.is_file():
                parser.error(f"Calibrate {source} before generating a sweep")
            prefix = f"{ds}_{mode}"
            factors = ("0.50", "2.50") if (ds, mode) == ("word2vec", "eq17") else ("0.40", "0.70")
            if mode == "eq17":
                factors += extra[ds]
            for k, factor in enumerate(["1", *(args.factors or factors)]):
                if Fraction(factor) <= 0:
                    parser.error("Budget multipliers must be positive")
                name = f"{prefix}_p{k}" if k else f"{prefix}_ref"
                target = policies / f"{name}.cv"
                if k:
                    scaled(source, target, factor)
                else:
                    shutil.copyfile(source, target)
                rows.append(
                    dict(
                        dataset=ds,
                        implementation=mode,
                        batch=DATA[ds],
                        role=f"point{k}" if k else "reference",
                        policy=name,
                        budget_factor=factor,
                    )
                )
    with (args.out / "operating-points.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
