#!/usr/bin/env python3

import argparse
import csv
import os
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[2]
BUDGETS = {
    "sift": (128, 256, 512, 704, 832, 1024, 1536, 2560),
    "word2vec": (192, 336, 480, 672, 1056, 1536, 2048, 3072),
    "msong": (24, 48, 72, 88, 96, 168, 240, 1024),
    "gist": (96, 192, 240, 288, 336, 432, 576, 864),
}
ENCODINGS = {
    "Float32": "float32.mvpay",
    "Global-SQ8": "global_sq8.mvpay",
    "Cluster-SQ8": "cluster_sq8.mvsq",
}


class Device:
    def __init__(self, dataset, serial):
        self.dataset = dataset
        self.remote = f"/data/local/tmp/mobilevec/section73/{dataset}"
        self.adb = ["adb", "-s", serial]

    def shell(self, *cmd):
        return subprocess.check_output(self.adb + ["shell", shlex.join(list(map(str, cmd)))], text=True)

    def measure(self, out, budget, offset, count, warmup, repeats, route="pq_pruned"):
        out.mkdir(parents=True, exist_ok=True)
        device = self.remote
        query = f"{device}/{self.dataset}_query.fvecs"
        truth = f"{device}/{self.dataset}_groundtruth.ivecs"
        fixed = f"{device}/fixed.bin"
        exe = ["taskset", "40", f"{device}/section73_payload"]
        self.shell(*exe, "routes", f"{device}/{route}_route.mvroute", query, fixed, budget, budget)
        pattern = None
        for label, path in ENCODINGS.items():
            if route != "pq_pruned" and label != "Cluster-SQ8":
                continue
            name = f"{route}_{Path(path).stem}"
            stem = f"{device}/{name}"
            response = self.shell(
                *exe,
                "bench",
                f"{device}/{path}",
                fixed,
                query,
                truth,
                offset,
                count,
                warmup,
                repeats,
                stem,
            )
            rows = list(csv.DictReader(response.splitlines()))
            assert len(rows) == repeats
            for i, row in enumerate(rows, 1):
                assert row["encoding"] == label and int(row["budget"]) == budget
                assert int(row["queries"]) == count and int(row["repeat"]) == i
                detail = out / f"{name}_r{i}.csv"
                subprocess.run(self.adb + ["pull", f"{stem}_r{i}.csv", str(detail)], check=True)
                with detail.open() as f:
                    records = list(csv.DictReader(f))
                assert [int(r["qid"]) for r in records] == list(range(offset, offset + count))
                recall = sum(int(r["hits10"]) for r in records) / (count * 10)
                assert abs(recall - float(row["recall_at_10"])) < 1e-7
                scans = [(r["scanned"], r["reranked"]) for r in records]
                if pattern is None:
                    pattern = scans
                assert scans == pattern, "Fixed-route scan lengths differ"
                print(self.dataset, route, budget, label, i, recall, row["mean_ms"], flush=True)
            (out / f"{name}.csv").write_text(response)


def arguments(parser):
    parser.add_argument("dataset", choices=BUDGETS, nargs="?", default="sift")
    parser.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL"),
        required=not os.environ.get("ANDROID_SERIAL"),
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--queries", type=int)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)


def configure(parser, args):
    args.out = args.out or ROOT / "out/section73" / args.dataset
    args.offset = 2000 if args.dataset == "sift" else 200
    if args.queries is None:
        args.queries = args.offset * 4
    if args.queries <= 0 or args.repeats <= 0 or not 0 <= args.warmup <= args.offset:
        parser.error("Invalid query count, repeat count or warmup")
    return Device(args.dataset, args.serial)


def main():
    parser = argparse.ArgumentParser(description="Measure three encodings on a shared fixed route.")
    arguments(parser)
    parser.add_argument("--budget", type=int, default=1024)
    args = parser.parse_args()
    device = configure(parser, args)
    if args.budget <= 0:
        parser.error("The probe budget must be positive")
    device.measure(
        args.out / f"p{args.budget}", args.budget, args.offset, args.queries, args.warmup, args.repeats
    )


if __name__ == "__main__":
    main()
