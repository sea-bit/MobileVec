import csv
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def check_search(command, expected):
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    rows = list(csv.DictReader(result.stdout.splitlines()))
    if len(rows) != 1:
        raise ValueError(result.stdout)
    row = rows[0]
    if int(row["nquery"]) != expected or any(
        float(row[key]) != 1.0 for key in ("recall_at_1", "recall_at_10")
    ):
        raise ValueError(result.stdout)


def run(builder, search, ivf, folder):
    base = folder / "base.fvecs"
    query = folder / "query.fvecs"
    truth = folder / "truth.ivecs"
    index = folder / "test.hnsw"
    values = list(range(24))
    queries = [1.25, 11.75, 20.25]
    for path, coords in ((base, values), (query, queries)):
        path.write_bytes(b"".join(struct.pack("<I4f", 4, x, 0, 0, 0) for x in coords))
    truth.write_bytes(
        b"".join(
            struct.pack("<I10I", 10, *sorted(values, key=lambda v: (v - x) ** 2)[:10]) for x in queries
        )
    )
    common = ["--dataset", "toy", "--query", query, "--groundtruth", truth, "--topk", "10"]
    subprocess.run(
        [
            builder,
            "--base",
            base,
            "--index",
            index,
            "--dataset",
            "toy",
            "--M",
            "16",
            "--ef-construction",
            "32",
            "--threads",
            "1",
        ],
        check=True,
    )
    check_search(
        [search, *common, "--index", index, "--ef-search-list", "32", "--threads", "1", "--section-7-2"],
        len(queries),
    )
    check_search(
        [
            ivf,
            *common,
            "--base",
            base,
            "--nlist",
            "2",
            "--nprobe-list",
            "2",
            "--top-candidates",
            str(len(values)),
        ],
        len(queries),
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="mobilevec-baselines-") as tmp:
        run(*sys.argv[1:], Path(tmp))
