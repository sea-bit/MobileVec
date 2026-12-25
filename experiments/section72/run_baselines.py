import argparse
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = "/data/local/tmp/mobilevec/data"
STORAGE = "/data/local/tmp/mobilevec/indexes"
IVF = {
    "sift": ("4,10,20,30,64", "4,10,20,30,64", "4,10,20,30,64"),
    "word2vec": ("4,10,20,40,80", "10,25,50,75,150", "4,10,20,40,80"),
    "msong": ("2,5,10,20,30", "2,5,10,15,30", "2,5,10,20,30"),
    "gist": ("10,25,100", "10,25,45,80", "10,25,45,100"),
}
HNSW = {
    "sift": "40,80,100,120,160,200,300",
    "word2vec": "500,2000,4000,8000,10000,15000",
    "msong": "40,50,60,80,100,150",
    "gist": "100,300,500,800,1000,1300",
}
METHODS = ("flat", "pq", "sq8", "hnsw")


def command(args):
    dataset, method = args.name.split("_")
    fixture = args.fixture.rstrip("/")
    storage = args.storage.rstrip("/")
    folder = f"{fixture}/{dataset}"
    sift = dataset == "sift"
    offset, count = (2000, 8000) if sift else (200, 800)
    query = f"{folder}/{dataset}_query.fvecs"
    truth = f"{folder}/{dataset}_groundtruth.ivecs"
    run = ["taskset", args.cpu_mask]
    if method == "hnsw":
        spec = "M128_efc2000" if dataset == "word2vec" else "M16_efc200"
        index = f"{folder}/sift1m_M16_ef200.bin" if sift else f"{storage}/hnsw_{dataset}_{spec}.bin"
        return run + [
            args.runner or f"{fixture}/bin/hnsw_search_arm64",
            "--section-7-2",
            "--index",
            args.index or index,
            "--dataset",
            dataset,
            "--query",
            query,
            "--groundtruth",
            truth,
            "--query-offset",
            str(offset),
            "--max-queries",
            str(count),
            "--warmup-queries",
            "128",
            "--ef-search-list",
            args.grid or HNSW[dataset],
            "--threads",
            "1",
            "--topk",
            "10",
        ]
    index = f"{storage}/{dataset}_{method}.faiss"
    if sift:
        index = f"{fixture}/ivf/{method}.faiss"
    elif dataset == "gist" and method == "pq":
        index = f"{fixture}/ivf/gist_pq.faiss"
    neon = sift and method == "sq8"
    runner = f"{fixture}/ivf/sec72_ivf_faiss" + ("-sq8-neon" if neon else "")
    repeats = 3 if sift and method != "sq8" else 1
    run += [
        args.runner or runner,
        dataset,
        args.index or index,
        query,
        truth,
        args.grid or IVF[dataset][METHODS.index(method)],
        "--warmup",
        "128",
        "--offset",
        str(offset),
        "--limit",
        str(count),
        "--repeats",
        str(repeats),
    ]
    if method != "flat":
        base = f"{folder}/{dataset}_base.fvecs"
        rerank = 100 if method == "sq8" else 1000 if dataset in ("sift", "msong") else 10000
        run += ["--base", args.base or base, "--rerank", str(rerank)]
    return run


def main():
    parser = argparse.ArgumentParser(description="Run one Android IVF or HNSW parameter sweep.")
    parser.add_argument("name", choices=[f"{ds}_{m}" for ds in IVF for m in METHODS])
    parser.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    parser.add_argument("--fixture", default=FIXTURE)
    parser.add_argument("--storage", default=STORAGE)
    parser.add_argument("--index", help="Path to the index on the device")
    parser.add_argument("--base", help="Path to the original vectors used in reranking")
    parser.add_argument("--runner", help="Path to the Android executable")
    parser.add_argument("--grid", help="Comma-separated nprobe or efSearch values")
    parser.add_argument("--cpu-mask", default="40")
    parser.add_argument("--out", type=Path, default=ROOT / "out/section72")
    parser.add_argument("--run", action="store_true", help="Execute the printed command")
    args = parser.parse_args()
    adb = ["adb"] + (["-s", args.serial] if args.serial else [])
    cmd = adb + ["shell", shlex.join(command(args))]
    print(shlex.join(cmd), flush=True)
    if args.run:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"{args.name}.csv"
        if path.exists():
            parser.error(f"{path} already exists. Select a new --out directory.")
        output = subprocess.check_output(cmd)
        with path.open("xb") as stream:
            stream.write(output)


if __name__ == "__main__":
    main()
