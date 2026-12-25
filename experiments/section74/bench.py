import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import sys
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "calculator/scripts"))
sys.path.insert(0, str(root / "tools"))
from run_paper_mobilevec import run
import prepare_section74 as device

DSP_MODES = {"serial": "serial", "double": "double", "shards": "serial", "shards_double": "double"}
DIRECT = ("direct", "direct_policy", "scalar_direct")
CPU = ("scalar", "neon", "fused", "fast", "bounded", "local", "replay")
VARIANTS = (*DIRECT, "eq17", "weighted", *CPU, *DSP_MODES)


def prepare(args, run_id):
    device.deploy(args.serial, device.shared_files(args.dataset, args.budget), False)
    work = f"{device.WORK}/{run_id}"
    device.adb(args.serial, "shell", "mkdir", "-p", work)
    locations = {}
    files = {}
    for name in args.variants:
        app = {"scalar_direct": "scalar", "shards_double": "shards"}.get(name, name)
        if app in CPU:
            binaries = {"calculator": root / "build/variants" / app / "calculator"}
        elif app == "shards":
            binaries = {"calculator": root / "build/android-shards/ship/calculator", **device.LIBRARIES}
        else:
            locations[name] = device.RUNTIME
            continue
        locations[name] = f"{work}/{app}"
        files.update({f"{locations[name]}/{file}": path for file, path in binaries.items()})
    if files:
        device.deploy(args.serial, files, True)
    return locations, work


def validate(config, variant, row):
    with (config.output / row["details"]).open() as fp:
        details = list(csv.DictReader(fp))
    assert row["mode"] == config.mode and int(row["batch"]) == 1
    assert int(row["direct_l2"]) == config.direct
    assert int(row["clip_offset"]) == config.clip_offset
    assert len(details) == config.n
    if config.mode != "cpu":
        assert int(row["dsp_candidates"]) == sum(int(r["scanned"]) for r in details)
        assert int(row["dsp_batches"]) == sum(int(r["rounds"]) for r in details)
        assert float(row["hvx_ms"]) > 0 and int(row["prefetch"]) == 1
    if variant.startswith("shards"):
        assert 0 < int(row["dsp_shards"]) <= 4 * int(row["dsp_batches"])
    if variant in ("bounded", "local"):
        assert int(row["l2_reused"]) + int(row["l2_executed"]) == sum(
            int(r["reranked"]) for r in details
        )
        assert int(row["guard_verified"]) == (int(row["guard_scanned"]) if config.verify else 0)
    keys = (
        "qid",
        "probes",
        "scanned",
        "reranked",
        "rounds",
        "hits10",
        "hit1",
        "stop",
        *(f"id{i}" for i in range(10)),
    )
    return [tuple(item[key] for key in keys) for item in details]


def measure(args, dataset, budget, variant, iteration, references):
    direct = variant in DIRECT
    scoring = "direct" if variant == "direct_policy" else "weighted"
    offset, n = (2000, 128) if dataset == "sift" else (200, 64)
    verify = iteration < 0
    if verify and variant not in ("bounded", "local"):
        n = 3
    config = SimpleNamespace(
        dataset=dataset,
        output=args.output,
        serial=args.serial,
        device_dir=device.BUNDLE,
        fixture=device.FIXTURE,
        runtime=args.locations[variant],
        results_dir=args.work,
        batch=1,
        offset=offset,
        clip_offset=not direct and variant != "eq17",
        n=n,
        warmup=0 if verify else 16,
        verify=verify,
        prefetch=True,
        label=f"{budget}_{variant}",
        policy=device.policy_name(dataset, scoring, budget),
        mode=DSP_MODES.get(variant, "cpu"),
        direct=direct,
        batch_events=iteration == 0 or variant == "replay",
    )
    row = dict(budget=budget, variant=variant, policy=config.policy, **run(config, iteration))
    key = (config.policy, config.direct, config.clip_offset)
    observed = validate(config, variant, row)
    if not verify and references.setdefault(key, observed) != observed:
        raise RuntimeError(
            f"Candidate counts or top-10 results changed for {dataset} {budget} {variant}"
        )
    path = args.output / f"{dataset}_{budget}_{variant}_r{iteration}.csv"
    with path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(dataset, budget, variant, iteration, row["mean_response_ms"], row["r10"], flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run paired CPU and DSP candidate filtering experiments."
    )
    parser.add_argument("variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    parser.add_argument("--dataset", action="append", choices=device.DATASETS)
    parser.add_argument("--budget", action="append", choices=device.BUDGETS)
    parser.add_argument(
        "--repeats", type=int, default=3, help="Timed iterations after the instrumented pass."
    )
    args = parser.parse_args()
    if not args.serial:
        parser.error("Select a test device with --serial or ANDROID_SERIAL")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if "replay" in args.variants and (args.repeats != 3 or args.budget == ["cv"]):
        parser.error("Replay requires a fixed budget and three iterations")
    args.dataset = list(dict.fromkeys(args.dataset or device.DATASETS))
    args.budget = list(dict.fromkeys(args.budget or device.BUDGETS))
    args.variants = list(dict.fromkeys(args.variants))
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    args.output = device.OUT / "device" / run_id
    args.locations, args.work = prepare(args, run_id)
    args.output.mkdir(parents=True)
    print(args.output, flush=True)
    for ds in args.dataset:
        for budget in args.budget:
            references = {}
            modes = [x for x in args.variants if x != "replay" or budget == "fixed"]
            for name in modes:
                if name in DSP_MODES or name in ("bounded", "local", "fast"):
                    measure(args, ds, budget, name, -1, references)
            for i in range(args.repeats + 1):
                for name in modes if i % 2 == 0 else modes[::-1]:
                    if i or name != "replay":
                        measure(args, ds, budget, name, i, references)


if __name__ == "__main__":
    main()
