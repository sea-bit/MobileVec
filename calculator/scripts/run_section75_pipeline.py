#!/usr/bin/env python3

import os
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import subprocess
import time
from types import SimpleNamespace

from run_section74_cv import dump, fixed, SPECS
from run_paper_mobilevec import run

TARGETS = {
    "sift": (0.94, 0.96, 0.97, 0.98, 0.985, 0.9905),
    "word2vec": (0.95, 0.97, 0.98, 0.99, 0.993, 0.9956),
    "msong": (0.90, 0.93, 0.95, 0.965, 0.975, 0.988),
    "gist": (0.95, 0.975, 0.98, 0.99, 0.993, 0.996),
}
BATCHES = {"sift": 4, "word2vec": 1, "msong": 4, "gist": 1}
MODES = {
    "cpu_only": ("cpu", False),
    "dsp_serial_no_prefetch": ("serial", False),
    "dsp_serial_prefetch": ("serial", True),
    "dsp_double_prefetch": ("double", True),
}


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def overlap(a, b):
    a, b = sorted(a), sorted(b)
    i = j = 0
    ov = 0.0
    while i < len(a) and j < len(b):
        x, y = a[i]
        z, w = b[j]
        ov += max(0, min(y, w) - max(x, z))
        if y < w:
            i += 1
        else:
            j += 1
    return ov


def phases(log, raw_path):
    def number_event(r):
        return {k: float(v) for k, v in r.items()}

    e = sorted(map(number_event, rows(raw_path / log["events"])), key=lambda v: v["batch_id"])
    if [int(x["batch_id"]) for x in e] != list(range(1, len(e) + 1)):
        raise RuntimeError("Missing/duplicate batch event")
    if sum(int(x["active_queries"]) for x in e) != int(log["queries"]):
        raise RuntimeError("Timing needs exactly one round per query")
    for x in e:
        assert x["route_start"] <= x["route_end"] <= x["prep_start"] <= x["prep_end"] <= x["submit"]
        assert x["submit"] <= x["rpc_start"] <= x["rpc_end"] <= x["post_start"] <= x["post_end"]
    wall = float(log["window_end"]) - float(log["window_start"])
    assert abs(wall - float(log["wall_ms"])) < 1e-4
    dsp = log["mode"] != "cpu"
    mp = lambda col: mean(x[col] for x in e)
    duration = lambda s, t: mp(t) - mp(s)
    rpc = duration("rpc_start", "rpc_end")
    out = dict(
        batches=len(e),
        route_ms_per_batch=duration("route_start", "route_end"),
        read_pack_ms_per_batch=mp("read_pack_ms"),
        quant_ms_per_batch=mp("quant_ms"),
        prep_other_ms_per_batch=duration("prep_start", "prep_end")
        - mp("read_pack_ms")
        - mp("quant_ms"),
        cpu_absdiff_ms_per_batch=rpc if not dsp else "",
        rpc_ms_per_batch=rpc if dsp else "",
        dsp_worker_ms_per_batch=mp("dsp_worker_ms") if dsp else "",
        rpc_minus_worker_ms_per_batch=rpc - mp("dsp_worker_ms") if dsp else "",
        cpu_weight_select_ms_per_batch=mp("weighted_ms") + mp("selection_ms"),
        cpu_l2_topk_ms_per_batch=mp("l2_ms") + mp("topk_ms"),
        host_explicit_wait_ms_per_batch=duration("wait_start", "wait_end") if dsp else "",
        host_sync_or_wait_ms_per_batch=(
            rpc if log["mode"] == "serial" else duration("wait_start", "wait_end")
        )
        if dsp
        else "",
        wall_ms_per_batch=wall / len(e),
    )
    if dsp:
        rpc_windows = [(x["rpc_start"], x["rpc_end"]) for x in e]
        before = [(x["route_start"], x["prep_end"]) for x in e]
        after = [(x["post_start"], x["post_end"]) for x in e]
        fill = e[0]["rpc_start"] - float(log["window_start"])
        drain = float(log["window_end"]) - e[-1]["rpc_end"]
        out.update(
            read_route_prep_overlap_rpc_ms_per_batch=overlap(rpc_windows, before) / len(e),
            post_overlap_rpc_ms_per_batch=overlap(rpc_windows, after) / len(e),
            fill_ms=fill,
            drain_ms=drain,
            fill_drain_ms_per_batch=(fill + drain) / len(e),
        )
    else:
        out.update(
            read_route_prep_overlap_rpc_ms_per_batch="",
            post_overlap_rpc_ms_per_batch="",
            fill_ms="",
            drain_ms="",
            fill_drain_ms_per_batch="",
        )
    return out


def key_results(path):
    return [
        (
            r["qid"],
            r["probes"],
            r["scanned"],
            r["reranked"],
            r["hits10"],
            *[r[f"id{i}"] for i in range(10)],
        )
        for r in rows(path)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sec74", type=Path, required=True)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL"),
        required=not os.environ.get("ANDROID_SERIAL"),
    )
    p.add_argument("--remote", default="/data/local/tmp/mobilevec/section75")
    p.add_argument("--device-dir", default="/data/local/tmp/mobilevec/paper")
    p.add_argument("--fixture", default="/data/local/tmp/mobilevec/data")
    p.add_argument("--datasets", nargs="+", choices=SPECS, default=list(SPECS))
    p.add_argument("--sift-n", type=int, default=256)
    p.add_argument("--other-n", type=int, default=128)
    p.add_argument("--warm", type=int, default=32)
    p.add_argument("--reference-repeats", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    raw = a.out / "raw"
    pol = a.out / "policies"
    raw.mkdir(parents=True, exist_ok=True)
    pol.mkdir(exist_ok=True)
    adb = ["adb", "-s", a.serial]
    invoke = lambda *cmd: subprocess.run(adb + list(cmd), check=True)
    invoke("shell", f"mkdir -p {a.remote}/bin {a.remote}/results")
    invoke("shell", f"cp {a.device_dir}/bin/libcalculator*.so {a.remote}/bin/")
    invoke("push", str(a.build), f"{a.remote}/bin/calculator")
    configs = []
    all_phases = []
    existing = {}
    if a.resume and (a.out / "devices_raw.csv").is_file():
        for q in rows(a.out / "devices_raw.csv"):
            existing[q["dataset"], int(q["probes"]), q["configuration"], int(q["repeat"])] = q
    for ds in a.datasets:
        start, _, _, _, ef = SPECS[ds]
        n = a.sift_n if ds == "sift" else a.other_n
        grid = [
            (int(x["budget"]), float(x["recall"]))
            for x in rows(a.sec74 / "policies" / f"{ds}_weighted_fixed_grid.csv")
        ]
        m = {
            t: next((x for x in grid if x[1] >= t), max(grid, key=lambda x: (x[1], -x[0])))
            for t in TARGETS[ds]
        }
        reference = m[min(m, key=lambda t: abs(t - 0.98))][0]
        args = SimpleNamespace(
            dataset=ds,
            output=raw,
            serial=a.serial,
            device_dir=a.device_dir,
            fixture=a.fixture,
            runtime=f"{a.remote}/bin",
            results_dir=f"{a.remote}/results",
            batch=BATCHES[ds],
            offset=start,
            clip_offset=True,
            batch_events=True,
        )
        checked = {}
        for budget in sorted({x[0] for x in m.values()}):
            policy = f"sec75_{ds}_{budget}"
            f = pol / f"{policy}.cv"
            fixed(f, ef, budget)
            invoke("push", str(f), f"{a.device_dir}/index/{policy}.cv")
            args.policy = policy
            expected = None
            for mode, (execmode, pre) in MODES.items():
                args.mode = execmode
                args.prefetch = pre
                if mode != "cpu_only" and mode not in checked:
                    args.label = f"{mode}_p{budget}_absdiff_verify"
                    args.n = 4
                    args.warmup = 0
                    args.verify = True
                    probe = run(args, 1)
                    assert int(probe["prefetch"]) == int(pre)
                    checked[mode] = probe["details"]
                args.n = n
                args.warmup = a.warm
                args.verify = False
                args.label = f"{mode}_p{budget}"
                for rep in range(1, 1 + (a.reference_repeats if budget == reference else 1)):
                    if rep > 1:
                        time.sleep(1)
                    prior = existing.get((ds, budget, mode, rep))
                    if prior is not None:
                        assert int(prior["queries"]) == n and int(prior["batch"]) == args.batch
                        log = prior
                    else:
                        log = run(args, rep)
                    assert int(log["prefetch"]) == int(pre)
                    current = key_results(raw / log["details"])
                    if expected is None:
                        expected = current
                    elif expected != current:
                        raise RuntimeError(f"Inconsistent results: {ds} {budget} {mode} {rep}")
                    data = phases(log, raw)
                    common = dict(dataset=ds, probes=budget, configuration=mode, repeat=rep)
                    configs.append(dict(**common, **{k: v for k, v in log.items() if k not in common}))
                    all_phases.append(dict(**common, **data))
                    print(ds, budget, mode, rep, log["r10"], log["amortized_ms"], flush=True)
                    dump(a.out / "devices_raw.csv", configs)
                    dump(a.out / "batch_timings.csv", all_phases)
        (a.out / f"{ds}_diff_verification.json").write_text(json.dumps(checked, indent=2) + "\n")


if __name__ == "__main__":
    main()
