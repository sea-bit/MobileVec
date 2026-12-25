#!/usr/bin/env python3

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess

import faiss
import numpy as np

from run_section74_cv import dump, ROOT, SPECS

SEED = 20261202
METHODS = {
    "insert_ratios": ("insert", ("full_rebuild", "full_local")),
    "batch10": ("mixed", ("full_rebuild", "immediate", "buffer_only", "full_local")),
    "longitudinal": ("mixed", ("immediate", "batch_payload", "full_local", "full_rebuild", "hnswlib")),
}
M = {"sift": 16, "word2vec": 12, "msong": 12, "gist": 24}
UPDATE = (
    "round",
    "cumulative_update_ratio",
    "deletes",
    "inserts",
    "live_items",
    "visible_ms",
    "durable_ms",
    "payload_bytes",
    "router_or_snapshot_bytes",
    "wal_bytes",
    "affected_clusters",
    "payload_only_actions",
    "routing_repair_actions",
    "topology_actions",
    "foreground_operation_ms",
    "payload_encode_ms",
    "graph_compute_ms",
    "storage_ms",
    "concurrent_queries",
    "concurrent_p95_ms",
    "reader_core",
)
EVAL = (
    "round",
    "query_policy",
    "recall1",
    "recall10",
    "avg_scanned",
    "p95_ms",
    "calibration_ms",
    "fixed_probe_or_hnsw_ef",
)
CV_ROWS = (
    "round",
    "query_policy",
    "calibration_ms",
    "calibration_recall10",
    "fixed_calibration_recall10",
    "fixed_probes",
    "cv_q25",
    "cv_q50",
    "cv_q75",
    *(f"q{i}_{key}" for i in range(1, 5) for key in ("initial", "step", "max")),
)
CLUSTERS = (
    "round",
    "cluster",
    "before_items",
    "after_items_before_split",
    "centroid_drift",
    "action",
    "reason",
    "sibling",
)


def configs():
    return (
        [("insert_ratios", f"{p:02d}pct") for p in (5, 10, 20)]
        + [("batch10", name) for name in ("insert", "delete", "mixed")]
        + [("longitudinal", name) for name in ("uniform", "concentrated", "drift")]
    )


def map_v(path):
    dim = int(np.fromfile(path, dtype="<i4", count=1)[0])
    return np.memmap(path, mode="r", dtype="<f4").reshape(-1, dim + 1)[:, 1:]


def lc_truth(x, queries, live):
    ref = np.ascontiguousarray(x[live])
    index = faiss.IndexFlatL2(ref.shape[1])
    index.add(ref)
    _, candidates = index.search(queries, 32)

    gt = []
    for i, rows in enumerate(candidates):
        ids = live[rows]
        diff = x[ids].astype("float64") - queries[i]
        dist = np.einsum("ij,ij->i", diff, diff)
        gt.append(ids[np.lexsort((ids, dist))[:10]])
    return np.asarray(gt, dtype="<u4")


def prepare_dataset(a, ds):
    faiss.omp_set_num_threads(1)
    src = a.data_root / ds
    base = map_v(src / f"{ds}_base.fvecs")
    queries = map_v(src / f"{ds}_query.fvecs")

    nc = SPECS[ds][0]
    seed = SEED + list(SPECS).index(ds) * 100
    rng = np.random.default_rng(seed)
    n = min(a.n, len(base))
    chosen = rng.choice(len(base), min(int(n * 1.4), len(base)), replace=False).astype("<u4")
    query_ids = np.r_[
        rng.choice(nc, a.cal, replace=False), nc + rng.choice(len(queries) - nc, a.eval, replace=False)
    ].astype("<u4")
    q = np.ascontiguousarray(queries[query_ids])
    full = np.ascontiguousarray(base[chosen])
    d = base.shape[1]
    single = int(n * 0.10)
    live0 = np.arange(n, dtype="<u4")
    reserve = np.arange(n, len(chosen), dtype="<u4")
    original_gt = lc_truth(full, q, live0)
    recipe = []
    data = a.out / "plans" / ds
    data.mkdir(parents=True, exist_ok=True)
    zeros = np.zeros(d, dtype="<f4")
    for suite, scenario in configs():
        if suite not in a.protocol or (a.workload and scenario not in a.workload):
            continue
        case_rng = np.random.default_rng(seed + 40 + len(recipe))
        nstart = n
        shift = zeros
        initial_gt = original_gt
        if suite == "insert_ratios":
            ratio = int(scenario[:2]) / 100
            nstart = n - round(n * ratio)
            initial_gt = lc_truth(full, q, live0[:nstart])
            flows = [(ratio, live0[:0], live0[nstart:])]
        elif suite == "batch10":
            add = single if scenario == "insert" else single // 2 if scenario == "mixed" else 0
            rem = single if scenario == "delete" else single - add if scenario == "mixed" else 0
            flows = [
                (
                    0.10,
                    case_rng.choice(live0, rem, replace=False),
                    case_rng.choice(reserve, add, replace=False),
                )
            ]
        else:
            first = []
            for size, cum in zip((0.025, 0.025, 0.05, 0.1), (0.025, 0.05, 0.1, 0.20)):
                count = int(round(n * size / 2))
                first.append((cum, count))
            total = sum(n for _, n in first)
            if scenario == "concentrated":
                center = full[int(case_rng.integers(n))]
                diff = full - center
                distance = np.einsum("ij,ij->i", diff, diff)
                near_base = np.argsort(distance[:n], kind="stable")[: int(total * 1.25)]
                near_pool = n + np.argsort(distance[n:], kind="stable")[: int(total * 1.5)]
                rem = case_rng.choice(near_base, total, replace=False)
                add = case_rng.choice(near_pool, total, replace=False)
            else:
                common = np.random.default_rng(seed + 8)
                rem = common.choice(live0, total, replace=False)
                add = common.choice(reserve, total, replace=False)
                if scenario == "drift":
                    shift = zeros.copy()
                    shift[::4] = np.std(full[:n:2, ::4], axis=0, dtype="float64").astype("float32") * 3
            starts = np.r_[0, np.cumsum([n for _, n in first])]
            flows = [
                (rate, rem[starts[j] : starts[j + 1]], add[starts[j] : starts[j + 1]])
                for j, (rate, _) in enumerate(first)
            ]
        x = full
        if np.any(shift):
            x = full.copy()
            x[nstart:] += shift
        name = f"{suite}_{scenario}"
        out = data / f"{name}.mv76"
        live = np.zeros(len(chosen), dtype=bool)
        live[:nstart] = True

        def to(f, arr, t="<u4"):
            np.asarray(arr, dtype=t).tofile(f)

        with out.open("wb") as f:
            to(
                f,
                [
                    0x3637564D,
                    d,
                    len(chosen),
                    nstart,
                    a.levels,
                    M[ds],
                    a.cal,
                    a.eval,
                    len(base),
                    int(ds == "gist"),
                ],
            )
            to(f, chosen)
            to(f, query_ids)
            to(f, shift, "<f4")
            to(f, initial_gt)
            to(f, [len(flows)])
            for cum, remove, add in flows:
                if (len(remove) and not np.all(live[remove])) or np.any(live[add]):
                    raise ValueError("Different workload would produce a different live set")
                live[remove] = False
                live[add] = True
                gt = lc_truth(x, q, np.flatnonzero(live).astype("<u4"))
                to(f, [round(cum * 10_000), len(remove), len(add)])
                to(f, remove)
                to(f, add)
                to(f, gt)
        recipe.append(
            dict(
                protocol=suite,
                workload=scenario,
                initial_vectors=nstart,
                final_vectors=int(live.sum()),
                source_vectors=len(base),
                dimension=d,
                rounds=len(flows),
                cumulative_ratios=[rate for rate, _, _ in flows],
                query_ids=list(map(int, query_ids)),
                shift_dimensions=int(np.count_nonzero(shift)),
                shift_l2=float(np.linalg.norm(shift)),
                sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                seed=seed,
                calibration_queries=a.cal,
                heldout_queries=a.eval,
                nlist=1 << a.levels,
                plan=out.name,
            )
        )
        print("prepared", ds, name, flush=True)
    (data / "manifest.json").write_text(json.dumps(recipe, indent=2) + "\n")


def check_per_query(path, metrics, expected_n, expected_cal):
    with path.open() as f:
        x = list(csv.DictReader(f))
    for e in metrics:
        q = [v for v in x if v["round"] == e["round"] and v["policy"] == e["query_policy"]]
        assert [int(v["qidx"]) for v in q] == list(range(expected_cal, expected_cal + expected_n))
        assert abs(sum(int(v["hits10"]) for v in q) / (expected_n * 10.0) - float(e["recall10"])) < 1e-8
        assert abs(sum(int(v["hit1"]) for v in q) / expected_n - float(e["recall1"])) < 1e-8


def run_one(a, ds, suite, scenario, m, manifest):
    path = a.out / "run" / ds / suite / scenario
    path.mkdir(parents=True, exist_ok=True)
    if (path / f"{m}_joined.csv").exists():
        print("verified existing", ds, suite, scenario, m, flush=True)
        return
    adb = ["adb", "-s", a.serial]
    base = a.remote
    scratch = f"{base}/scratch/{ds}_{suite}_{scenario}_{m}"
    remote_case = f"{base}/plans/{ds}/{manifest['plan']}"
    remote_detail = f"{scratch}/queries.csv"
    local_plan = a.out / "plans" / ds / manifest["plan"]
    command = [
        "taskset",
        "40",
        f"{base}/section76",
        f"{a.fixture}/{ds}/{ds}_base.fvecs",
        f"{a.fixture}/{ds}/{ds}_query.fvecs",
        remote_case,
        scratch,
        remote_detail,
        m,
        suite,
    ]
    plan_bytes = local_plan.read_bytes()
    h = struct.unpack_from("<10I", plan_bytes)
    init_bytes = (
        plan_bytes[: 40 + 4 * h[3]]
        + plan_bytes[40 + 4 * h[2] : 40 + 4 * h[2] + 4 * (h[6] + h[7])]
        + plan_bytes[40 + 4 * (h[2] + h[6] + h[7] + h[1]) : 40 + 4 * (h[2] + 11 * (h[6] + h[7]) + h[1])]
    )
    init = hashlib.sha256(init_bytes).hexdigest()[:16]
    if m == "hnswlib":
        cached = f"{base}/cache/{ds}_{init}.bin"
        command = ["env", f"MV76_HNSW_INITIAL={cached}", *command]
    else:
        command = ["env", f"MV76_CV_INITIAL={base}/cache/{ds}_{init}.cv", *command]

    detail = path / f"{m}_per_query.csv"
    if a.host_quality:
        command = [
            str(a.binary),
            str(a.data_root / ds / f"{ds}_base.fvecs"),
            str(a.data_root / ds / f"{ds}_query.fvecs"),
            str(local_plan),
            str(path / "scratch"),
            str(detail),
            m,
            suite,
        ]
    else:
        subprocess.run(
            adb
            + [
                "shell",
                f"mkdir -p {base}/plans/{ds} {base}/cache; rm -rf {scratch}; mkdir -p {scratch}",
            ],
            check=True,
        )
        subprocess.run(adb + ["push", str(local_plan), remote_case], check=True, capture_output=True)
    log = path / f"{m}.log"
    with log.open("w") as f:
        f.write("$ " + shlex.join(command) + "\n")
        f.flush()
        if a.host_quality:
            subprocess.run(
                command,
                env=dict(os.environ, MV76_QUALITY_ONLY="1"),
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        else:
            subprocess.run(
                adb + ["shell", shlex.join(command)], stdout=f, stderr=subprocess.STDOUT, check=True
            )
    parsed = {}
    lines = log.read_text().splitlines()
    assert lines[-1] == "MV76_DONE"
    for marker, fields in (
        ("UPDATE", UPDATE),
        ("QUERY", EVAL),
        ("POLICY", CV_ROWS),
        ("CLUSTER", CLUSTERS),
    ):
        found = [v.split(",")[1:] for v in lines if v.startswith(f"MV76_{marker},")]
        assert all(len(x) == len(fields) for x in found)
        parsed[marker] = [dict(zip(fields, x)) for x in found]
    assert len(parsed["UPDATE"]) == manifest["rounds"]
    assert int(parsed["UPDATE"][-1]["live_items"]) == manifest["final_vectors"]
    if not a.host_quality:
        subprocess.run(adb + ["pull", remote_detail, str(detail)], check=True, capture_output=True)
    check_per_query(
        detail, parsed["QUERY"], manifest["heldout_queries"], manifest["calibration_queries"]
    )
    k = dict(
        protocol=suite,
        dataset=ds,
        workload=scenario,
        strategy=m,
        initial_vectors=manifest["initial_vectors"],
        eval_queries=manifest["heldout_queries"],
        cal_queries=manifest["calibration_queries"],
        plan_sha256=manifest["sha256"],
        platform="host_quality_only" if a.host_quality else "qualcomm_android_cpu",
    )
    common = {x["round"]: x for x in parsed["UPDATE"]}
    results = []
    for q in parsed["QUERY"]:
        update = common[q["round"]]
        row = dict(
            **k,
            **update,
            **{key: v for key, v in q.items() if key != "round"},
            total_written_bytes=sum(
                int(update[key]) for key in ("payload_bytes", "router_or_snapshot_bytes", "wal_bytes")
            ),
            target_r10=0.98,
            heldout_target_met=int(float(q["recall10"]) >= 0.98),
        )
        if a.host_quality:
            for key in (
                "visible_ms",
                "durable_ms",
                "storage_ms",
                "payload_encode_ms",
                "graph_compute_ms",
                "foreground_operation_ms",
                "payload_bytes",
                "router_or_snapshot_bytes",
                "wal_bytes",
                "total_written_bytes",
                "p95_ms",
                "calibration_ms",
            ):
                row[key] = ""
        results.append(row)
    if parsed["POLICY"]:
        dump(path / f"{m}_policies.csv", parsed["POLICY"])
    if parsed["CLUSTER"]:
        dump(path / f"{m}_cluster_events.csv", parsed["CLUSTER"])
    dump(path / f"{m}_joined.csv", results)
    if not a.host_quality:
        subprocess.run(adb + ["shell", f"rm -rf {scratch}"], check=True)
    if not a.host_quality and m == "hnswlib" and scenario == "drift":
        subprocess.run(adb + ["shell", f"rm -f {cached}"], check=True)
    print("measured", ds, suite, scenario, m, len(common), results[-1]["recall10"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=ROOT / "baseline/data")
    p.add_argument("--n", type=int, default=64000)
    p.add_argument("--levels", type=int, default=8)
    p.add_argument("--cal", type=int, default=80)
    p.add_argument("--eval", type=int, default=160)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--host-quality", action="store_true")
    p.add_argument("--binary", type=Path)
    p.add_argument("--datasets", nargs="+", choices=SPECS, default=list(SPECS))
    p.add_argument("--protocol", choices=METHODS, nargs="+", default=list(METHODS))
    p.add_argument("--workload", nargs="+")
    p.add_argument("--strategy", nargs="+")
    p.add_argument(
        "--serial",
        default=os.environ.get("ANDROID_SERIAL"),
    )
    p.add_argument("--remote", default="/data/local/tmp/mobilevec/section76")
    p.add_argument("--fixture", default="/data/local/tmp/mobilevec/data")
    a = p.parse_args()
    if a.run and not a.host_quality and not a.serial:
        p.error("Select a device with --serial or ANDROID_SERIAL")
    if not (a.prepare or a.run):
        p.error("at least one of --prepare and --run is required")
    if a.host_quality and a.protocol != ["insert_ratios"]:
        p.error("--host-quality requires --protocol insert_ratios")
    if a.prepare:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda ds: prepare_dataset(a, ds), a.datasets))
    if a.run:
        if a.binary is None:
            p.error("--run requires --binary")
        adb = ["adb", "-s", a.serial]
        if not a.host_quality:
            subprocess.run(adb + ["shell", f"mkdir -p {a.remote}/scratch"], check=True)
            subprocess.run(adb + ["push", str(a.binary), f"{a.remote}/section76"], check=True)
            subprocess.run(adb + ["shell", "chmod", "755", f"{a.remote}/section76"], check=True)
        work = {
            ds: {
                (x["protocol"], x["workload"]): x
                for x in json.loads((a.out / "plans" / ds / "manifest.json").read_text())
            }
            for ds in a.datasets
        }
        selected = [
            (suite, scenario)
            for suite, scenario in configs()
            if suite in a.protocol and (not a.workload or scenario in a.workload)
        ]

        def device_or_host(todo):
            ds, suite, scenario, m = todo
            run_one(a, ds, suite, scenario, m, work[ds][suite, scenario])

        todo = [
            (ds, suite, scenario, m)
            for suite, scenario in selected
            for ds in a.datasets
            for m in METHODS[suite][1]
            if not a.strategy or m in a.strategy
        ]
        if a.host_quality:
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(device_or_host, todo))
        else:
            for x in todo:
                device_or_host(x)


if __name__ == "__main__":
    main()
