# Experiments

Build the host targets as described in the [README](../README.md). Run the following commands from the repository root. Use Python 3.10 or 3.11 in a virtual environment for experiment scripts. Install their dependencies with `python3 -m pip install -r requirements.txt`.

## Inputs and index construction

For a dataset key D, place D_base.fvecs, D_query.fvecs and D_groundtruth.ivecs in baseline/data/D/. Each row starts with a little-endian int32 dimension followed by float32 coordinates or int32 neighbor IDs. The [host test](../calculator/tests/test_paper_mobilevec_host.py) generates a small example.

| Key | Dimension | PQ subquantizers | Calibration queries | Held-out queries | Probe increment | Largest budget | Routing ef |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sift | 128 | 32 | 2000 | 8000 | 128 | 1536 | 1800 |
| word2vec | 300 | 60 | 200 | 800 | 96 | 1536 | 1800 |
| msong | 420 | 84 | 200 | 800 | 24 | 384 | 600 |
| gist | 960 | 192 | 200 | 800 | 48 | 864 | 1000 |

The following example uses SIFT. The generator trains MiniBatchKMeans. If you have an existing balanced partition, pass its centers, assignments and matching SQ codes to the builder directly. A new partition needs fresh calibration.

```sh
S=calculator/scripts
D=baseline/data/sift
P=out/prepared/sift
mkdir -p out/indexes out/policies
python3 "$S/generate_calculator_dataset.py" --dataset sift --base "$D/sift_base.fvecs" \
  --query "$D/sift_query.fvecs" --output-dir "$P" --clusters 10000
python3 "$S/build_paper_mobilevec.py" "$P/cluster_centers_sift_10000.fvecs" \
  "$P/cluster_labels_sift_10000.ivecs" "$P/cluster_sq_codes_8bit_with_meta_10000_sift.fvecs" \
  out/indexes/sift --subquantizers 32
```

## Retrieval and baselines (7.2)

Use the first queries for calibration. The default scorer implements Eq. 17. Generate a new trace for every scoring rule. Keep held-out queries separate.

```sh
CALC_PAPER_CLIP_OFFSET=0 sh calculator/scripts/trace_paper_mobilevec_host.sh out sift 0 2000 128 1536 1800
python3 calculator/scripts/calibrate_paper_mobilevec.py --traces out/trace/sift.0.csv \
  --queries 2000 --ef 1800 --out out/policies/sift.cv
python3 calculator/scripts/make_section72_sweep_policies.py out/policies out/section72 --datasets sift
python3 experiments/section72/run_baselines.py sift_pq
```

If no requested recall floor is feasible, the calibrator stops. The optional `--allow-below` flag saves the highest-recall diagnostic policy in that case. See [device setup](DEVICE.md) before running Android commands.

```sh
python3 calculator/scripts/run_section72_cv_sweeps.py out/section72
python3 experiments/section72/run_baselines.py sift_pq --run
```

For the fixed-budget prototype use `run_section72_mobilevec.py`. The [baseline scripts](../baseline/scripts) include IVF and quantized HNSW index builders. The baseline launcher accepts a dataset key followed by an underscore and one of `flat`, `pq`, `sq8` or `hnsw`. Supply device paths with `--runner`, `--base` and `--index`. Edge-ANN needs its upstream sources and PyTorch. WebANNS needs the upstream JS and WASM assets, Android Chrome and the Python package websocket-client.

## Routing and compression (7.3)

```sh
python3 calculator/scripts/build_section73_mobilevec.py --dataset sift \
  --centers out/prepared/sift/cluster_centers_sift_10000.fvecs --cluster-sq out/indexes/sift.mvsq
python3 experiments/section73/run73.py sift --cluster-sq out/indexes/sift.mvsq --stage
python3 calculator/scripts/run_section73_routing.py
```

The last two commands require the Android toolchain and a prepared device. The payload experiment fixes the selected clusters while varying the encoding. The final command measures SIFT routing with the deployed DSP runtime.

## Candidate selection and pipeline (7.4 and 7.5)

```sh
python3 calculator/scripts/run_section74_cv.py --datasets sift
```

This host command calibrates fixed and adaptive budgets separately for direct SQ8 L2 and the clipping-adjusted weighted scorer. It runs held-out queries and records the stage at which each true neighbor leaves the candidate set. Use `--calibrate-only` to prepare the policies and calibration grid for [device measurements](DEVICE.md). If a target is unreachable, the runner prints a warning and uses the best available policy.

## Updates (7.6)

Run the host quality check with a fresh input plan. The device runner also supports `batch10` and `longitudinal` workloads with mixed updates and drift.

```sh
python3 calculator/scripts/run_section76_updates.py --prepare --run --host-quality \
  --protocol insert_ratios --datasets sift --binary build/host/section76_updates --out out/updates-host
```

For device runs, use `--binary build/experiments/section76`, a separate output directory and omit `--host-quality`. Supply the base and query vectors on the device. Keep the host and device vector order identical.
