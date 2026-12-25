# Android and Hexagon

Build on Linux x86-64 with CMake, Ninja and a local Hexagon SDK. Set HEXAGON_SDK_ROOT to the SDK directory, ANDROID_NDK_ROOT to the NDK directory and ANDROID_SERIAL to the test device. The SDK build uses Hexagon SDK 6.4.0.1, Hexagon Tools 19.0.04 for v75 and NDK r19c. The standalone update benchmark needs C++17 filesystem support. Use NDK r26c for the last command.

```sh
python3 tools/build_sdk.py android
python3 tools/build_sdk.py android --shards
python3 tools/build_sdk.py dsp
python3 tools/build_android.py
ANDROID_NDK_ROOT=/path/to/android-ndk-r26c sh tools/build_experiments.sh
```

The first three commands produce files under build/android/ship, build/android-shards/ship and build/dsp/ship. The CPU variants go in build/variants. The last command builds the Android HNSW runner, update benchmark, board sampler and I/O marker under build/experiments.

## Device inputs

Use a dedicated test device with sufficient free space. The scripts use adb, CPU affinity mask 40 and scratch storage under /data/local/tmp. Build the [SIFT index and policy](EXPERIMENTS.md) first. Stage only the data needed by the chosen experiment.

```sh
M=/data/local/tmp/mobilevec
adb shell mkdir -p "$M/paper/bin" "$M/paper/index" "$M/paper/results" "$M/data/sift" "$M/data/bin"
adb push build/android/ship/calculator build/android/ship/libcalculator.so \
  build/dsp/ship/libcalculator_skel.so "$M/paper/bin/"
adb shell chmod 755 "$M/paper/bin/calculator"
adb push out/indexes/sift.mvroute out/indexes/sift.mvsq out/policies/sift.cv "$M/paper/index/"
adb push baseline/data/sift/sift_query.fvecs baseline/data/sift/sift_groundtruth.ivecs "$M/data/sift/"
adb push build/experiments/hnsw_search_arm64 "$M/data/bin/"
python3 calculator/scripts/run_paper_mobilevec.py --dataset sift --mode double --output out/device
```

Updates and exact reranking additionally use the original base file under the dataset directory. Baseline indexes must be built and staged separately. The [baseline launcher](../experiments/section72/run_baselines.py) prints its command unless you specify `--run`.

## Paired measurements

Generate section 7.4 policies on the host before deployment. The preparation tool checks file availability locally. Adding `--push` installs the runtime and policies and checks their hashes on the device. Use a clean workspace for changes to a runtime or policy.

```sh
python3 calculator/scripts/run_section74_cv.py --datasets sift --calibrate-only
python3 tools/prepare_section74.py --dataset sift --push
python3 experiments/section74/bench.py direct weighted serial double shards shards_double --dataset sift
python3 experiments/section74/bench.py direct scalar neon fused fast bounded local --dataset sift
python3 calculator/scripts/run_section75_pipeline.py --datasets sift --sec74 out/section74 \
  --build build/android/ship/calculator --out out/section75
```

| Variant | Behavior |
| --- | --- |
| direct, direct_policy | Direct L2 with the shared weighted budget or the separately calibrated direct budget |
| eq17, weighted | Original weighting or clipping-adjusted weighting |
| scalar, neon, fused | Separate scalar or NEON filtering passes, or fused FP32 scoring |
| fast | Four-row FP32 scoring with selection and prefetch |
| bounded, local | Integer dot products with global or cluster-specific bounds and FP32 rechecks |
| replay | L2 replay with fixed probe budgets |
| serial, double | Synchronous DSP calls or two alternating buffers |
| shards, shards_double | Split a single query across four DSP ranges per call |

The DSP produces unsigned per-dimension differences. CPU code routes, packs, weights, selects and reranks candidates. Integer variants require ARM byte dot-product support. Use a single job per board and keep Python assertions enabled for the correctness checks.

## Power sampling

```sh
python3 experiments/energy/measure.py sift mobilevec --run
python3 experiments/energy/measure.py sift hnsw --grid 100 --run
```

Omit `--run` to inspect a command locally. The sampler requires readable USB and battery voltage and current nodes under /sys/class/power_supply. It logs timestamps and the two power sources at 200 ms intervals by default, including idle windows before and after the workload. Current sign conventions depend on the hardware.
