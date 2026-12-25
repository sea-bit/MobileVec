# MobileVec

[Experiment guide](docs/EXPERIMENTS.md) | [Device builds](docs/DEVICE.md)

MobileVec is a research implementation of vector search on mobile processors. It combines centroid routing, cluster-wise 8-bit scalar quantization, query-dependent candidate allocation and L2 reranking. The repository also contains the Android and Hexagon HVX implementations, update experiments, competing indexes and measurement tools.

## Quick start

Use Linux, CMake 3.20 or newer, a C++17 compiler and Python 3.8 or newer. The default build and tests use generated test inputs. They need neither a phone nor a dataset download.

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release
cmake --build build/host --parallel 4
ctest --test-dir build/host --output-on-failure
```

Run the end-to-end example directly to check routing, adaptive probing, SQ8 reconstruction, direct-L2 agreement and ground-truth accounting.

```sh
python3 calculator/tests/test_paper_mobilevec_host.py build/host/mobilevec_host
```

The example constructs a temporary index of 96 vectors and evaluates four queries. The full test suite also covers incremental maintenance, HNSW, IVF-Flat, four payload dimensions and DSP shard layout.

## Repository map

| Area | Entry points |
| --- | --- |
| Reference search | [Engine](calculator/src/mobilevec_paper_search.cpp), [index formats](calculator/src/mobilevec_paper_index.hpp), [kernels](calculator/src/mobilevec_paper_kernels.hpp) |
| Compression and routing | [Index builder](calculator/scripts/build_paper_mobilevec.py), [compression tests](calculator/src/section73_payload.cpp) |
| Adaptive search | [Calibration](calculator/scripts/calibrate_paper_mobilevec.py), [paired queries](calculator/scripts/run_section74_cv.py) |
| CPU optimizations | [FP32 fusion](experiments/section74/variants/fast/search.cpp), [per-cluster bounds](experiments/section74/variants/local/search.cpp) |
| DSP pipeline | [IDL](calculator/inc/calculator.idl), [HVX implementation](calculator/src/calculator_imp.c), [four-shard host](experiments/section74/variants/shards/search.cpp) |
| Maintenance | [Index updates](calculator/src/index_update.c), [workloads and baselines](calculator/src/section76_updates.cpp) |
| Baselines | [HNSW, IVF and USearch](baseline), [Edge-ANN and WebANNS adapters](baseline/scripts/section72_ondevice) |
| Measurement | [Experiment runners](calculator/scripts), [energy sampling](calculator/scripts/sample_board_power.c), [device experiments](experiments) |

Build products go under `build/`. Use `out/` for local indexes, calibrated policies and measurements. The experiment runners accept user-supplied datasets. See the [experiment guide](docs/EXPERIMENTS.md) to build an index and run queries.

## Optional builds

Use `-DMOBILEVEC_BASELINES=OFF` for a smaller host build, `-DMOBILEVEC_OPENMP=OFF` for a single-thread build or `-DMOBILEVEC_PAYLOAD_DIM=300` to change the payload benchmark dimension. Faiss and USearch targets require their development packages and explicit `-DMOBILEVEC_FAISS=ON` or `-DMOBILEVEC_USEARCH=ON`.

The CPU target implements the reference search algorithm. The optimized Android variants use additional runtime weight buffers and reuse per-query distance computations in the integer implementations.

## Distribution

See [third-party notices](THIRD_PARTY.md) for dependency attribution and license scope. No project-wide open-source license has been selected for this snapshot.
