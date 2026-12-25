# Third-party components

## hnswlib

The headers in [hnswlib-master/hnswlib](hnswlib-master/hnswlib) come from the project's local copy of [nmslib/hnswlib](https://github.com/nmslib/hnswlib). Copyright remains with the upstream authors and contributors. The headers in this distribution were modified to remove source comments. The package keeps the [Apache License 2.0](hnswlib-master/LICENSE). That license applies to hnswlib.

## External dependencies

Qualcomm Hexagon SDK, Hexagon Tools and their original example scaffolding are external build inputs. Supply them locally for the DSP targets. The device build references the SDK's own calculator lifecycle and version sources. This repository contains the project's custom RPC methods, host code and vector kernels. The Android build requires a local Android NDK.

The optional comparison programs use [Faiss](https://github.com/facebookresearch/faiss), [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS), [USearch](https://github.com/unum-cloud/usearch), [Edge-ANN](https://github.com/huaijiao666/Edge-ANN) or [WebANNS](https://github.com/morgen52/webanns). The Edge-ANN and WebANNS folders contain the MobileVec benchmark adapters. Supply the upstream implementations as described in [the experiment guide](docs/EXPERIMENTS.md).

External software and datasets retain their own licensing terms. This source snapshot does not assign a new license to the original MobileVec work.
