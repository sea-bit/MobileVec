#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
runner="$root/experiments/section72/run_baselines.py"
out=${1:-"$root/out/section72/hnsw"}
for i in 1 2 3; do
    python3 "$runner" sift_hnsw --out "$out/run$i" --run
done
for name in msong gist word2vec; do
    python3 "$runner" "${name}_hnsw" --out "$out/run1" --run
done
