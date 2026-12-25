#!/bin/sh
set -eu
if [ "$#" -lt 4 ]; then
    echo "usage: $0 SERIAL STAGING TREES LEAF_BUDGET [FIXTURE_DIRECTORY] [BASE_FVECS]" >&2
    exit 2
fi
serial=$1
staging=$2
trees=$3
budget=$4
fixture=${5:-/data/local/tmp/mobilevec/data/sift}
base=${6:-/data/local/tmp/mobilevec/data/sift/sift_base.fvecs}
adb -s "$serial" shell taskset 40 "$staging/edge-android-final" \
    "$staging/forest$trees.bin" "$base" "$fixture/sift_query.fvecs" \
    "$fixture/sift_groundtruth.ivecs" "$trees" 2000 8000 "$budget" 128
