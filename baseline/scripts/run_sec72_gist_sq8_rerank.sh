#!/bin/sh
set -eu
if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
    echo "usage: $0 SERIAL ANDROID_RUNNER SQ8_INDEX OUTPUT_DIR DEVICE_BASE_BBIN [PROBES]" >&2
    exit 2
fi
serial=$1
runner=$2
index=$3
out=$4
adb() { command adb -s "$serial" "$@"; }
stage=/data/local/tmp/mobilevec/gist_ivf
dst="$stage/gist_sq8_rerank.faiss"
exe="$stage/sec72_ivf_sq8_bbin"
fx=/data/local/tmp/mobilevec/data/gist
base=$5
probes=${6:-60,80,100,130}
mkdir -p "$out"
adb shell test -r "$base"
adb shell mkdir -p "$stage"
if adb shell test -e "$dst"; then echo "Index path already exists" >&2; exit 2; fi
trap 'adb shell rm -f "$dst" >/dev/null 2>&1 || :' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
adb push "$runner" "$exe" >> "$out/bbin-stage.log"
adb shell chmod 755 "$exe"
adb push "$index" "$dst" >> "$out/bbin-stage.log"
test "$(stat -c %s "$index")" -eq "$(adb shell stat -c %s "$dst" | tr -d '\r')"
adb shell taskset 40 "$exe" gist "$dst" "$fx/gist_query.fvecs" "$fx/gist_groundtruth.ivecs" "$probes" \
    --offset 200 --limit 800 --warmup 128 --repeats 1 --base "$base" --base-format bbin --rerank 100 \
    > "$out/sq8_rerank100_device_holdout.csv" 2> "$out/sq8_rerank100_device_holdout.log"
