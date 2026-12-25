#!/bin/sh
set -eu
if [ "$#" -lt 6 ]; then
    echo "usage: $0 SERIAL flat|sq8 DEVICE_INDEX PROBES REPEATS CSV [OFFSET] [COUNT]" >&2
    exit 2
fi
serial=$1
kind=$2
device_index=$3
probes=$4
repeats=$5
out=$6
offset=${7:-200}
count=${8:-800}
stage=/data/local/tmp/mobilevec/data
case "$kind" in
  flat) runner="$stage/ivf/sec72_ivf_faiss" ;;
  sq8) runner="$stage/ivf/sec72_ivf_faiss-sq8-neon" ;;
  *) echo "unknown IVF kind $kind" >&2; exit 2 ;;
esac
warm=128
if [ "$offset" -lt "$warm" ]; then warm=$offset; fi
adb -s "$serial" shell taskset 40 "$runner" gist "$device_index" "$stage/gist/gist_query.fvecs" \
    "$stage/gist/gist_groundtruth.ivecs" "$probes" --offset "$offset" --limit "$count" \
    --warmup "$warm" --repeats "$repeats" > "$out" 2> "$out.log"
python - "$out" "$offset" "$count" "$repeats" "$probes" "$kind" <<'PY'
import csv,sys
with open(sys.argv[1]) as f:
    a=list(csv.DictReader(f))
expected="IVF-Flat" if sys.argv[6]=="flat" else "IVF-SQ8"
assert len(a)==int(sys.argv[4])*len(sys.argv[5].split(","))
assert all(r["method"]==expected and r["nquery"]==sys.argv[3] and
           r["query_offset"]==sys.argv[2] and r["rss_peak_reset"]=="1" and
           r["rerank_candidates"]=="0" for r in a)
for r in a:
    print(r["method"],r["nprobe"],r["repeat"],r["recall_at_10"],r["mean_latency_ms"])
PY
