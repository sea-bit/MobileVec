#!/bin/sh
set -eu
if [ "$#" -ne 8 ]; then
    echo "usage: $0 SERIAL CDP_PORT TAB_URL EF OUTDIR BROWSER_PID GPU_PID RENDERER_PID" >&2
    exit 2
fi
serial=$1
port=$2
origin=$3
ef=$4
out=$5
mkdir -p "$out"
shift 5
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
python -u "$here/webanns_cdp.py" "$port" "$origin" "run($ef,0,128,0)" --timeout 240 > "$out/webanns_warm.json"
python -u "$here/sample_android_processes.py" "$serial" "$@" > "$out/webanns_resources.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || :; wait "$sampler" 2>/dev/null || :' EXIT
sleep 1
date +%s.%N > "$out/webanns_begin_unix_time.txt"
python -u "$here/webanns_cdp.py" "$port" "$origin" "run($ef,2000,8000,0,true)" > "$out/webanns_holdout.json"
date +%s.%N > "$out/webanns_end_unix_time.txt"
sleep 1.5
