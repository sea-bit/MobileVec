#!/bin/sh
set -eu
if [ "$#" -ne 3 ]; then
    echo "usage: $0 SERIAL FAISS_INDEX_DIR OUT" >&2
    exit 2
fi
serial=$1
faiss=$2
out=$3
mkdir -p "$out"
baseline_dir=/data/local/tmp/mobilevec/gist_ivf
sq8="$baseline_dir/gist_sq8.faiss"
flat="$baseline_dir/gist_flat.faiss"
runner="$(dirname -- "$0")/run_sec72_gist_ivf_android.sh"
adb() { command adb -s "$serial" "$@"; }
restore() {
    rc=$?
    trap - EXIT
    adb shell rm -f "$flat" "$sq8" || rc=1
    adb shell df -k /data/local/tmp >> "$out/staging.log" || rc=1
    exit "$rc"
}
check_size() {
    a=$(stat -c %s "$1")
    b=$(adb shell stat -c %s "$2" | tr -d '\r')
    test "$a" -eq "$b"
}
adb shell mkdir -p "$baseline_dir"
for path in "$sq8" "$flat"; do
    if adb shell test -e "$path"; then
        echo "Unexpected staged path exists: $path" >&2
        exit 2
    fi
done
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
adb shell df -k /data/local/tmp > "$out/staging.log"
sha256sum "$faiss/flat.faiss" "$faiss/sq8.faiss" > "$out/indexes.sha256"
adb push "$faiss/sq8.faiss" "$sq8" >> "$out/staging.log"
check_size "$faiss/sq8.faiss" "$sq8"
printf '%s\n' "$(date -u +%FT%TZ) start SQ8" 
sh "$runner" "$serial" sq8 "$sq8" 60,100,130,180 1 "$out/sq8_device_holdout.csv"
sh "$runner" "$serial" sq8 "$sq8" 130 2 "$out/sq8_device_reference_repeat.csv"
adb shell rm -f "$sq8"
adb push "$faiss/flat.faiss" "$flat" >> "$out/staging.log"
check_size "$faiss/flat.faiss" "$flat"
printf '%s\n' "$(date -u +%FT%TZ) start Flat"
sh "$runner" "$serial" flat "$flat" 45,60,80 1 "$out/flat_device_holdout.csv"
sh "$runner" "$serial" flat "$flat" 60 2 "$out/flat_device_reference_repeat.csv"
