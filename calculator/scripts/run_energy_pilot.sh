#!/system/bin/sh
set -eu
root=/data/local/tmp/mobilevec/energy
pkg=/data/local/tmp/mobilevec/paper
fixture=/data/local/tmp/mobilevec/data/sift
cd "$root"
envsnapshot() {
    dumpsys power | grep -E 'mWakefulness=|mStayOn=|mScreenOnFully=' | head -5 || :
    for name in battery usb wireless; do
        if test -r "/sys/class/power_supply/$name/uevent"; then cat "/sys/class/power_supply/$name/uevent"; fi
    done
}
benchmark() {
    LD_LIBRARY_PATH="$pkg/bin:/vendor/lib64" DSP_LIBRARY_PATH="$pkg/bin" ADSP_LIBRARY_PATH="$pkg/bin" \
    OMP_NUM_THREADS=1 CALC_PAPER_ROUTE="$pkg/index/sift.mvroute" CALC_PAPER_SQ="$pkg/index/sift.mvsq" \
    CALC_PAPER_CV="$pkg/index/sift.cv" CALC_PAPER_MODE=double CALC_PAPER_ENERGY_WINDOW=1 \
    CALC_EXP_QUERY_FILE="$fixture/sift_query.fvecs" CALC_EXP_GT_FILE="$fixture/sift_groundtruth.ivecs" \
    CALC_EXP_BATCH_SIZE=4 CALC_EXP_QUERY_OFFSET=2000 CALC_EXP_QUERY_LIMIT=2000 CALC_EXP_WARMUP_QUERIES=128 \
    taskset 40 "$pkg/bin/calculator" -d 3 -U 1 -q 1
}
envsnapshot > before.log
taskset 1 "$root/sample_board_power" 200 > samples.csv &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || :; wait "$sampler" 2>/dev/null || :' EXIT
sleep 14
benchmark > run1.log 2>&1
grep '^MOBILEVEC_QUERY_WINDOW,' run1.log
sleep 16
benchmark > run2.log 2>&1
grep '^MOBILEVEC_QUERY_WINDOW,' run2.log
sleep 14
kill "$sampler"
wait "$sampler"
trap - EXIT
envsnapshot > after.log
