#!/bin/sh
set -eu
out=$1; n=$2; start=$3; count=$4; step=$5; max=$6; ef=$7
mkdir -p "$out/trace"
export CALC_PAPER_MODE=cpu
export CALC_PAPER_ROUTE="$out/indexes/$n.mvroute" CALC_PAPER_SQ="$out/indexes/$n.mvsq"
export CALC_EXP_QUERY_FILE="$PWD/baseline/data/$n/${n}_query.fvecs" CALC_EXP_GT_FILE="$PWD/baseline/data/$n/${n}_groundtruth.ivecs"
export CALC_EXP_QUERY_OFFSET="$start" CALC_EXP_QUERY_LIMIT="$count" CALC_EXP_BATCH_SIZE=4
export CALC_PAPER_TRACE="$out/trace/$n.$start.csv" CALC_PAPER_TRACE_STEP="$step" CALC_PAPER_TRACE_MAX="$max" CALC_PAPER_EF="$ef"
"${MOBILEVEC_HOST:-build/host/mobilevec_host}" >"$out/trace/$n.$start.log" 2>&1
echo "$n $start $count done"
