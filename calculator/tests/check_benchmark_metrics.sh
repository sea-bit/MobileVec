#!/bin/sh
set -eu

root_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
src="$root_dir/src/calculator_test.c"

grep -q 'recall_at_1' "$src"
grep -q 'CALC_EXP_ACTUAL_CAND' "$src"
grep -q 'CALC_EXP_RERANK_CANDIDATES' "$src"
grep -q 'CALC_EXP_CLUSTER_SQ_FILE' "$src"
grep -q 'CALC_EXP_CANDIDATE_FILE' "$src"
grep -q 'CALC_EXP_QUERY_FILE' "$src"
grep -q 'CALC_EXP_ASSIGN_FILE' "$src"
grep -q 'CALC_EXP_GT_FILE' "$src"
grep -q 'CALC_EXP_BATCH_SIZE' "$src"
grep -q 'CALC_EXP_MAX_CANDIDATES_PER_QUERY' "$src"
grep -q 'CALC_EXP_BASE_FILE' "$src"
grep -q 'CALC_EXP_EXACT_RERANK' "$src"
grep -q 'mmap' "$src"
tr -d '"[:space:]' < "$src" | grep -q 'mode,query_count,batch_size,actual_cand,rerank_candidates,recall_at_10,recall_at_1,total_latency_ms'
