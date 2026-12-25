#!/system/bin/sh

set -eu

if [ "$#" -lt 9 ]; then
    echo "usage: $0 <dataset> <mode> <search_mode> <exact_rerank:0|1> <query_limit> <actual_cand> <batch_size> <max_candidates> <rerank_candidates>" >&2
    exit 2
fi

DATASET="$1"
MODE="$2"
SEARCH_MODE="$3"
EXACT_RERANK="$4"
QUERY_LIMIT="$5"
ACTUAL_CAND="$6"
BATCH_SIZE="$7"
MAX_CANDIDATES="$8"
RERANK_CANDIDATES="$9"

case "$DATASET" in
    gist_cap800)
        DEVICE_DIR="/data/local/tmp/calculator_data/gist_cap800"
        BASE_FILE="/data/local/tmp/calculator_data/gist_base.fvecs"
        SQ_FILE="$DEVICE_DIR/cluster_sq_codes_8bit_with_meta_10000_gist.fvecs"
        CAND_FILE="$DEVICE_DIR/gist_top1500_candidates.txt"
        QUERY_FILE="$DEVICE_DIR/gist_query.fvecs"
        ASSIGN_FILE="$DEVICE_DIR/cluster_labels_gist_10000.ivecs"
        GT_FILE="$DEVICE_DIR/gist_groundtruth.ivecs"
        INSERT_FILE="$DEVICE_DIR/update_insert.fvecs"
        DELETE_FILE="$DEVICE_DIR/update_delete_ids.txt"
        ;;
    word2vec_plain)
        DEVICE_DIR="/data/local/tmp/calculator_data/word2vec_plain"
        BASE_FILE="/data/local/tmp/calculator_data/word2vec_base.fvecs"
        SQ_FILE="$DEVICE_DIR/cluster_sq_codes_8bit_with_meta_10000_word2vec.fvecs"
        CAND_FILE="$DEVICE_DIR/word2vec_top1500_candidates.txt"
        QUERY_FILE="$DEVICE_DIR/word2vec_query.fvecs"
        ASSIGN_FILE="$DEVICE_DIR/cluster_labels_word2vec_10000.ivecs"
        GT_FILE="$DEVICE_DIR/word2vec_groundtruth.ivecs"
        INSERT_FILE="$DEVICE_DIR/update_insert.fvecs"
        DELETE_FILE="$DEVICE_DIR/update_delete_ids.txt"
        ;;
    ukbench)
        DEVICE_DIR="/data/local/tmp/calculator_data/ukbench"
        BASE_FILE="/data/local/tmp/calculator_data/ukbench_base.fvecs"
        SQ_FILE="$DEVICE_DIR/cluster_sq_codes_8bit_with_meta_10000_ukbench.fvecs"
        CAND_FILE="$DEVICE_DIR/ukbench_top1500_candidates.txt"
        QUERY_FILE="$DEVICE_DIR/ukbench_query.fvecs"
        ASSIGN_FILE="$DEVICE_DIR/cluster_labels_ukbench_10000.ivecs"
        GT_FILE="$DEVICE_DIR/ukbench_groundtruth.ivecs"
        INSERT_FILE="$DEVICE_DIR/update_insert.fvecs"
        DELETE_FILE="$DEVICE_DIR/update_delete_ids.txt"
        ;;
    msong)
        DEVICE_DIR="/data/local/tmp/calculator_data/msong"
        BASE_FILE="/data/local/tmp/calculator_data/msong_base.fvecs"
        SQ_FILE="$DEVICE_DIR/cluster_sq_codes_8bit_with_meta_10000_msong.fvecs"
        CAND_FILE="$DEVICE_DIR/msong_top1500_candidates.txt"
        QUERY_FILE="$DEVICE_DIR/msong_query.fvecs"
        ASSIGN_FILE="$DEVICE_DIR/cluster_labels_msong_10000.ivecs"
        GT_FILE="$DEVICE_DIR/msong_groundtruth.ivecs"
        INSERT_FILE="$DEVICE_DIR/update_insert.fvecs"
        DELETE_FILE="$DEVICE_DIR/update_delete_ids.txt"
        ;;
    *)
        echo "unsupported dataset: $DATASET" >&2
        exit 2
        ;;
esac

export LD_LIBRARY_PATH=/data/local/tmp/calculator_bench:$LD_LIBRARY_PATH
export DSP_LIBRARY_PATH=/data/local/tmp/calculator_bench
export ADSP_LIBRARY_PATH=/data/local/tmp/calculator_bench
export CALC_UPDATE_EXP=1
export CALC_UPDATE_SEARCH_MODE="$SEARCH_MODE"
export CALC_UPDATE_MODE="$MODE"
export CALC_UPDATE_DELETE_FILE="$DELETE_FILE"
export CALC_UPDATE_INSERT_FILE="$INSERT_FILE"
export CALC_UPDATE_FORCE_MERGE=1
export CALC_EXP_CLUSTER_SQ_FILE="$SQ_FILE"
export CALC_EXP_CANDIDATE_FILE="$CAND_FILE"
export CALC_EXP_QUERY_FILE="$QUERY_FILE"
export CALC_EXP_ASSIGN_FILE="$ASSIGN_FILE"
export CALC_EXP_GT_FILE="$GT_FILE"
export CALC_EXP_BASE_FILE="$BASE_FILE"
export CALC_EXP_QUERY_LIMIT="$QUERY_LIMIT"
export CALC_EXP_BATCH_SIZE="$BATCH_SIZE"
export CALC_EXP_ACTUAL_CAND="$ACTUAL_CAND"
export CALC_EXP_RERANK_CANDIDATES="$RERANK_CANDIDATES"
export CALC_EXP_MAX_CANDIDATES_PER_QUERY="$MAX_CANDIDATES"
export CALC_EXP_EXACT_RERANK="$EXACT_RERANK"

exec /data/local/tmp/calculator_bench/calculator -d 3 -U 1 -q 1
