#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include "calculator.h"
#include "HAP_farf.h"
#include <float.h>
#include "HAP_perf.h"
#include "qhblas_hvx.h"

#include <string.h>
#include "qurt.h"
#include "hexagon_protos.h"
#include "remote.h"
#include "AEEStdErr.h"
#include "worker_pool.h"

#include "HAP_compute_res.h"

typedef struct {
    worker_synctoken_t *token;
    unsigned int *jobCounter;

    const int8_t *all_codes;
    const int32_t *assign_ids;
    const int32_t *assign_offsets;
    const int32_t *candidates;

    int8_t *collected_v;

    int32_t nq;
    int32_t dim;
    int32_t cand_topk;
    int32_t max_cand_per_q;
} hvx_gather_only_args_t;

static void hvx_gather_only_callback(void *data) {
    hvx_gather_only_args_t *dptr = (hvx_gather_only_args_t *)data;

    while (1) {

        unsigned int q = worker_pool_atomic_inc_return(dptr->jobCounter) - 1;
        if (q >= dptr->nq)
            break;

        int32_t current_q_v_count = 0;

        for (int c_idx = 0; c_idx < dptr->cand_topk; c_idx++) {
            int cid = dptr->candidates[q * dptr->cand_topk + c_idx];
            if (cid < 0)
                continue;

            int32_t start_pos = dptr->assign_offsets[cid];
            int32_t end_pos = dptr->assign_offsets[cid + 1];
            int32_t total_in_cluster = end_pos - start_pos;

            for (int i = 0; i < total_in_cluster; i++) {

                if (current_q_v_count >= dptr->max_cand_per_q)
                    break;

                int32_t vid = dptr->assign_ids[start_pos + i];

                const int8_t *v_src = dptr->all_codes + (vid * dptr->dim);
                int8_t *v_dst = dptr->collected_v + (q * dptr->max_cand_per_q * dptr->dim) +
                                (current_q_v_count * dptr->dim);

                if (i + 1 < total_in_cluster) {
                    int32_t next_vid = dptr->assign_ids[start_pos + i + 1];

                    Q6_l2fetch_AR((void *)(dptr->all_codes + (next_vid * dptr->dim)),
                                  (128 << 16) | (128 << 8) | 1);
                }

                memcpy(v_dst, v_src, dptr->dim);

                current_q_v_count++;
            }
            if (current_q_v_count >= dptr->max_cand_per_q)
                break;
        }
    }
    worker_pool_synctoken_jobdone(dptr->token);
}

int calculator_gather_vectors_dsp(remote_handle64 h, const int8 *all_codes, int all_codesLen,
                                  const int32 *assign_ids, int assign_idsLen, const int32 *assign_offsets,
                                  int assign_offsetsLen, const int32 *candidates, int candidatesLen,
                                  int8 *collected_v_out, int collected_v_outLen, int32 nq, int32 dim,
                                  int32 actural_cand, int32 max_cand_per_q) {

    int num_workers = num_hvx128_contexts;
    if (num_workers <= 0)
        num_workers = 1;

    worker_synctoken_t token;
    worker_pool_synctoken_init(&token, num_workers);
    unsigned int job_counter = 0;

    hvx_gather_only_args_t args = {.token = &token,
                                   .jobCounter = &job_counter,
                                   .all_codes = all_codes,
                                   .assign_ids = assign_ids,
                                   .assign_offsets = assign_offsets,
                                   .candidates = candidates,
                                   .collected_v = collected_v_out,
                                   .nq = nq,
                                   .dim = dim,
                                   .cand_topk = actural_cand,
                                   .max_cand_per_q = max_cand_per_q};

    worker_pool_job_t job = {.fptr = hvx_gather_only_callback, .dptr = (void *)&args};
    for (int j = 0; j < num_workers; j++) {
        worker_pool_submit(NULL, job);
    }

    worker_pool_synctoken_wait(&token);

    return AEE_SUCCESS;
}

int calculator_diff(remote_handle64 h, const int *vec, int vecLen, int64 *res) {
    if (vecLen < 1 || !vec || !res)
        return AEE_EBADPARM;
    uint64 start_cycles = HAP_perf_get_pcycles();
    int64 sum = 0;
    for (int i = 0; i < vecLen; ++i)
        sum += vec[i];
    *res = sum;
    uint64 end_cycles = HAP_perf_get_pcycles();
    uint64 duration = end_cycles - start_cycles;
    FARF(RUNTIME_HIGH, "#######%d,%llu", vecLen, duration);
    uint32_t scale = 128;
    int16_t *input_1 = (int16_t *)memalign(128, scale * sizeof(int16_t));
    int16_t *input_2 = (int16_t *)memalign(128, scale * sizeof(int16_t));
    int16_t *input_3 = (int16_t *)memalign(128, scale * sizeof(int16_t));
    int32_t output = 999;
    for (uint32_t i = 0; i < scale; i++) {
        input_1[i] = 1;
        input_2[i] = 2;
    }
    int ret_dot = qhblas_hvx_w_vector_dot_ah(input_1, input_2, &output, scale);
    int ret_sub = qhblas_hvx_vector_sub_ah(input_1, input_2, input_3, scale);
    FARF(RUNTIME_HIGH, "####### DOT_RET: %d, DOT_OUT: %d", ret_dot, output);
    FARF(RUNTIME_HIGH, "####### SUB_RET: %d, SUB_OUT[0]: %d", ret_sub, input_3[0]);
    free(input_1);
    free(input_2);
    free(input_3);
    return 0;
}

#define MAX_CANDIDATES_PER_QUERY 25000

typedef struct {
    worker_synctoken_t *token;
    unsigned int *jobCounter;
    unsigned int *workerCounter;
    int32 nq;
    int32 dim;
    int32 actural_cand;
    int32 max_candidates_per_query;
    int32 enable_prefetch;
    int32 full_absdiff;
    const int8 *q;
    const int8 *v;
    int8 *diff;
    const int32 *size;
    uint64_t *worker_query_counts;
    uint64_t *worker_candidate_counts;
    uint64_t *worker_elapsed_us;
} hvx_job_args_t;

#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"
#include "hexagon_protos.h"

static void hvx_dist_callback(void *data) {
    hvx_job_args_t *dptr = (hvx_job_args_t *)data;
    unsigned int worker_id = worker_pool_atomic_inc_return(dptr->workerCounter) - 1;
    uint64_t worker_start = HAP_perf_get_time_us();
    uint64_t local_queries = 0;
    uint64_t local_candidates = 0;

    while (1) {
        unsigned int i = worker_pool_atomic_inc_return(dptr->jobCounter) - 1;
        if (i >= dptr->nq)
            break;
        local_queries++;

        int q_query_base = i * dptr->actural_cand * dptr->dim;
        int vd_query_base = i * dptr->max_candidates_per_query * dptr->dim;
        int32_t global_v_offset = 0;

        for (int j = 0; j < dptr->actural_cand; j++) {
            int32_t count = dptr->size[i * dptr->actural_cand + j];
            if (count <= 0)
                continue;

            int8_t *pQ_ptr = (int8_t *)(dptr->q + q_query_base + (j * dptr->dim));

            const int vector_bytes = sizeof(HVX_Vector);
            const int packed_bytes = dptr->dim / vector_bytes * vector_bytes;
            HVX_Vector vQ;
            if (packed_bytes)
                vQ = *(const HVX_UVector *)pQ_ptr;

            for (int k = 0; k < count; k++) {
                int8_t *pV = (int8_t *)(dptr->v + vd_query_base + (global_v_offset * dptr->dim));
                int8_t *pD = (int8_t *)(dptr->diff + vd_query_base + (global_v_offset * dptr->dim));

                if (packed_bytes) {
                    HVX_Vector vV = *(const HVX_UVector *)pV;
                    *(HVX_UVector *)pD =
                        dptr->full_absdiff ? Q6_Vub_vabsdiff_VubVub(vQ, vV) : Q6_Vb_vsub_VbVb_sat(vQ, vV);
                    for (int d = vector_bytes; d < packed_bytes; d += vector_bytes) {
                        HVX_Vector query_chunk = *(const HVX_UVector *)(pQ_ptr + d);
                        HVX_Vector data_chunk = *(const HVX_UVector *)(pV + d);
                        *(HVX_UVector *)(pD + d) = dptr->full_absdiff
                                                       ? Q6_Vub_vabsdiff_VubVub(query_chunk, data_chunk)
                                                       : Q6_Vb_vsub_VbVb_sat(query_chunk, data_chunk);
                    }
                }
                for (int d = packed_bytes; d < dptr->dim; ++d) {
                    if (dptr->full_absdiff) {
                        int diff = (int)(uint8_t)pQ_ptr[d] - (int)(uint8_t)pV[d];
                        ((uint8_t *)pD)[d] = diff < 0 ? -diff : diff;
                        continue;
                    }
                    int diff = (int)pQ_ptr[d] - (int)pV[d];
                    if (diff > 127)
                        diff = 127;
                    if (diff < -128)
                        diff = -128;
                    pD[d] = (int8_t)diff;
                }

                if (dptr->enable_prefetch && k + 8 < count) {
                    Q6_l2fetch_AR((void *)(pV + 8 * dptr->dim), (128 << 16) | (128 << 8) | 1);
                }

                global_v_offset++;
                local_candidates++;
                if (global_v_offset >= dptr->max_candidates_per_query)
                    break;
            }
            if (global_v_offset >= dptr->max_candidates_per_query)
                break;
        }
    }
    if (dptr->worker_query_counts && worker_id < 32) {
        dptr->worker_query_counts[worker_id] = local_queries;
        dptr->worker_candidate_counts[worker_id] = local_candidates;
        dptr->worker_elapsed_us[worker_id] = HAP_perf_get_time_us() - worker_start;
    }
    worker_pool_synctoken_jobdone(dptr->token);
}

int calculator_compute_distances_all_queries_hvx_profiled(
    remote_handle64 h, int32 dim, const int8 *all_batch_q, int all_qLen, const int8 *all_batch_v,
    int all_vLen, int8 *all_batch_diff_out, int all_diffLen, const int32 *cluster_sizes,
    int cluster_sizesLen, uint64 *profile_out, int profile_outLen, int32 nq, int32 actural_cand,
    int32 max_candidates_per_query, int32 enable_prefetch) {
    uint64_t start_time = HAP_perf_get_time_us();

    int numWorkers = num_hvx128_contexts;
    if (numWorkers <= 0)
        numWorkers = 1;

    worker_synctoken_t token;
    worker_pool_synctoken_init(&token, numWorkers);

    unsigned int jobCounter = 0;
    unsigned int workerCounter = 0;
    uint64_t worker_query_counts[32];
    uint64_t worker_candidate_counts[32];
    uint64_t worker_elapsed_us[32];
    for (int i = 0; i < 32; i++) {
        worker_query_counts[i] = 0;
        worker_candidate_counts[i] = 0;
        worker_elapsed_us[i] = 0;
    }

    hvx_job_args_t dptr;
    dptr.token = &token;
    dptr.jobCounter = &jobCounter;
    dptr.workerCounter = &workerCounter;
    dptr.nq = nq;
    dptr.dim = dim;
    dptr.actural_cand = actural_cand;
    dptr.max_candidates_per_query = max_candidates_per_query;
    dptr.enable_prefetch = enable_prefetch & 1;
    dptr.full_absdiff = (enable_prefetch & 2) != 0;
    dptr.q = all_batch_q;
    dptr.v = all_batch_v;
    dptr.diff = all_batch_diff_out;
    dptr.size = cluster_sizes;
    dptr.worker_query_counts = worker_query_counts;
    dptr.worker_candidate_counts = worker_candidate_counts;
    dptr.worker_elapsed_us = worker_elapsed_us;

    worker_pool_job_t job;
    job.fptr = hvx_dist_callback;
    job.dptr = (void *)&dptr;

    for (int j = 0; j < numWorkers; j++) {

        worker_pool_submit(NULL, job);
    }

    worker_pool_synctoken_wait(&token);

    uint64_t total_time = HAP_perf_get_time_us() - start_time;
    uint64_t total_queries = 0;
    uint64_t total_candidates = 0;
    uint64_t min_queries = UINT64_MAX;
    uint64_t max_queries = 0;
    uint64_t sum_worker_us = 0;
    uint64_t min_worker_us = UINT64_MAX;
    uint64_t max_worker_us = 0;

    for (int i = 0; i < numWorkers && i < 32; i++) {
        uint64_t q = worker_query_counts[i];
        uint64_t c = worker_candidate_counts[i];
        uint64_t us = worker_elapsed_us[i];
        total_queries += q;
        total_candidates += c;
        if (q < min_queries)
            min_queries = q;
        if (q > max_queries)
            max_queries = q;
        if (us < min_worker_us)
            min_worker_us = us;
        if (us > max_worker_us)
            max_worker_us = us;
        sum_worker_us += us;
    }

    if (min_queries == UINT64_MAX)
        min_queries = 0;
    if (min_worker_us == UINT64_MAX)
        min_worker_us = 0;

    if (profile_out && profile_outLen >= 11) {
        profile_out[0] = total_time;
        profile_out[1] = (uint64)numWorkers;
        profile_out[2] = total_queries;
        profile_out[3] = total_candidates;
        profile_out[4] = total_candidates * (uint64)dim;
        profile_out[5] = min_queries;
        profile_out[6] = max_queries;
        profile_out[7] = total_queries;
        profile_out[8] = min_worker_us;
        profile_out[9] = max_worker_us;
        profile_out[10] = sum_worker_us;
    }

    FARF(RUNTIME_HIGH, "DSP WorkerPool Cost %llu us (Workers: %d) #######", total_time, numWorkers);

    return AEE_SUCCESS;
}

int calculator_compute_distances_all_queries_hvx(remote_handle64 h, int32 dim, const int8 *all_batch_q,
                                                 int all_qLen, const int8 *all_batch_v, int all_vLen,
                                                 int8 *all_batch_diff_out, int all_diffLen,
                                                 const int32 *cluster_sizes, int cluster_sizesLen, int32 nq,
                                                 int32 actural_cand, int32 max_candidates_per_query) {
    uint64 profile_out[11];
    return calculator_compute_distances_all_queries_hvx_profiled(
        h, dim, all_batch_q, all_qLen, all_batch_v, all_vLen, all_batch_diff_out, all_diffLen,
        cluster_sizes, cluster_sizesLen, profile_out, 11, nq, actural_cand, max_candidates_per_query, 1);
}

int calculator_fast_quantize(remote_handle64 _h, const float *data, int dataLen, const float *mins,
                             int minsLen, const float *inv_ranges, int inv_rangesLen, uint8 *codes,
                             int codesLen, const float *temp_buf, int temp_bufLen, const float *out_buf,
                             int out_buf_Len, int32 total_vec, int32 dim) {
    if (!data || !mins || !inv_ranges || !codes)
        return -1;

    FARF(ALWAYS, "####### Quantize Start: total_vec=%d, dim=%d", total_vec, dim);

    float __attribute__((aligned(128))) safe_in[32];
    float __attribute__((aligned(128))) safe_mins[32];
    float __attribute__((aligned(128))) safe_invs[32];
    float __attribute__((aligned(128))) safe_temp[32];
    float __attribute__((aligned(128))) safe_res[32];

    for (int i = 0; i < 1; i++) {
        const float *pIn = &data[i * 128];
        const float *pMins = mins;
        const float *pInvs = inv_ranges;
        float *pTemp = (float *)&temp_buf[i * 128];
        float *pRes = (float *)&out_buf[i * 128];
        uint8 *pOut = &codes[i * 128];

        for (int v = 0; v < 4; v++) {
            int offset = v * 32;
            float *s1 = (float *)&pIn[offset];
            float *s2 = (float *)&pMins[offset];
            float *s3 = (float *)&pInvs[offset];
            float *d1 = &pTemp[offset];
            float *d2 = &pRes[offset];

            FARF(ALWAYS, "#######V-Loop [%d]: pIn=%p, pMins=%p, pInvs=%p, pTemp=%p, pRes=%p", v, s1, s2, s3,
                 d1, d2);

            uintptr_t align_mask =
                (uintptr_t)s1 | (uintptr_t)s2 | (uintptr_t)s3 | (uintptr_t)d1 | (uintptr_t)d2;

            if ((align_mask & 0x7F) == 0) {

                FARF(ALWAYS, "#######V-Loop [%d]: Path A (Aligned)", v);

                FARF(ALWAYS, "#######V-Loop [%d]: Calling sub_af...", v);
                qhblas_hvx_vector_sub_af(s1, s2, d1, 32);

                FARF(ALWAYS, "#######V-Loop [%d]: Calling hadamard_af...", v);
                qhblas_hvx_vector_hadamard_af(d1, s3, d2, 32);

                FARF(ALWAYS, "#######V-Loop [%d]: Aligned Path Done", v);
            } else {

                FARF(ALWAYS, "#######V-Loop [%d]: Path B (Unaligned! Mask=0x%x)", v,
                     (unsigned int)(align_mask & 0x7F));

                memcpy(safe_in, s1, 32 * sizeof(float));
                memcpy(safe_mins, s2, 32 * sizeof(float));
                memcpy(safe_invs, s3, 32 * sizeof(float));

                FARF(ALWAYS, "#######V-Loop [%d]: Calling sub_af (Safe)...", v);
                qhblas_hvx_vector_sub_af(safe_in, safe_mins, safe_temp, 32);

                FARF(ALWAYS, "#######V-Loop [%d]: Calling hadamard_af (Safe)...", v);
                qhblas_hvx_vector_hadamard_af(safe_temp, safe_invs, safe_res, 32);

                memcpy(d1, safe_temp, 32 * sizeof(float));
                memcpy(d2, safe_res, 32 * sizeof(float));

                FARF(ALWAYS, "#######V-Loop [%d]: Unaligned Path Done", v);
            }
        }

        FARF(ALWAYS, "####### Starting Scalar Quantization for i=%d", i);
        for (int k = 0; k < 128; k++) {
            float val = pRes[k];
            if (val < 0.0f)
                val = 0.0f;
            else if (val > 255.0f)
                val = 255.0f;
            pOut[k] = (uint8)(val + 0.5f);
        }
    }

    FARF(ALWAYS, "####### Quantize Success");
    return 0;
}
