#include "AEEStdErr.h"
#include "calculator.h"
#include "calculator_test.h"
#include "index_update.h"
#include "rpcmem.h"
#include <stdlib.h>
#include <stdio.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <errno.h>
#include <stdint.h>
#include "remote.h"
#include "os_defines.h"
#include <string.h>
#include "dsp_capabilities_utils.h"
#include <time.h>
#include <math.h>
#include <arm_neon.h>
#include <pthread.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>

#define QUERY_NUM 10000
#define DEFAULT_BATCH_SIZE 100
#define DEFAULT_MAX_CANDIDATES_PER_QUERY 25000
#define MAX_CANDIDATES_PER_QUERY_LIMIT 200000
#define ARRAY_SIZE 4096
#define DSP_PROFILE_FIELDS 11
#define DEFAULT_ACTUAL_CAND 200
#define DEFAULT_RERANK_MULTIPLIER 20
#define RESULT_DIR "/data/local/tmp/calculator_results"
#define RESULT_CSV_PATH "/data/local/tmp/calculator_results/heterogeneous_ablation_results.csv"
#define UPDATE_RESULT_CSV_PATH "/data/local/tmp/calculator_results/dynamic_update_results.csv"
#define DEFAULT_UPDATE_OUTPUT_PREFIX "/data/local/tmp/calculator_results/dynamic_update"

typedef struct {
    remote_handle64 handle;
    int32_t dim;
    int8_t *q;
    int8_t *v;
    int8_t *out_diff;
    int32_t *cluster_sizes;
    int32_t nq;
    int32_t act_cand;
    int32_t max_candidates_per_query;
    int32_t enable_prefetch;
    uint64_t profile_out[DSP_PROFILE_FIELDS];
    double host_call_ms;
    int nErr;
} dsp_async_args_t;

void *dsp_worker_thread(void *data) {
    dsp_async_args_t *args = (dsp_async_args_t *)data;
    struct timespec start, end;
    memset(args->profile_out, 0, sizeof(args->profile_out));
    clock_gettime(CLOCK_MONOTONIC, &start);
    args->nErr = calculator_compute_distances_all_queries_hvx_profiled(
        args->handle, args->dim, args->q, args->nq * args->act_cand * args->dim, args->v,
        args->nq * args->max_candidates_per_query * args->dim, args->out_diff,
        args->nq * args->max_candidates_per_query * args->dim, args->cluster_sizes,
        args->nq * args->act_cand, (uint64 *)args->profile_out, DSP_PROFILE_FIELDS, args->nq,
        args->act_cand, args->max_candidates_per_query, args->enable_prefetch);
    clock_gettime(CLOCK_MONOTONIC, &end);
    args->host_call_ms = (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1e6;
    return NULL;
}

typedef struct ScoredCandidate ScoredCandidate;

typedef struct {
    int8_t *collected_q;
    int8_t *collected_v;
    int8_t *collected_diff;
    int32_t *collected_cid;
    int32_t *all_cluster_sizes;
    int32_t *all_dsp_out_ids;
    int32_t *current_batch_size;
    float *batch_dists;
    ScoredCandidate *batch_scored;
    ScoredCandidate *ranked_centers;
    UpdateScoredCandidate *batch_base_scored;
} PipelineBuffer;

unsigned char in1[ARRAY_SIZE], in2[ARRAY_SIZE], out[ARRAY_SIZE];
typedef struct {
    int dim;
    int bits;
    int total_vec;
    int levels;
    int num_clusters;
    int host_malloc;

    float *d_cluster_mins;
    float *d_cluster_scales;
    int32 *d_vec_to_cluster;
    int8_t *d_codes;
} ClusterSQData;

typedef struct {
    int fd;
    size_t size_bytes;
    int dim;
    int total_vec;
    size_t row_bytes;
    const unsigned char *mapped;
} BaseFvecsMap;

struct ScoredCandidate {
    int32_t id;
    float dist;
};
static inline void copy_128b_neon(int8_t *dst, const int8_t *src) {
    int8x16_t v0 = vld1q_s8(src);
    int8x16_t v1 = vld1q_s8(src + 16);
    int8x16_t v2 = vld1q_s8(src + 32);
    int8x16_t v3 = vld1q_s8(src + 48);
    int8x16_t v4 = vld1q_s8(src + 64);
    int8x16_t v5 = vld1q_s8(src + 80);
    int8x16_t v6 = vld1q_s8(src + 96);
    int8x16_t v7 = vld1q_s8(src + 112);

    vst1q_s8(dst, v0);
    vst1q_s8(dst + 16, v1);
    vst1q_s8(dst + 32, v2);
    vst1q_s8(dst + 48, v3);
    vst1q_s8(dst + 64, v4);
    vst1q_s8(dst + 80, v5);
    vst1q_s8(dst + 96, v6);
    vst1q_s8(dst + 112, v7);
}
ClusterSQData read_cluster_sq_to_rpcmem(const char *filename) {
    ClusterSQData sq_data;
    const char *host_malloc_env = getenv("CALC_EXP_HOST_SQ_MALLOC");
    int use_host_malloc = host_malloc_env && atoi(host_malloc_env) != 0;
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        perror("Could not open file");
        exit(1);
    }
    memset(&sq_data, 0, sizeof(sq_data));

    int header[4];
    fread(header, sizeof(int), 4, fp);
    sq_data.dim = header[0];
    sq_data.bits = header[1];
    sq_data.total_vec = header[2];
    sq_data.num_clusters = header[3];
    sq_data.levels = 1 << sq_data.bits;
    sq_data.host_malloc = use_host_malloc;

    if (!use_host_malloc)
        rpcmem_init();
    int heapid = RPCMEM_HEAP_ID_SYSTEM;

    size_t mins_size = sq_data.num_clusters * sq_data.dim * sizeof(float);
    sq_data.d_cluster_mins = use_host_malloc
                                 ? (float *)malloc(mins_size)
                                 : (float *)rpcmem_alloc(heapid, RPCMEM_DEFAULT_FLAGS, mins_size);

    float *temp_maxs = (float *)malloc(mins_size);
    sq_data.d_cluster_scales = use_host_malloc
                                   ? (float *)malloc(mins_size)
                                   : (float *)rpcmem_alloc(heapid, RPCMEM_DEFAULT_FLAGS, mins_size);
    if (!sq_data.d_cluster_mins || !temp_maxs || !sq_data.d_cluster_scales) {
        fprintf(stderr, "ERROR: failed to allocate SQ min/max buffers\n");
        fclose(fp);
        exit(1);
    }

    for (int c = 0; c < sq_data.num_clusters; ++c) {
        float *current_min_ptr = sq_data.d_cluster_mins + c * sq_data.dim;
        float *current_max_ptr = temp_maxs + c * sq_data.dim;
        float *current_scale_ptr = sq_data.d_cluster_scales + c * sq_data.dim;

        fread(current_min_ptr, sizeof(float), sq_data.dim, fp);
        fread(current_max_ptr, sizeof(float), sq_data.dim, fp);

        for (int d = 0; d < sq_data.dim; ++d) {
            float diff = current_max_ptr[d] - current_min_ptr[d];
            current_scale_ptr[d] = (diff < 1e-6f) ? 1e-6f : diff;
        }
    }
    free(temp_maxs);

    size_t v2c_size = sq_data.total_vec * sizeof(int);
    sq_data.d_vec_to_cluster = use_host_malloc
                                   ? (int32 *)malloc(v2c_size)
                                   : (int32 *)rpcmem_alloc(heapid, RPCMEM_DEFAULT_FLAGS, v2c_size);
    if (!sq_data.d_vec_to_cluster) {
        fprintf(stderr, "ERROR: failed to allocate SQ vec_to_cluster buffer\n");
        fclose(fp);
        exit(1);
    }
    fread(sq_data.d_vec_to_cluster, sizeof(int), sq_data.total_vec, fp);

    size_t codes_size = sq_data.total_vec * sq_data.dim * sizeof(uint8_t);
    sq_data.d_codes = use_host_malloc ? (int8_t *)malloc(codes_size)
                                      : (int8_t *)rpcmem_alloc(heapid, RPCMEM_DEFAULT_FLAGS, codes_size);
    if (!sq_data.d_codes) {
        fprintf(stderr, "ERROR: failed to allocate SQ code buffer (%zu bytes)\n", codes_size);
        fclose(fp);
        exit(1);
    }

    fread(sq_data.d_codes, sizeof(uint8_t), sq_data.total_vec * sq_data.dim, fp);
    uint8_t *codes_u8 = (uint8_t *)sq_data.d_codes;
    int8_t *codes_i8 = (int8_t *)sq_data.d_codes;
    size_t total_elements = (size_t)sq_data.total_vec * sq_data.dim;
    for (size_t i = 0; i < total_elements; ++i) {

        codes_i8[i] = (int8_t)((int)codes_u8[i] - 128);
    }
    fclose(fp);
    printf("Loaded SQ data via %s: %d clusters, %d vecs\n", use_host_malloc ? "host malloc" : "rpcmem",
           sq_data.num_clusters, sq_data.total_vec);
    return sq_data;
}

float *read_queries_to_rpcmem_flat(const char *filename, int *out_num, int *out_dim) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        perror("Could not open query file");
        exit(1);
    }

    int dim;
    if (fread(&dim, sizeof(int), 1, fp) != 1) {
        fclose(fp);
        return NULL;
    }
    *out_dim = dim;

    fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    int bytes_per_vec = sizeof(int) + dim * sizeof(float);
    int num_queries = (int)(file_size / bytes_per_vec);
    *out_num = num_queries;

    rpcmem_init();
    size_t total_size = (size_t)num_queries * dim * sizeof(float);
    float *data = (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total_size);

    if (!data) {
        fprintf(stderr, "rpcmem allocation failed\n");
        fclose(fp);
        exit(1);
    }

    for (int i = 0; i < num_queries; i++) {
        int temp_dim;

        if (fread(&temp_dim, sizeof(int), 1, fp) != 1)
            break;

        fread(data + (i * dim), sizeof(float), dim, fp);
    }

    fclose(fp);
    printf("Loaded query vectors: %d vecs, dim: %d\n", num_queries, dim);
    return data;
}

static int load_base_fvecs_map(const char *filename, int expected_dim, int expected_total,
                               BaseFvecsMap *out_map) {
    int fd;
    off_t size_bytes;
    size_t row_bytes;
    int total_vec;
    void *mapped;
    int32_t dim_header;

    memset(out_map, 0, sizeof(*out_map));
    out_map->fd = -1;
    fd = open(filename, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: failed to open base fvecs %s: %s\n", filename, strerror(errno));
        return -1;
    }

    size_bytes = lseek(fd, 0, SEEK_END);
    if (size_bytes <= 0) {
        fprintf(stderr, "ERROR: failed to size base fvecs %s\n", filename);
        close(fd);
        return -1;
    }
    if (lseek(fd, 0, SEEK_SET) < 0) {
        fprintf(stderr, "ERROR: failed to rewind base fvecs %s\n", filename);
        close(fd);
        return -1;
    }
    if (read(fd, &dim_header, sizeof(dim_header)) != (ssize_t)sizeof(dim_header)) {
        fprintf(stderr, "ERROR: failed to read base fvecs header %s\n", filename);
        close(fd);
        return -1;
    }
    if (dim_header != expected_dim) {
        fprintf(stderr, "ERROR: base dim mismatch %s: file=%d expected=%d\n", filename, dim_header,
                expected_dim);
        close(fd);
        return -1;
    }

    row_bytes = sizeof(int32_t) + (size_t)expected_dim * sizeof(float);
    if ((size_t)size_bytes % row_bytes != 0) {
        fprintf(stderr, "ERROR: invalid base fvecs layout %s\n", filename);
        close(fd);
        return -1;
    }
    total_vec = (int)((size_t)size_bytes / row_bytes);
    if (expected_total > 0 && total_vec < expected_total) {
        fprintf(stderr, "ERROR: base total mismatch %s: file=%d expected_at_least=%d\n", filename,
                total_vec, expected_total);
        close(fd);
        return -1;
    }

    mapped = mmap(NULL, (size_t)size_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        fprintf(stderr, "ERROR: mmap base fvecs failed %s: %s\n", filename, strerror(errno));
        close(fd);
        return -1;
    }

    out_map->fd = fd;
    out_map->size_bytes = (size_t)size_bytes;
    out_map->dim = expected_dim;
    out_map->total_vec = total_vec;
    out_map->row_bytes = row_bytes;
    out_map->mapped = (const unsigned char *)mapped;
    printf("Mapped base vectors: %d vecs, dim: %d\n", total_vec, expected_dim);
    return 0;
}

static void close_base_fvecs_map(BaseFvecsMap *map) {
    if (!map)
        return;
    if (map->mapped)
        munmap((void *)map->mapped, map->size_bytes);
    if (map->fd >= 0)
        close(map->fd);
    memset(map, 0, sizeof(*map));
    map->fd = -1;
}

static inline const float *base_fvec_at(const BaseFvecsMap *map, int32_t vid) {
    const unsigned char *row_ptr;
    if (!map || !map->mapped || vid < 0 || vid >= map->total_vec)
        return NULL;
    row_ptr = map->mapped + (size_t)vid * map->row_bytes + sizeof(int32_t);
    return (const float *)row_ptr;
}

static int load_insert_cluster_ids(const char *filename, int expected_count, int num_clusters,
                                   int32_t **out_ids) {
    FILE *fp;
    long file_size;
    int32_t *ids;
    int count;

    if (!filename || !filename[0] || !out_ids || expected_count < 0 || num_clusters <= 0)
        return -1;
    *out_ids = NULL;

    fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: failed to open insert cluster id file %s: %s\n", filename, strerror(errno));
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    file_size = ftell(fp);
    if (file_size < 0 || file_size % (long)sizeof(int32_t) != 0) {
        fprintf(stderr, "ERROR: invalid insert cluster id file layout %s\n", filename);
        fclose(fp);
        return -1;
    }
    count = (int)(file_size / (long)sizeof(int32_t));
    if (count != expected_count) {
        fprintf(stderr, "ERROR: insert cluster id count mismatch %s: file=%d expected=%d\n", filename,
                count, expected_count);
        fclose(fp);
        return -1;
    }
    ids = (int32_t *)malloc((size_t)count * sizeof(int32_t));
    if (count > 0 && !ids) {
        fclose(fp);
        return -1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        free(ids);
        fclose(fp);
        return -1;
    }
    if (count > 0 && fread(ids, sizeof(int32_t), (size_t)count, fp) != (size_t)count) {
        free(ids);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    for (int i = 0; i < count; i++) {
        if (ids[i] < 0 || ids[i] >= num_clusters) {
            fprintf(stderr, "ERROR: invalid insert cluster id at %d: %d not in [0,%d)\n", i, ids[i],
                    num_clusters);
            free(ids);
            return -1;
        }
    }

    *out_ids = ids;
    return 0;
}

static inline float exact_l2_distance(const float *q, const float *v, int dim) {
    float l2 = 0.0f;
    for (int d = 0; d < dim; d++) {
        float diff = q[d] - v[d];
        l2 += diff * diff;
    }
    return l2;
}

static char *read_candidate_line(FILE *fp, size_t *out_len) {
    size_t cap = 16384;
    size_t len = 0;
    char *line = (char *)malloc(cap);
    int ch;

    if (!line)
        return NULL;

    while ((ch = fgetc(fp)) != EOF) {
        if (len + 1 >= cap) {
            size_t new_cap = cap * 2;
            char *new_line = (char *)realloc(line, new_cap);
            if (!new_line) {
                free(line);
                return NULL;
            }
            line = new_line;
            cap = new_cap;
        }
        line[len++] = (char)ch;
        if (ch == '\n')
            break;
    }

    if (len == 0 && ch == EOF) {
        free(line);
        return NULL;
    }

    line[len] = '\0';
    if (out_len)
        *out_len = len;
    return line;
}

int32 *read_candidate_clusters_to_rpcmem(const char *filename, int nq, int *out_topk) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        perror("Could not open candidate cluster file");
        exit(1);
    }

    size_t line_len = 0;
    char *line_buffer = read_candidate_line(fp, &line_len);
    int topk = 0;
    if (line_buffer) {
        char *temp_line = strdup(line_buffer);
        char *token = strtok(temp_line, ",");
        while (token) {
            if (strlen(token) > 0 && *token != '\n')
                topk++;
            token = strtok(NULL, ",");
        }
        free(temp_line);
        free(line_buffer);
    }
    if (topk <= 0) {
        fprintf(stderr, "Empty or invalid candidate cluster file: %s\n", filename);
        fclose(fp);
        exit(1);
    }
    *out_topk = topk;
    fseek(fp, 0, SEEK_SET);

    rpcmem_init();
    size_t total_elements = (size_t)nq * topk;
    int32 *data =
        (int32 *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total_elements * sizeof(int32));

    if (!data) {
        fprintf(stderr, "Candidate cluster rpcmem allocation failed\n");
        fclose(fp);
        exit(1);
    }

    int row = 0;
    while (row < nq && (line_buffer = read_candidate_line(fp, &line_len)) != NULL) {
        int col = 0;
        char *token = strtok(line_buffer, ",");
        for (int i = 0; i < topk; i++) {
            data[row * topk + i] = -1;
        }
        while (token && col < topk) {
            data[row * topk + col] = (int32)atoi(token);
            token = strtok(NULL, ",");
            col++;
        }
        free(line_buffer);
        row++;
    }

    if (row != nq) {
        fprintf(stderr, "Warning: read %d rows, expected %d queries\n", row, nq);
    }

    fclose(fp);
    printf("Loaded candidate clusters into rpcmem: %d rows of %d clusters\n", row, topk);
    return data;
}

float compute_recall_at_k(const int32_t *gt, int gt_dim, const int32_t *pred, int pred_nq_offset, int K) {
    int hits = 0;
    const int32_t *current_pred = pred + pred_nq_offset;

    for (int i = 0; i < K; i++) {
        int32_t p_id = current_pred[i];
        for (int j = 0; j < K; j++) {
            if (p_id == gt[j]) {
                hits++;
                break;
            }
        }
    }
    return (float)hits / (float)K;
}

int32_t *d_assign_ids = NULL;
int32_t *d_assign_offsets = NULL;
int32_t total_ids_count = 0;
int32_t num_clusters = 0;
void read_variable_assignments(const char *filename) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "Could not open cluster assignments %s\n", filename);
        exit(1);
    }

    total_ids_count = 0;
    num_clusters = 0;

    int len;
    while (fread(&len, sizeof(int), 1, fp) == 1) {
        total_ids_count += len;
        num_clusters++;
        fseek(fp, len * 4, SEEK_CUR);
    }

    d_assign_ids = (int32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                           total_ids_count * sizeof(int32_t));
    d_assign_offsets = (int32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                               (num_clusters + 1) * sizeof(int32_t));
    if (!d_assign_ids || !d_assign_offsets) {
        fprintf(stderr, "Cluster assignment rpcmem allocation failed\n");
        fclose(fp);
        exit(1);
    }

    fseek(fp, 0, SEEK_SET);
    int32_t current_offset = 0;
    for (int i = 0; i < num_clusters; i++) {
        fread(&len, sizeof(int), 1, fp);
        d_assign_offsets[i] = current_offset;
        fread(d_assign_ids + current_offset, sizeof(int32_t), len, fp);
        current_offset += len;
    }
    d_assign_offsets[num_clusters] = current_offset;

    fclose(fp);
}

int32_t *read_gt_to_rpcmem(const char *filename, int *out_num, int *out_k) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "Could not open ground truth file %s\n", filename);
        return NULL;
    }

    int k;
    fread(&k, sizeof(int), 1, fp);
    *out_k = k;

    fseek(fp, 0, SEEK_END);
    int num_rows = (int)(ftell(fp) / (4 + k * 4));
    fseek(fp, 0, SEEK_SET);
    *out_num = num_rows;

    size_t total_size = (size_t)num_rows * k * sizeof(int32_t);
    int32_t *data = (int32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total_size);

    if (data) {
        for (int i = 0; i < num_rows; i++) {
            fseek(fp, 4, SEEK_CUR);
            fread(data + (i * k), sizeof(int32_t), k, fp);
        }
    }

    fclose(fp);
    printf("Loaded ground truth: %d rows of %d IDs\n", num_rows, k);
    return data;
}

void free_sq_data(ClusterSQData *data, float *q_d_data) {
    if (data->host_malloc) {
        free(data->d_cluster_mins);
        free(data->d_cluster_scales);
        free(data->d_vec_to_cluster);
        free(data->d_codes);
    } else {
        if (data->d_cluster_mins)
            rpcmem_free(data->d_cluster_mins);
        if (data->d_cluster_scales)
            rpcmem_free(data->d_cluster_scales);
        if (data->d_vec_to_cluster)
            rpcmem_free(data->d_vec_to_cluster);
        if (data->d_codes)
            rpcmem_free(data->d_codes);
    }
    if (q_d_data)
        rpcmem_free(q_d_data);
    rpcmem_deinit();
}

int compare_candidates(const void *a, const void *b) {
    float d1 = ((ScoredCandidate *)a)->dist;
    float d2 = ((ScoredCandidate *)b)->dist;
    if (d1 < d2)
        return -1;
    if (d1 > d2)
        return 1;
    return 0;
}
static inline float refine_l2_neon_128(const float *q_ptr, const float *c_mins, const float *c_scales,
                                       const int8_t *v_codes, float inv_levels) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t v_inv = vdupq_n_f32(inv_levels);
    float32x4_t v_128 = vdupq_n_f32(128.0f);

    for (int d = 0; d < 128; d += 8) {
        int8x8_t code_i8 = vld1_s8(v_codes + d);
        int16x8_t code_i16 = vmovl_s8(code_i8);

        int16x4_t low16 = vget_low_s16(code_i16);
        int16x4_t high16 = vget_high_s16(code_i16);

        int32x4_t low32 = vmovl_s16(low16);
        int32x4_t high32 = vmovl_s16(high16);

        float32x4_t code_low_f = vcvtq_f32_s32(low32);
        float32x4_t code_high_f = vcvtq_f32_s32(high32);

        float32x4_t q0 = vld1q_f32(q_ptr + d);
        float32x4_t q1 = vld1q_f32(q_ptr + d + 4);

        float32x4_t min0 = vld1q_f32(c_mins + d);
        float32x4_t min1 = vld1q_f32(c_mins + d + 4);

        float32x4_t scale0 = vld1q_f32(c_scales + d);
        float32x4_t scale1 = vld1q_f32(c_scales + d + 4);

        float32x4_t v0 = vmlaq_f32(min0, vaddq_f32(code_low_f, v_128), vmulq_f32(scale0, v_inv));
        float32x4_t v1 = vmlaq_f32(min1, vaddq_f32(code_high_f, v_128), vmulq_f32(scale1, v_inv));

        float32x4_t diff0 = vsubq_f32(q0, v0);
        float32x4_t diff1 = vsubq_f32(q1, v1);

        acc0 = vmlaq_f32(acc0, diff0, diff0);
        acc1 = vmlaq_f32(acc1, diff1, diff1);
    }

    float32x4_t acc = vaddq_f32(acc0, acc1);

#if defined(__aarch64__)
    return vaddvq_f32(acc);
#else
    return vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 1) + vgetq_lane_f32(acc, 2) +
           vgetq_lane_f32(acc, 3);
#endif
}
static inline float weighted_l1_neon_128(const int8_t *diff_ptr, const float *weights) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);

    for (int d = 0; d < 128; d += 8) {
        int8x8_t v_i8 = vld1_s8(diff_ptr + d);

        int16x8_t v_i16 = vmovl_s8(v_i8);
        int16x8_t v_min = vdupq_n_s16(-127);
        v_i16 = vmaxq_s16(v_i16, v_min);
        v_i16 = vabsq_s16(v_i16);

        int16x4_t low16 = vget_low_s16(v_i16);
        int16x4_t high16 = vget_high_s16(v_i16);

        int32x4_t low32 = vmovl_s16(low16);
        int32x4_t high32 = vmovl_s16(high16);

        float32x4_t low_f = vcvtq_f32_s32(low32);
        float32x4_t high_f = vcvtq_f32_s32(high32);

        float32x4_t w0 = vld1q_f32(weights + d);
        float32x4_t w1 = vld1q_f32(weights + d + 4);

        acc0 = vmlaq_f32(acc0, low_f, w0);
        acc1 = vmlaq_f32(acc1, high_f, w1);
    }

    float32x4_t acc = vaddq_f32(acc0, acc1);

#if defined(__aarch64__)
    return vaddvq_f32(acc);
#else
    return vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 1) + vgetq_lane_f32(acc, 2) +
           vgetq_lane_f32(acc, 3);
#endif
}

static inline void swap_candidates(ScoredCandidate *a, ScoredCandidate *b) {
    ScoredCandidate temp = *a;
    *a = *b;
    *b = temp;
}

void quick_select(ScoredCandidate *a, int left, int right, int k) {
    if (left >= right)
        return;

    float pivot = a[left + (right - left) / 2].dist;

    int i = left, j = right;
    while (i <= j) {
        while (a[i].dist < pivot)
            i++;
        while (a[j].dist > pivot)
            j--;
        if (i <= j) {
            swap_candidates(&a[i], &a[j]);
            i++;
            j--;
        }
    }

    if (left < j && k <= j) {
        quick_select(a, left, j, k);
    }

    if (i < right && k >= i) {
        quick_select(a, i, right, k);
    }
}

typedef struct {
    int dim;
    int bits;
    int num_clusters;
    float *cluster_mins;
    float *cluster_maxs;
} ClusterScalarQuantizer;

float *read_fvecs(const char *filename, int *num_vecs, int *dim) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        printf("Could not open file: %s\n", filename);
        return NULL;
    }

    if (fread(dim, 4, 1, f) != 1) {
        fclose(f);
        return NULL;
    }
    rewind(f);

    int count = 0;
    int d;
    while (fread(&d, 4, 1, f) == 1) {
        fseek(f, d * sizeof(float), SEEK_CUR);
        count++;
    }
    *num_vecs = count;
    rewind(f);

    float *data = (float *)malloc((size_t)(*num_vecs) * (*dim) * sizeof(float));
    if (!data) {
        printf("Failed to allocate %zu bytes\n", (size_t)(*num_vecs) * (*dim) * sizeof(float));
        fclose(f);
        return NULL;
    }

    for (int i = 0; i < *num_vecs; i++) {
        fread(&d, 4, 1, f);
        fread(data + i * (*dim), sizeof(float), *dim, f);
    }
    fclose(f);
    return data;
}

int **read_ivecs(const char *filename, int *num_clusters, int **cluster_sizes) {
    FILE *f = fopen(filename, "rb");
    if (!f)
        return NULL;

    *num_clusters = 0;
    int temp_d;
    while (fread(&temp_d, 4, 1, f) == 1) {
        (*num_clusters)++;
        fseek(f, temp_d * 4, SEEK_CUR);
    }
    rewind(f);

    int **clusters = (int **)malloc(*num_clusters * sizeof(int *));
    *cluster_sizes = (int *)malloc(*num_clusters * sizeof(int));
    for (int i = 0; i < *num_clusters; i++) {
        fread(&(*cluster_sizes)[i], 4, 1, f);
        clusters[i] = (int *)malloc((*cluster_sizes)[i] * sizeof(int));
        fread(clusters[i], 4, (*cluster_sizes)[i], f);
    }
    fclose(f);
    return clusters;
}

void compute_ranges(ClusterScalarQuantizer *csq, float *data, int **clusters, int *cluster_sizes,
                    int total_vec) {
    int dim = csq->dim;
    for (int c = 0; c < csq->num_clusters; c++) {
        for (int k = 0; k < dim; k++) {
            csq->cluster_mins[c * dim + k] = 1e30f;
            csq->cluster_maxs[c * dim + k] = -1e30f;
        }
        for (int i = 0; i < cluster_sizes[c]; i++) {
            int vec_id = clusters[c][i];
            for (int k = 0; k < dim; k++) {
                float val = data[vec_id * dim + k];
                if (val < csq->cluster_mins[c * dim + k])
                    csq->cluster_mins[c * dim + k] = val;
                if (val > csq->cluster_maxs[c * dim + k])
                    csq->cluster_maxs[c * dim + k] = val;
            }
        }

        for (int k = 0; k < dim; k++) {
            if (fabsf(csq->cluster_maxs[c * dim + k] - csq->cluster_mins[c * dim + k]) < 1e-9f)
                csq->cluster_maxs[c * dim + k] += 1e-6f;
        }
    }
}

void sq_quantification() {
    struct timespec start, end;

    const char *input_file = "/data/local/tmp/calculator_data/sift_base.fvecs";
    const char *cluster_label_file = "/data/local/tmp/calculator_data/balanced_cluster_labels_new.ivecs";
    const char *output_file = "/data/local/tmp/calculator_data/sq_8bit_sift_dsp.fvecs";

    int bits = 8;
    int total_vec, dim, num_clusters;
    int *cluster_sizes = NULL;

    float *data = read_fvecs(input_file, &total_vec, &dim);
    int **clusters = read_ivecs(cluster_label_file, &num_clusters, &cluster_sizes);

    ClusterScalarQuantizer csq;
    csq.dim = dim;
    csq.num_clusters = num_clusters;
    csq.cluster_mins = (float *)malloc(num_clusters * dim * sizeof(float));
    csq.cluster_maxs = (float *)malloc(num_clusters * dim * sizeof(float));
    compute_ranges(&csq, data, clusters, cluster_sizes, total_vec);

    float *inv_ranges = (float *)malloc(num_clusters * dim * sizeof(float));
    for (int i = 0; i < num_clusters * dim; i++) {
        float r = csq.cluster_maxs[i] - csq.cluster_mins[i];
        inv_ranges[i] = 255.0f / (r > 1e-9f ? r : 1e-6f);
    }

    int *vec_to_cluster = (int *)malloc(total_vec * sizeof(int));
    for (int c = 0; c < num_clusters; c++) {
        for (int i = 0; i < cluster_sizes[c]; i++) {
            int vid = clusters[c][i];
            if (vid >= 0 && vid < total_vec)
                vec_to_cluster[vid] = c;
        }
    }

    rpcmem_init();
    remote_handle64 handle = -1;
    calculator_open(calculator_URI "&_dom=adsp", &handle);

    int max_cluster_size = 0;
    for (int c = 0; c < num_clusters; c++)
        if (cluster_sizes[c] > max_cluster_size)
            max_cluster_size = cluster_sizes[c];

    float *d_mins = (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                          num_clusters * dim * sizeof(float));
    int *d_vtc = (int *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total_vec * sizeof(int));
    uint8_t *d_codes = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                               total_vec * dim * sizeof(uint8_t));

    float *i_data = (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                          max_cluster_size * dim * sizeof(float));
    float *i_mins = (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, dim * sizeof(float));
    float *i_invs = (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, dim * sizeof(float));
    uint8_t *i_codes = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                               max_cluster_size * dim * sizeof(uint8_t));
    float *i_temp = (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                          max_cluster_size * dim * sizeof(float));
    float *i_out = (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                         max_cluster_size * dim * sizeof(float));

    memcpy(d_mins, csq.cluster_mins, num_clusters * dim * sizeof(float));
    memcpy(d_vtc, vec_to_cluster, total_vec * sizeof(int));

    printf("Starting DSP Quantization...\n");
    clock_gettime(CLOCK_MONOTONIC, &start);

    for (int c = 0; c < 1; c++) {
        int cluster_size = cluster_sizes[c];
        if (cluster_size <= 0)
            continue;

        for (int i = 0; i < cluster_size; i++) {
            memcpy(i_data + (i * dim), data + (clusters[c][i] * dim), dim * sizeof(float));
        }
        memcpy(i_mins, csq.cluster_mins + (c * dim), dim * sizeof(float));
        memcpy(i_invs, inv_ranges + (c * dim), dim * sizeof(float));

        int nErr = calculator_fast_quantize(handle, i_data, cluster_size * dim, i_mins, dim, i_invs, dim,
                                            i_codes, cluster_size * dim, i_temp, cluster_size * dim, i_out,
                                            cluster_size * dim, cluster_size, dim);

        if (nErr == 0) {

            for (int i = 0; i < cluster_size; i++) {
                memcpy(d_codes + (clusters[c][i] * dim), i_codes + (i * dim), dim);
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &end);
    printf("DSP Pipeline Latency: %f ms\n",
           (end.tv_sec - start.tv_sec) * 1000.0 + (end.tv_nsec - start.tv_nsec) / 1e6);

    FILE *out = fopen(output_file, "wb");
    if (out) {
        int header[4] = {dim, bits, total_vec, num_clusters};
        fwrite(header, sizeof(int), 4, out);
        fwrite(d_mins, sizeof(float), num_clusters * dim, out);
        fwrite(csq.cluster_maxs, sizeof(float), num_clusters * dim, out);
        fwrite(d_vtc, sizeof(int), total_vec, out);
        fwrite(d_codes, sizeof(uint8_t), total_vec * dim, out);
        fclose(out);
    }

    rpcmem_free(d_mins);
    rpcmem_free(d_vtc);
    rpcmem_free(d_codes);
    rpcmem_free(i_data);
    rpcmem_free(i_mins);
    rpcmem_free(i_invs);
    rpcmem_free(i_codes);
    rpcmem_free(i_temp);
    rpcmem_free(i_out);

    rpcmem_deinit();
    calculator_close(handle);

    free(data);
    free(inv_ranges);
    free(vec_to_cluster);
    free(csq.cluster_mins);
    free(csq.cluster_maxs);
    for (int i = 0; i < num_clusters; i++)
        free(clusters[i]);
    free(clusters);
    free(cluster_sizes);
}

typedef enum {
    EXP_CPU_ONLY = 0,
    EXP_DSP_DIFF_ONLY,
    EXP_DSP_DIFF_PREFETCH,
    EXP_NO_DOUBLE_BUFFER,
    EXP_DOUBLE_BUFFER
} ExperimentMode;

typedef struct {
    ExperimentMode mode;
    const char *name;
    int use_dsp;
    int enable_prefetch;
    int double_buffer;
} ExperimentConfig;

typedef struct {
    const float *queries;
    const float *centers;
    const ClusterSQData *sq_data;
    const BaseFvecsMap *base_map;
    const int32_t *candidates;
    const int32_t *gt;
    const float *processed_weights;
    const float *inv_scales_255;
    int q_dim;
    int cand_topk;
    int gt_k;
    int eval_topk;
    int batch_size;
    int actual_cand;
    int rerank_candidates;
    int rerank_percent;
    int max_candidates_per_query;
    int query_count;
    float inv_levels;
    int use_neon_128;
    int exact_rerank;
    int measure_query_window;
    IndexUpdateState *update_state;
} ExperimentData;

typedef struct {
    double total_latency_ms;
    double cpu_prepare_ms;
    double cpu_post_ms;
    double host_dsp_call_ms;
    double dsp_kernel_ms;
    uint64_t candidate_read_bytes;
    uint64_t diff_write_bytes;
    uint64_t total_dsp_queries;
    uint64_t total_dsp_candidates;
    uint64_t worker_count_sum;
    uint64_t worker_min_queries;
    uint64_t worker_max_queries;
    uint64_t worker_query_sum;
    uint64_t worker_min_us;
    uint64_t worker_max_us;
    uint64_t worker_us_sum;
    int dsp_batches;
    float recall_at_10;
    float recall_at_1;
    double response_time_sum_ms;
    long long storage_read_bytes;
    long long query_peak_rss_kib;
    int query_peak_reset;
} ExperimentStats;

static const char *env_or_default(const char *name, const char *fallback);
static int env_int_or_default(const char *name, int fallback);

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static long long read_process_counter(const char *path, const char *key) {
    FILE *fp = fopen(path, "r");
    if (!fp)
        return -1;
    char line[256];
    size_t len = strlen(key);
    long long result = -1;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, key, len) == 0) {
            result = strtoll(line + len, NULL, 10);
            break;
        }
    }
    fclose(fp);
    return result;
}

static long long begin_query_window(const ExperimentData *ed, ExperimentStats *stats) {
    if (!ed->measure_query_window)
        return -1;
    int fd = open("/proc/self/clear_refs", O_WRONLY);
    if (fd >= 0) {
        stats->query_peak_reset = write(fd, "5\n", 2) == 2;
        close(fd);
    }
    return read_process_counter("/proc/self/io", "read_bytes:");
}

static void end_query_window(const ExperimentData *ed, ExperimentStats *stats, long long read_start) {
    if (!ed->measure_query_window)
        return;
    long long read_end = read_process_counter("/proc/self/io", "read_bytes:");
    stats->storage_read_bytes = read_start >= 0 && read_end >= read_start ? read_end - read_start : -1;
    stats->query_peak_rss_kib =
        stats->query_peak_reset ? read_process_counter("/proc/self/status", "VmHWM:") : -1;
}

static void route_centers(const ExperimentData *ed, const float *query, ScoredCandidate *ranked) {
    int dim = ed->q_dim;
    for (int cid = 0; cid < ed->cand_topk; ++cid) {
        const float *center = ed->centers + (size_t)cid * dim;
        float32x4_t sum = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 4 <= dim; d += 4) {
            float32x4_t diff = vsubq_f32(vld1q_f32(query + d), vld1q_f32(center + d));
            sum = vfmaq_f32(sum, diff, diff);
        }
        float distance = vaddvq_f32(sum);
        for (; d < dim; ++d) {
            float diff = query[d] - center[d];
            distance += diff * diff;
        }
        ranked[cid] = (ScoredCandidate){.id = cid, .dist = distance};
    }
    quick_select(ranked, 0, ed->cand_topk - 1, ed->actual_cand - 1);
    qsort(ranked, ed->actual_cand, sizeof(*ranked), compare_candidates);
}

static int parse_query_limit(int available_queries) {
    int query_limit = QUERY_NUM;
    const char *env_limit = getenv("CALC_EXP_QUERY_LIMIT");
    if (env_limit && env_limit[0]) {
        int parsed = atoi(env_limit);
        if (parsed > 0)
            query_limit = parsed;
    }
    if (query_limit > available_queries)
        query_limit = available_queries;
    if (query_limit <= 0)
        query_limit = available_queries;
    return query_limit;
}

static int parse_batch_size(void) {
    int batch_size = env_int_or_default("CALC_EXP_BATCH_SIZE", DEFAULT_BATCH_SIZE);
    if (batch_size <= 0)
        batch_size = DEFAULT_BATCH_SIZE;
    return batch_size;
}

static int parse_max_candidates_per_query(void) {
    int max_candidates =
        env_int_or_default("CALC_EXP_MAX_CANDIDATES_PER_QUERY", DEFAULT_MAX_CANDIDATES_PER_QUERY);
    if (max_candidates <= 0)
        max_candidates = DEFAULT_MAX_CANDIDATES_PER_QUERY;
    if (max_candidates > MAX_CANDIDATES_PER_QUERY_LIMIT)
        max_candidates = MAX_CANDIDATES_PER_QUERY_LIMIT;
    return max_candidates;
}

static int mode_token_enabled(const char *modes, const char *mode_name) {
    char *copy;
    char *token;
    int enabled = 0;

    if (!modes || !modes[0] || strcmp(modes, "all") == 0)
        return 1;
    copy = strdup(modes);
    if (!copy)
        return 0;
    token = strtok(copy, ",");
    while (token) {
        while (*token == ' ' || *token == '\t')
            token++;
        if (strcmp(token, mode_name) == 0) {
            enabled = 1;
            break;
        }
        token = strtok(NULL, ",");
    }
    free(copy);
    return enabled;
}

static int mode_enabled_by_env(const char *mode_name) {
    const char *modes = getenv("CALC_EXP_MODES");
    return mode_token_enabled(modes, mode_name);
}

static const char *env_or_default(const char *name, const char *fallback) {
    const char *value = getenv(name);
    return (value && value[0]) ? value : fallback;
}

static int env_int_or_default(const char *name, int fallback) {
    const char *value = getenv(name);
    if (!value || !value[0])
        return fallback;
    int parsed = atoi(value);
    return parsed;
}

static int debug_query_index(void) {
    return env_int_or_default("CALC_EXP_DEBUG_QUERY", -1);
}

static int debug_full_sort_enabled(void) {
    return env_int_or_default("CALC_EXP_DEBUG_FULL_SORT", 0) != 0;
}

static void reset_experiment_stats(ExperimentStats *stats) {
    memset(stats, 0, sizeof(*stats));
    stats->worker_min_queries = UINT64_MAX;
    stats->worker_min_us = UINT64_MAX;
}

static void merge_dsp_profile(ExperimentStats *stats, const uint64_t *profile, double host_call_ms) {
    stats->host_dsp_call_ms += host_call_ms;
    stats->dsp_kernel_ms += (double)profile[0] / 1000.0;
    stats->total_dsp_queries += profile[2];
    stats->total_dsp_candidates += profile[3];
    stats->diff_write_bytes += profile[4];
    stats->worker_count_sum += profile[1];
    if (profile[5] < stats->worker_min_queries)
        stats->worker_min_queries = profile[5];
    if (profile[6] > stats->worker_max_queries)
        stats->worker_max_queries = profile[6];
    stats->worker_query_sum += profile[7];
    if (profile[8] < stats->worker_min_us)
        stats->worker_min_us = profile[8];
    if (profile[9] > stats->worker_max_us)
        stats->worker_max_us = profile[9];
    stats->worker_us_sum += profile[10];
    stats->dsp_batches++;
}

static void prepare_batch(const ExperimentData *ed, PipelineBuffer *buf, int q_start, int batch_nq,
                          ExperimentStats *stats) {
    double start_ms = now_ms();
    memset(buf->current_batch_size, 0, (size_t)ed->batch_size * sizeof(int32_t));

#pragma omp parallel for schedule(static)
    for (int q = 0; q < ed->batch_size; q++) {
        if (q >= batch_nq) {
            for (int c = 0; c < ed->actual_cand; c++) {
                buf->all_cluster_sizes[q * ed->actual_cand + c] = 0;
            }
            continue;
        }

        int global_q = q_start + q;
        const float *q_orig = ed->queries + (global_q * ed->q_dim);
        ScoredCandidate *routed = NULL;
        if (ed->centers) {
            routed = buf->ranked_centers + (size_t)q * ed->cand_topk;
            route_centers(ed, q_orig, routed);
        }
        int32_t q_item_count = 0;

        for (int c_idx = 0; c_idx < ed->actual_cand; c_idx++) {
            int cid = routed ? routed[c_idx].id : ed->candidates[global_q * ed->cand_topk + c_idx];

            if (cid < 0 || cid >= ed->sq_data->num_clusters || cid >= num_clusters) {
                buf->all_cluster_sizes[q * ed->actual_cand + c_idx] = 0;
                continue;
            }

            const float *c_mins = ed->sq_data->d_cluster_mins + (cid * ed->q_dim);
            const float *c_inv_scales_255 = ed->inv_scales_255 + (cid * ed->q_dim);
            int8_t *q_out = buf->collected_q + (q * ed->actual_cand * ed->q_dim) + (c_idx * ed->q_dim);

            for (int d = 0; d < ed->q_dim; ++d) {
                float x = (q_orig[d] - c_mins[d]) * c_inv_scales_255[d];
                if (x < 0.0f) {
                    x = 0.0f;
                } else if (x > 255.0f) {
                    x = 255.0f;
                }
                q_out[d] = (int8_t)((int)(x + 0.5f) - 128);
            }

            int32_t start_pos = d_assign_offsets[cid];
            int32_t end_pos = d_assign_offsets[cid + 1];
            int32_t count = 0;

            for (int i = start_pos; i < end_pos && q_item_count < ed->max_candidates_per_query; i++) {
                int32_t vid = d_assign_ids[i];
                if (vid < 0 || vid >= ed->sq_data->total_vec)
                    continue;
                if (ed->update_state && update_is_deleted(ed->update_state, vid))
                    continue;

                int local_v_idx = q * ed->max_candidates_per_query + q_item_count;
                buf->collected_cid[local_v_idx] = cid;
                buf->all_dsp_out_ids[local_v_idx] = vid;

                int8_t *dst = buf->collected_v + local_v_idx * ed->q_dim;
                const int8_t *src = (const int8_t *)ed->sq_data->d_codes + vid * ed->q_dim;
                if (ed->use_neon_128) {
                    copy_128b_neon(dst, src);
                } else {
                    memcpy(dst, src, ed->q_dim);
                }

                q_item_count++;
                count++;
            }

            buf->all_cluster_sizes[q * ed->actual_cand + c_idx] = count;

            if (q_item_count >= ed->max_candidates_per_query) {
                for (int rest = c_idx + 1; rest < ed->actual_cand; rest++) {
                    buf->all_cluster_sizes[q * ed->actual_cand + rest] = 0;
                }
                break;
            }
        }

        buf->current_batch_size[q] = q_item_count;
    }

    uint64_t batch_bytes = 0;
    for (int q = 0; q < batch_nq; q++) {
        batch_bytes += (uint64_t)buf->current_batch_size[q] * (uint64_t)ed->q_dim;
    }
    stats->candidate_read_bytes += batch_bytes;
    stats->cpu_prepare_ms += now_ms() - start_ms;
}

static void run_cpu_diff_batch(const ExperimentData *ed, PipelineBuffer *buf, int batch_nq,
                               ExperimentStats *stats) {
    double start_ms = now_ms();

#pragma omp parallel for schedule(dynamic)
    for (int q = 0; q < batch_nq; q++) {
        int32_t global_v_offset = 0;
        for (int c_idx = 0; c_idx < ed->actual_cand; c_idx++) {
            int32_t count = buf->all_cluster_sizes[q * ed->actual_cand + c_idx];
            if (count <= 0)
                continue;

            const int8_t *pQ = buf->collected_q + (q * ed->actual_cand * ed->q_dim) + (c_idx * ed->q_dim);
            for (int k = 0; k < count && global_v_offset < ed->max_candidates_per_query; k++) {
                const int8_t *pV =
                    buf->collected_v + (q * ed->max_candidates_per_query + global_v_offset) * ed->q_dim;
                int8_t *pD =
                    buf->collected_diff + (q * ed->max_candidates_per_query + global_v_offset) * ed->q_dim;
                for (int d = 0; d < ed->q_dim; d++) {
                    int v = (int)pQ[d] - (int)pV[d];
                    if (v > 127)
                        v = 127;
                    if (v < -128)
                        v = -128;
                    pD[d] = (int8_t)v;
                }
                global_v_offset++;
            }
        }
    }

    uint64_t diff_bytes = 0;
    for (int q = 0; q < batch_nq; q++) {
        diff_bytes += (uint64_t)buf->current_batch_size[q] * (uint64_t)ed->q_dim;
    }
    stats->diff_write_bytes += diff_bytes;
    stats->cpu_prepare_ms += now_ms() - start_ms;
}

static int run_dsp_diff_batch(remote_handle64 handle, const ExperimentData *ed, PipelineBuffer *buf,
                              int batch_nq, int enable_prefetch, ExperimentStats *stats) {
    uint64_t profile[DSP_PROFILE_FIELDS];
    memset(profile, 0, sizeof(profile));
    double start_ms = now_ms();
    int nErr = calculator_compute_distances_all_queries_hvx_profiled(
        handle, ed->q_dim, buf->collected_q, batch_nq * ed->actual_cand * ed->q_dim, buf->collected_v,
        batch_nq * ed->max_candidates_per_query * ed->q_dim, buf->collected_diff,
        batch_nq * ed->max_candidates_per_query * ed->q_dim, buf->all_cluster_sizes,
        batch_nq * ed->actual_cand, (uint64 *)profile, DSP_PROFILE_FIELDS, batch_nq, ed->actual_cand,
        ed->max_candidates_per_query, enable_prefetch);
    double host_ms = now_ms() - start_ms;
    merge_dsp_profile(stats, profile, host_ms);
    return nErr;
}

static void postprocess_batch(const ExperimentData *ed, PipelineBuffer *buf, int q_start, int batch_nq,
                              int32_t *h_results, ExperimentStats *stats) {
    double start_ms = now_ms();

#pragma omp parallel for schedule(dynamic)
    for (int q = 0; q < batch_nq; q++) {
        int global_q = q_start + q;
        int num_items = buf->current_batch_size[q];

        if (num_items <= 0) {
            for (int i = 0; i < ed->eval_topk; i++) {
                h_results[global_q * ed->eval_topk + i] = -1;
            }
            continue;
        }

        float *q_dists = buf->batch_dists + (q * ed->max_candidates_per_query);

        for (int i = 0; i < num_items; i++) {
            int local_idx = q * ed->max_candidates_per_query + i;
            int8_t *diff_ptr = buf->collected_diff + (local_idx * ed->q_dim);
            int cid = buf->collected_cid[local_idx];

            if (cid < 0 || cid >= ed->sq_data->num_clusters) {
                q_dists[i] = 3.402823466e+38F;
                continue;
            }

            const float *s_ptr = ed->processed_weights + (cid * ed->q_dim);
            if (ed->use_neon_128) {
                q_dists[i] = weighted_l1_neon_128(diff_ptr, s_ptr);
            } else {
                float m_dist = 0.0f;
                for (int d = 0; d < ed->q_dim; d++) {
                    int val = diff_ptr[d];
                    if (val < -127)
                        val = -127;
                    if (val < 0)
                        val = -val;
                    m_dist += (float)val * s_ptr[d];
                }
                q_dists[i] = m_dist;
            }
        }

        ScoredCandidate *local_scored =
            buf->batch_scored + ((size_t)q * (size_t)ed->max_candidates_per_query);
        for (int i = 0; i < num_items; i++) {
            local_scored[i].id = buf->all_dsp_out_ids[q * ed->max_candidates_per_query + i];
            local_scored[i].dist = q_dists[i];
        }

        int k_target = (num_items < ed->rerank_candidates) ? num_items : ed->rerank_candidates;
        if (ed->rerank_percent > 0) {
            int fraction_target = (num_items * ed->rerank_percent + 99) / 100;
            if (fraction_target < ed->eval_topk)
                fraction_target = ed->eval_topk;
            if (fraction_target < k_target)
                k_target = fraction_target;
        }
        if (k_target <= 0) {
            for (int i = 0; i < ed->eval_topk; i++) {
                h_results[global_q * ed->eval_topk + i] = -1;
            }
            continue;
        }

        if (num_items > k_target) {
            quick_select(local_scored, 0, num_items - 1, k_target - 1);
        }

        const float *q_orig_ptr = ed->queries + (global_q * ed->q_dim);
        for (int i = 0; i < k_target; i++) {
            int32_t vid = local_scored[i].id;
            if (vid < 0 || vid >= ed->sq_data->total_vec) {
                local_scored[i].dist = 3.402823466e+38F;
                continue;
            }

            if (ed->exact_rerank && ed->base_map) {
                const float *base_vec = base_fvec_at(ed->base_map, vid);
                if (!base_vec) {
                    local_scored[i].dist = 3.402823466e+38F;
                    continue;
                }
                local_scored[i].dist = exact_l2_distance(q_orig_ptr, base_vec, ed->q_dim);
            } else {
                int32_t cid = ed->sq_data->d_vec_to_cluster[vid];
                if (cid < 0 || cid >= ed->sq_data->num_clusters) {
                    local_scored[i].dist = 3.402823466e+38F;
                    continue;
                }

                const float *c_m = ed->sq_data->d_cluster_mins + (cid * ed->q_dim);
                const float *c_s = ed->sq_data->d_cluster_scales + (cid * ed->q_dim);
                const int8_t *v_c = (const int8_t *)ed->sq_data->d_codes + (vid * ed->q_dim);

                if (ed->use_neon_128) {
                    local_scored[i].dist = refine_l2_neon_128(q_orig_ptr, c_m, c_s, v_c, ed->inv_levels);
                } else {
                    float l2 = 0.0f;
                    for (int d = 0; d < ed->q_dim; d++) {
                        float v_val = c_m[d] + (float)(v_c[d] + 128) * (c_s[d] * ed->inv_levels);
                        float diff = q_orig_ptr[d] - v_val;
                        l2 += diff * diff;
                    }
                    local_scored[i].dist = l2;
                }
            }
        }

        if (global_q == debug_query_index() && ed->gt_k > 0) {
            int32_t gt0 = ed->gt[global_q * ed->gt_k];
            float gt0_dist = -1.0f;
            int32_t gt0_cid = -1;
            for (int i = 0; i < k_target; i++) {
                if (local_scored[i].id == gt0) {
                    gt0_dist = local_scored[i].dist;
                    gt0_cid = ed->sq_data->d_vec_to_cluster[gt0];
                    break;
                }
            }
            printf("DEBUG_QUERY_GT q=%d gt0=%d cid=%d dist=%.6f\n", global_q, gt0, gt0_cid, gt0_dist);
            if (gt0_cid >= 0 && gt0_cid < ed->sq_data->num_clusters) {
                const float *dbg_min = ed->sq_data->d_cluster_mins + (gt0_cid * ed->q_dim);
                const float *dbg_scale = ed->sq_data->d_cluster_scales + (gt0_cid * ed->q_dim);
                const int8_t *dbg_code = (const int8_t *)ed->sq_data->d_codes + (gt0 * ed->q_dim);
                printf("DEBUG_QUERY_VEC q0=");
                for (int d = 0; d < 4 && d < ed->q_dim; d++) {
                    printf("%.6f%s", q_orig_ptr[d], (d == 3 || d + 1 == ed->q_dim) ? "" : ",");
                }
                printf(" min=");
                for (int d = 0; d < 4 && d < ed->q_dim; d++) {
                    printf("%.6f%s", dbg_min[d], (d == 3 || d + 1 == ed->q_dim) ? "" : ",");
                }
                printf(" scale=");
                for (int d = 0; d < 4 && d < ed->q_dim; d++) {
                    printf("%.6f%s", dbg_scale[d], (d == 3 || d + 1 == ed->q_dim) ? "" : ",");
                }
                printf(" code=");
                for (int d = 0; d < 4 && d < ed->q_dim; d++) {
                    printf("%d%s", dbg_code[d], (d == 3 || d + 1 == ed->q_dim) ? "" : ",");
                }
                printf(" recon=");
                for (int d = 0; d < 4 && d < ed->q_dim; d++) {
                    float dbg_recon =
                        dbg_min[d] + (float)(dbg_code[d] + 128) * (dbg_scale[d] * ed->inv_levels);
                    printf("%.6f%s", dbg_recon, (d == 3 || d + 1 == ed->q_dim) ? "" : ",");
                }
                printf("\n");
            }
        }

        if (ed->update_state && ed->update_state->delta.count > 0) {
            UpdateScoredCandidate *base_scored =
                buf->batch_base_scored + ((size_t)q * (size_t)ed->max_candidates_per_query);
            UpdateScoredCandidate delta_scored[64];
            UpdateScoredCandidate merged[128];
            int base_count = k_target;
            int delta_topk = ed->eval_topk;
            int delta_count;
            int merged_count;

            if (delta_topk > 64)
                delta_topk = 64;
            for (int i = 0; i < base_count; i++) {
                base_scored[i].id = local_scored[i].id;
                base_scored[i].dist = local_scored[i].dist;
            }
            delta_count = update_delta_search_topk_filtered(
                ed->update_state, q_orig_ptr, ed->q_dim, delta_scored, delta_topk,
                ed->candidates + (size_t)global_q * (size_t)ed->cand_topk, ed->actual_cand,
                ed->sq_data->num_clusters);
            merged_count = update_merge_topk(base_scored, base_count, delta_scored, delta_count, merged,
                                             ed->eval_topk);

            for (int i = 0; i < ed->eval_topk; i++) {
                h_results[global_q * ed->eval_topk + i] = (i < merged_count) ? merged[i].id : -1;
            }
            continue;
        }

        int final_k = (k_target < ed->eval_topk) ? k_target : ed->eval_topk;
        if (debug_full_sort_enabled()) {
            qsort(local_scored, k_target, sizeof(ScoredCandidate), compare_candidates);
        } else if (k_target > final_k) {
            quick_select(local_scored, 0, k_target - 1, final_k - 1);
            qsort(local_scored, final_k, sizeof(ScoredCandidate), compare_candidates);
        } else {
            qsort(local_scored, final_k, sizeof(ScoredCandidate), compare_candidates);
        }

        for (int i = 0; i < ed->eval_topk; i++) {
            h_results[global_q * ed->eval_topk + i] = (i < final_k) ? local_scored[i].id : -1;
        }

        if (global_q == debug_query_index()) {
            printf("DEBUG_QUERY q=%d num_items=%d k_target=%d top_ids=", global_q, num_items, k_target);
            for (int i = 0; i < ed->eval_topk; i++) {
                printf("%d%s", h_results[global_q * ed->eval_topk + i],
                       (i + 1 == ed->eval_topk) ? "" : ",");
            }
            printf(" gt=");
            for (int i = 0; i < ed->eval_topk && i < ed->gt_k; i++) {
                printf("%d%s", ed->gt[global_q * ed->gt_k + i],
                       (i + 1 == ed->eval_topk || i + 1 == ed->gt_k) ? "" : ",");
            }
            printf("\n");
        }
    }

    stats->cpu_post_ms += now_ms() - start_ms;
}

static float compute_recall_for_queries_at_k(const ExperimentData *ed, const int32_t *h_results,
                                             int recall_k) {
    if (recall_k > ed->eval_topk)
        recall_k = ed->eval_topk;
    if (recall_k > ed->gt_k)
        recall_k = ed->gt_k;
    if (recall_k <= 0 || ed->query_count <= 0)
        return 0.0f;

    float avg_recall = 0.0f;
    for (int q = 0; q < ed->query_count; q++) {
        avg_recall +=
            compute_recall_at_k(ed->gt + q * ed->gt_k, ed->gt_k, h_results, q * ed->eval_topk, recall_k);
    }
    return avg_recall / (float)ed->query_count;
}

static int run_experiment_serial(remote_handle64 handle, const ExperimentConfig *config,
                                 const ExperimentData *ed, PipelineBuffer *buffers, int32_t *h_results,
                                 ExperimentStats *stats) {
    int nErr = AEE_SUCCESS;
    int num_batches = (ed->query_count + ed->batch_size - 1) / ed->batch_size;
    long long read_start = begin_query_window(ed, stats);
    double start_ms = now_ms();

    for (int b = 0; b < num_batches; b++) {
        int q_start = b * ed->batch_size;
        int batch_nq = ed->query_count - q_start;
        if (batch_nq > ed->batch_size)
            batch_nq = ed->batch_size;

        double batch_start_ms = ed->measure_query_window ? now_ms() : 0.0;
        prepare_batch(ed, &buffers[0], q_start, batch_nq, stats);
        if (config->use_dsp) {
            nErr = run_dsp_diff_batch(handle, ed, &buffers[0], batch_nq, config->enable_prefetch, stats);
            if (nErr != AEE_SUCCESS)
                return nErr;
        } else {
            run_cpu_diff_batch(ed, &buffers[0], batch_nq, stats);
        }
        postprocess_batch(ed, &buffers[0], q_start, batch_nq, h_results, stats);
        if (ed->measure_query_window) {
            stats->response_time_sum_ms += (now_ms() - batch_start_ms) * batch_nq;
        }
    }

    stats->total_latency_ms = now_ms() - start_ms;
    end_query_window(ed, stats, read_start);
    stats->recall_at_10 = compute_recall_for_queries_at_k(ed, h_results, 10);
    stats->recall_at_1 = compute_recall_for_queries_at_k(ed, h_results, 1);
    return nErr;
}

static int run_experiment_double_buffer(remote_handle64 handle, const ExperimentConfig *config,
                                        const ExperimentData *ed, PipelineBuffer *buffers,
                                        int32_t *h_results, ExperimentStats *stats) {
    int nErr = AEE_SUCCESS;
    int num_batches = (ed->query_count + ed->batch_size - 1) / ed->batch_size;
    pthread_t dsp_thread;
    dsp_async_args_t dsp_args[2];
    bool dsp_active = false;
    int active_buf = -1;
    int active_batch = -1;
    int active_batch_nq = 0;
    double batch_start_ms[2] = {0.0, 0.0};
    long long read_start = begin_query_window(ed, stats);
    double start_ms = now_ms();

    for (int b = 0; b <= num_batches; b++) {
        int cur_buf = b & 1;
        int batch_nq = 0;

        if (b < num_batches) {
            int q_start = b * ed->batch_size;
            batch_nq = ed->query_count - q_start;
            if (batch_nq > ed->batch_size)
                batch_nq = ed->batch_size;
            if (ed->measure_query_window)
                batch_start_ms[cur_buf] = now_ms();
            prepare_batch(ed, &buffers[cur_buf], q_start, batch_nq, stats);
        }

        int completed_buf = -1;
        int completed_batch = -1;
        int completed_batch_nq = 0;

        if (dsp_active) {
            pthread_join(dsp_thread, NULL);
            if (dsp_args[active_buf].nErr != AEE_SUCCESS)
                return dsp_args[active_buf].nErr;
            merge_dsp_profile(stats, dsp_args[active_buf].profile_out, dsp_args[active_buf].host_call_ms);
            completed_buf = active_buf;
            completed_batch = active_batch;
            completed_batch_nq = active_batch_nq;
            dsp_active = false;
            active_buf = -1;
            active_batch = -1;
            active_batch_nq = 0;
        }

        if (b < num_batches) {
            dsp_async_args_t *args = &dsp_args[cur_buf];
            args->handle = handle;
            args->dim = ed->q_dim;
            args->q = buffers[cur_buf].collected_q;
            args->v = buffers[cur_buf].collected_v;
            args->out_diff = buffers[cur_buf].collected_diff;
            args->cluster_sizes = buffers[cur_buf].all_cluster_sizes;
            args->nq = batch_nq;
            args->act_cand = ed->actual_cand;
            args->max_candidates_per_query = ed->max_candidates_per_query;
            args->enable_prefetch = config->enable_prefetch;
            args->nErr = 0;
            args->host_call_ms = 0.0;
            memset(args->profile_out, 0, sizeof(args->profile_out));

            pthread_create(&dsp_thread, NULL, dsp_worker_thread, args);
            dsp_active = true;
            active_buf = cur_buf;
            active_batch = b;
            active_batch_nq = batch_nq;
        }

        if (completed_buf >= 0) {
            int q_start_prev = completed_batch * ed->batch_size;
            postprocess_batch(ed, &buffers[completed_buf], q_start_prev, completed_batch_nq, h_results,
                              stats);
            if (ed->measure_query_window) {
                stats->response_time_sum_ms +=
                    (now_ms() - batch_start_ms[completed_buf]) * completed_batch_nq;
            }
        }
    }

    stats->total_latency_ms = now_ms() - start_ms;
    end_query_window(ed, stats, read_start);
    stats->recall_at_10 = compute_recall_for_queries_at_k(ed, h_results, 10);
    stats->recall_at_1 = compute_recall_for_queries_at_k(ed, h_results, 1);
    return nErr;
}

static int count_affected_clusters(const IndexUpdateState *st) {
    int count = 0;
    if (!st || !st->affected_clusters)
        return 0;
    for (int i = 0; i < st->num_clusters; i++) {
        if (st->affected_clusters[i])
            count++;
    }
    return count;
}

static void reset_pipeline_buffers(PipelineBuffer *buffers, int batch_size) {
    for (int i = 0; i < 2; i++) {
        if (buffers[i].current_batch_size) {
            memset(buffers[i].current_batch_size, 0, (size_t)batch_size * sizeof(int32_t));
        }
    }
}

static int run_search_for_update(remote_handle64 handle, ExperimentData *ed, PipelineBuffer *buffers,
                                 int32_t *h_results, IndexUpdateState *update_state,
                                 ExperimentStats *out_stats) {
    const char *mode = env_or_default("CALC_UPDATE_SEARCH_MODE", "double_buffer");
    ExperimentConfig config = {EXP_DOUBLE_BUFFER, "dynamic_update_search", 1, 1, 1};

    if (strcmp(mode, "cpu_only") == 0) {
        config.mode = EXP_CPU_ONLY;
        config.use_dsp = 0;
        config.enable_prefetch = 0;
        config.double_buffer = 0;
    } else if (strcmp(mode, "dsp_diff_only") == 0) {
        config.mode = EXP_DSP_DIFF_ONLY;
        config.use_dsp = 1;
        config.enable_prefetch = 0;
        config.double_buffer = 0;
    } else if (strcmp(mode, "no_double_buffer") == 0) {
        config.mode = EXP_NO_DOUBLE_BUFFER;
        config.use_dsp = 1;
        config.enable_prefetch = 1;
        config.double_buffer = 0;
    } else {
        config.mode = EXP_DOUBLE_BUFFER;
        config.use_dsp = 1;
        config.enable_prefetch = 1;
        config.double_buffer = 1;
    }

    reset_experiment_stats(out_stats);
    memset(h_results, 0xff, ed->query_count * ed->eval_topk * sizeof(int32));
    ed->update_state = update_state;
    reset_pipeline_buffers(buffers, ed->batch_size);
    if (config.double_buffer) {
        return run_experiment_double_buffer(handle, &config, ed, buffers, h_results, out_stats);
    }
    return run_experiment_serial(handle, &config, ed, buffers, h_results, out_stats);
}

static int write_dynamic_update_csv(const char *mode, int query_count, int insert_count, int delete_count,
                                    int invalid_delete_count, int delta_count,
                                    const UpdateLatencySummary *insert_summary,
                                    const UpdateLatencySummary *delete_summary, float recall10_before,
                                    float recall10_after, float recall1_before, float recall1_after,
                                    const ExperimentStats *before_stats, const ExperimentStats *after_stats,
                                    int force_merge, int merge_triggered,
                                    const BatchRewriteMetrics *rewrite_metrics) {
    FILE *csv = fopen(UPDATE_RESULT_CSV_PATH, "w");
    double foreground_ms = 0.0;
    double merge_ms = rewrite_metrics ? rewrite_metrics->merge_ms : 0.0;
    int affected_clusters = rewrite_metrics ? rewrite_metrics->affected_clusters : 0;
    long long base_sq_bytes = rewrite_metrics ? (long long)rewrite_metrics->base_sq_bytes : 0;
    long long updated_sq_bytes = rewrite_metrics ? (long long)rewrite_metrics->updated_sq_bytes : 0;
    long long base_assign_bytes = rewrite_metrics ? (long long)rewrite_metrics->base_assign_bytes : 0;
    long long updated_assign_bytes = rewrite_metrics ? (long long)rewrite_metrics->updated_assign_bytes : 0;
    long long persistent_size_delta_bytes =
        rewrite_metrics ? (long long)rewrite_metrics->persistent_size_delta_bytes : 0;
    double before_total_latency_ms = before_stats ? before_stats->total_latency_ms : 0.0;
    double before_avg_latency_ms = (query_count > 0 && before_total_latency_ms > 0.0)
                                       ? before_total_latency_ms / (double)query_count
                                       : 0.0;
    double before_qps =
        before_total_latency_ms > 0.0 ? ((double)query_count * 1000.0) / before_total_latency_ms : 0.0;
    double after_total_latency_ms = after_stats ? after_stats->total_latency_ms : 0.0;
    double after_avg_latency_ms = (query_count > 0 && after_total_latency_ms > 0.0)
                                      ? after_total_latency_ms / (double)query_count
                                      : 0.0;
    double after_qps =
        after_total_latency_ms > 0.0 ? ((double)query_count * 1000.0) / after_total_latency_ms : 0.0;

    if (insert_summary)
        foreground_ms += insert_summary->total_ms;
    if (delete_summary)
        foreground_ms += delete_summary->total_ms;

    if (!csv) {
        printf("WARNING: failed to open update csv %s\n", UPDATE_RESULT_CSV_PATH);
        return -1;
    }

    fprintf(csv, "mode,query_count,insert_count,delete_count,invalid_delete_count,delta_count,"
                 "foreground_update_total_ms,insert_avg_ms,insert_p50_ms,insert_p95_ms,insert_max_ms,"
                 "delete_avg_ms,delete_p50_ms,delete_p95_ms,delete_max_ms,"
                 "recall_before,recall_after,recall_delta,"
                 "recall1_before,recall1_after,recall1_delta,"
                 "before_total_latency_ms,before_avg_latency_ms,before_qps,"
                 "after_total_latency_ms,after_avg_latency_ms,after_qps,"
                 "force_merge,merge_triggered,merge_ms,"
                 "affected_clusters,base_sq_bytes,updated_sq_bytes,base_assign_bytes,updated_assign_bytes,"
                 "persistent_size_delta_bytes\n");
    fprintf(csv,
            "%s,%d,%d,%d,%d,%d,"
            "%.6f,%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,"
            "%.6f,%.6f,%.6f,"
            "%d,%d,%.6f,"
            "%d,%lld,%lld,%lld,%lld,%lld\n",
            mode, query_count, insert_count, delete_count, invalid_delete_count, delta_count, foreground_ms,
            insert_summary ? insert_summary->avg_ms : 0.0, insert_summary ? insert_summary->p50_ms : 0.0,
            insert_summary ? insert_summary->p95_ms : 0.0, insert_summary ? insert_summary->max_ms : 0.0,
            delete_summary ? delete_summary->avg_ms : 0.0, delete_summary ? delete_summary->p50_ms : 0.0,
            delete_summary ? delete_summary->p95_ms : 0.0, delete_summary ? delete_summary->max_ms : 0.0,
            recall10_before, recall10_after, recall10_after - recall10_before, recall1_before,
            recall1_after, recall1_after - recall1_before, before_total_latency_ms, before_avg_latency_ms,
            before_qps, after_total_latency_ms, after_avg_latency_ms, after_qps, force_merge,
            merge_triggered, merge_ms, affected_clusters, base_sq_bytes, updated_sq_bytes,
            base_assign_bytes, updated_assign_bytes, persistent_size_delta_bytes);
    fclose(csv);

    printf("DYNAMIC_UPDATE_RESULT,%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%.6f,%d\n",
           mode, query_count, insert_count, delete_count, invalid_delete_count, delta_count, foreground_ms,
           recall10_before, recall10_after, recall10_after - recall10_before, recall1_before, recall1_after,
           recall1_after - recall1_before, force_merge, merge_triggered, merge_ms, affected_clusters);
    return 0;
}

static int run_dynamic_update_experiment(remote_handle64 handle, ExperimentData *ed,
                                         PipelineBuffer *buffers, int32_t *h_results,
                                         const char *cluster_sq_file, const char *assign_file) {
    const char *mode = env_or_default("CALC_UPDATE_MODE", "mixed");
    const char *insert_file = getenv("CALC_UPDATE_INSERT_FILE");
    const char *insert_label_file = getenv("CALC_UPDATE_INSERT_LABEL_FILE");
    const char *delete_file = getenv("CALC_UPDATE_DELETE_FILE");
    const char *output_prefix = env_or_default("CALC_UPDATE_OUTPUT_PREFIX", DEFAULT_UPDATE_OUTPUT_PREFIX);
    int force_merge = env_int_or_default("CALC_UPDATE_FORCE_MERGE", 0) != 0;
    int merge_threshold = env_int_or_default("CALC_UPDATE_MERGE_THRESHOLD", 1000);
    int want_insert = (strcmp(mode, "insert") == 0 || strcmp(mode, "mixed") == 0);
    int want_delete = (strcmp(mode, "delete") == 0 || strcmp(mode, "mixed") == 0);
    int nErr = AEE_SUCCESS;
    IndexUpdateState update_state;
    InsertWorkload inserts;
    DeleteWorkload deletes;
    int32_t *insert_cluster_ids = NULL;
    double *insert_times = NULL;
    double *delete_times = NULL;
    UpdateLatencySummary insert_summary;
    UpdateLatencySummary delete_summary;
    ExperimentStats before_stats;
    ExperimentStats after_stats;
    float recall10_before = 0.0f;
    float recall10_after = 0.0f;
    float recall1_before = 0.0f;
    float recall1_after = 0.0f;
    int merge_triggered = 0;
    BatchRewriteMetrics rewrite_metrics;

    memset(&update_state, 0, sizeof(update_state));
    memset(&inserts, 0, sizeof(inserts));
    memset(&deletes, 0, sizeof(deletes));
    memset(&insert_summary, 0, sizeof(insert_summary));
    memset(&delete_summary, 0, sizeof(delete_summary));
    memset(&rewrite_metrics, 0, sizeof(rewrite_metrics));

    if (strcmp(mode, "insert") != 0 && strcmp(mode, "delete") != 0 && strcmp(mode, "mixed") != 0) {
        printf("ERROR: unsupported CALC_UPDATE_MODE=%s\n", mode);
        return AEE_EBADPARM;
    }
    if (want_insert && (!insert_file || !insert_file[0])) {
        printf("ERROR: CALC_UPDATE_INSERT_FILE is required for mode=%s\n", mode);
        return AEE_EBADPARM;
    }
    if (want_delete && (!delete_file || !delete_file[0])) {
        printf("ERROR: CALC_UPDATE_DELETE_FILE is required for mode=%s\n", mode);
        return AEE_EBADPARM;
    }

    if (update_state_init(&update_state, ed->sq_data->total_vec, ed->q_dim, ed->sq_data->num_clusters) !=
        0) {
        return AEE_ENOMEMORY;
    }

    if (want_insert) {
        if (update_load_insert_fvecs(insert_file, &inserts) != 0) {
            printf("ERROR: failed to load insert workload %s\n", insert_file);
            nErr = AEE_EBADITEM;
            goto cleanup;
        }
        if (inserts.dim != ed->q_dim) {
            printf("ERROR: insert dim mismatch: got %d expected %d\n", inserts.dim, ed->q_dim);
            nErr = AEE_EBADPARM;
            goto cleanup;
        }
        insert_times = (double *)calloc((size_t)inserts.count, sizeof(double));
        if (inserts.count > 0 && !insert_times) {
            nErr = AEE_ENOMEMORY;
            goto cleanup;
        }
        if (insert_label_file && insert_label_file[0]) {
            if (load_insert_cluster_ids(insert_label_file, inserts.count, ed->sq_data->num_clusters,
                                        &insert_cluster_ids) != 0) {
                printf("ERROR: failed to load insert cluster ids %s\n", insert_label_file);
                nErr = AEE_EBADITEM;
                goto cleanup;
            }
            printf("Loaded precomputed insert cluster ids: %d\n", inserts.count);
        }
    }

    if (want_delete) {
        if (update_load_delete_ids(delete_file, &deletes) != 0) {
            printf("ERROR: failed to load delete workload %s\n", delete_file);
            nErr = AEE_EBADITEM;
            goto cleanup;
        }
        delete_times = (double *)calloc((size_t)deletes.count, sizeof(double));
        if (deletes.count > 0 && !delete_times) {
            nErr = AEE_ENOMEMORY;
            goto cleanup;
        }
    }

    printf("Running dynamic update baseline search\n");
    nErr = run_search_for_update(handle, ed, buffers, h_results, NULL, &before_stats);
    if (nErr != AEE_SUCCESS)
        goto cleanup;
    recall10_before = before_stats.recall_at_10;
    recall1_before = before_stats.recall_at_1;

    if (want_delete) {
        for (int i = 0; i < deletes.count; i++) {
            double t0 = now_ms();
            if (update_mark_delete(&update_state, deletes.ids[i]) != 0) {
                nErr = AEE_ENOMEMORY;
                goto cleanup;
            }
            delete_times[i] = now_ms() - t0;
        }
        update_state.tombstones.invalid_delete_count += deletes.invalid_token_count;
    }

    if (want_insert) {
        for (int i = 0; i < inserts.count; i++) {
            const float *vec = inserts.data + (size_t)i * (size_t)inserts.dim;
            double t0 = now_ms();
            int cid =
                insert_cluster_ids
                    ? insert_cluster_ids[i]
                    : update_route_by_sq_center(vec, ed->q_dim, ed->sq_data->d_cluster_mins,
                                                ed->sq_data->d_cluster_scales, ed->sq_data->num_clusters);
            if (cid < 0 || update_add_delta(&update_state, vec, cid) < 0) {
                nErr = AEE_ENOMEMORY;
                goto cleanup;
            }
            insert_times[i] = now_ms() - t0;
        }
    }

    update_latency_summary(insert_times, inserts.count, &insert_summary);
    update_latency_summary(delete_times, deletes.count, &delete_summary);

    printf("Running dynamic update post-update search\n");
    nErr = run_search_for_update(handle, ed, buffers, h_results, &update_state, &after_stats);
    if (nErr != AEE_SUCCESS)
        goto cleanup;
    recall10_after = after_stats.recall_at_10;
    recall1_after = after_stats.recall_at_1;

    merge_triggered = force_merge || (merge_threshold > 0 && update_state.delta.count >= merge_threshold);
    if (merge_triggered) {
        double t0 = now_ms();
        if (update_write_batch_files(&update_state, output_prefix, cluster_sq_file, assign_file, ed->q_dim,
                                     ed->sq_data->bits, ed->sq_data->num_clusters,
                                     ed->sq_data->d_cluster_mins, ed->sq_data->d_cluster_scales,
                                     ed->sq_data->d_vec_to_cluster, (const int8_t *)ed->sq_data->d_codes,
                                     d_assign_ids, d_assign_offsets, &rewrite_metrics) != 0) {
            printf("ERROR: dynamic update batch rewrite failed\n");
            nErr = AEE_EBADITEM;
            goto cleanup;
        }
        rewrite_metrics.merge_ms = now_ms() - t0;
        rewrite_metrics.merge_triggered = 1;
    } else {
        rewrite_metrics.affected_clusters = count_affected_clusters(&update_state);
    }

    write_dynamic_update_csv(mode, ed->query_count, inserts.count, update_state.tombstones.delete_count,
                             update_state.tombstones.invalid_delete_count, update_state.delta.count,
                             &insert_summary, &delete_summary, recall10_before, recall10_after,
                             recall1_before, recall1_after, &before_stats, &after_stats, force_merge,
                             merge_triggered, &rewrite_metrics);

    nErr = AEE_SUCCESS;

cleanup:
    free(insert_times);
    free(delete_times);
    free(insert_cluster_ids);
    update_free_insert_workload(&inserts);
    update_free_delete_workload(&deletes);
    update_state_free(&update_state);
    ed->update_state = NULL;
    return nErr;
}

static void print_and_write_result(FILE *csv, const ExperimentConfig *config, const ExperimentData *ed,
                                   const ExperimentStats *stats) {
    uint64_t worker_min_queries = stats->worker_min_queries == UINT64_MAX ? 0 : stats->worker_min_queries;
    uint64_t worker_min_us = stats->worker_min_us == UINT64_MAX ? 0 : stats->worker_min_us;
    double avg_latency_ms = ed->query_count > 0 ? stats->total_latency_ms / (double)ed->query_count : 0.0;
    double overhead_ms = stats->host_dsp_call_ms - stats->dsp_kernel_ms;
    double candidate_bw = stats->cpu_prepare_ms > 0.0 ? ((double)stats->candidate_read_bytes / 1.0e9) /
                                                            (stats->cpu_prepare_ms / 1000.0)
                                                      : 0.0;
    double diff_bw = stats->dsp_kernel_ms > 0.0
                         ? ((double)stats->diff_write_bytes / 1.0e9) / (stats->dsp_kernel_ms / 1000.0)
                         : 0.0;
    double worker_avg_queries = stats->worker_count_sum > 0
                                    ? (double)stats->worker_query_sum / (double)stats->worker_count_sum
                                    : 0.0;
    double worker_avg_us =
        stats->worker_count_sum > 0 ? (double)stats->worker_us_sum / (double)stats->worker_count_sum : 0.0;
    double avg_workers =
        stats->dsp_batches > 0 ? (double)stats->worker_count_sum / (double)stats->dsp_batches : 0.0;

    printf("EXPERIMENT_RESULT,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%llu,%.6f,%llu,%."
           "6f,%d,%d,%.2f,%llu,%llu,%.6f,%llu,%llu,%.6f\n",
           config->name, ed->query_count, ed->batch_size, ed->actual_cand, ed->rerank_candidates,
           stats->recall_at_10, stats->recall_at_1, stats->total_latency_ms, avg_latency_ms,
           stats->cpu_prepare_ms, stats->cpu_post_ms, stats->host_dsp_call_ms, stats->dsp_kernel_ms,
           overhead_ms, (unsigned long long)stats->candidate_read_bytes, candidate_bw,
           (unsigned long long)stats->diff_write_bytes, diff_bw, config->enable_prefetch,
           config->double_buffer, avg_workers, (unsigned long long)worker_min_queries,
           (unsigned long long)stats->worker_max_queries, worker_avg_queries,
           (unsigned long long)worker_min_us, (unsigned long long)stats->worker_max_us, worker_avg_us);

    if (csv) {
        fprintf(csv,
                "%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%llu,%.6f,%llu,%.6f,%d,%d,%."
                "2f,%llu,%llu,%.6f,%llu,%llu,%.6f\n",
                config->name, ed->query_count, ed->batch_size, ed->actual_cand, ed->rerank_candidates,
                stats->recall_at_10, stats->recall_at_1, stats->total_latency_ms, avg_latency_ms,
                stats->cpu_prepare_ms, stats->cpu_post_ms, stats->host_dsp_call_ms, stats->dsp_kernel_ms,
                overhead_ms, (unsigned long long)stats->candidate_read_bytes, candidate_bw,
                (unsigned long long)stats->diff_write_bytes, diff_bw, config->enable_prefetch,
                config->double_buffer, avg_workers, (unsigned long long)worker_min_queries,
                (unsigned long long)stats->worker_max_queries, worker_avg_queries,
                (unsigned long long)worker_min_us, (unsigned long long)stats->worker_max_us, worker_avg_us);
        fflush(csv);
    }
}

static long long file_bytes(const char *path) {
    struct stat info;
    return path && stat(path, &info) == 0 ? info.st_size : 0;
}

int mobilevec_paper_run(remote_handle64 handle);

int calculator_test(int runLocal, int domain_id, int num, bool is_unsignedpd_enabled) {

    int nErr = AEE_SUCCESS;
    remote_handle64 handle = -1;
    char *calculator_URI_domain = NULL;
    rpcmem_init();

    struct remote_rpc_control_unsigned_module data;
    data.domain = domain_id;
    data.enable = 1;
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&data, sizeof(data));
    calculator_URI_domain = (char *)malloc(strlen(calculator_URI) + 20);
    snprintf(calculator_URI_domain, strlen(calculator_URI) + 20, "%s%s", calculator_URI,
             get_domain(domain_id)->uri);
    calculator_open(calculator_URI_domain, &handle);

    const char *paper_index = getenv("CALC_PAPER_ROUTE");
    if (paper_index && paper_index[0]) {
        int rc = mobilevec_paper_run(handle);
        calculator_close(handle);
        free(calculator_URI_domain);
        rpcmem_deinit();
        return rc;
    }

    const char *cluster_sq_file =
        env_or_default("CALC_EXP_CLUSTER_SQ_FILE",
                       "/data/local/tmp/calculator_data/cluster_sq_codes_8bit_with_meta_10000.fvecs");
    const char *candidate_file =
        env_or_default("CALC_EXP_CANDIDATE_FILE",
                       "/data/local/tmp/calculator_data/balanced_pq_hnsw_topk_results_faiss_top1500.txt");
    const char *centers_file = getenv("CALC_EXP_CENTERS_FILE");
    const char *query_file =
        env_or_default("CALC_EXP_QUERY_FILE", "/data/local/tmp/calculator_data/sift_query.fvecs");
    const char *assign_file = env_or_default(
        "CALC_EXP_ASSIGN_FILE", "/data/local/tmp/calculator_data/balanced_cluster_labels_new.ivecs");
    const char *gt_file =
        env_or_default("CALC_EXP_GT_FILE", "/data/local/tmp/calculator_data/sift_groundtruth.ivecs");
    const char *base_file = getenv("CALC_EXP_BASE_FILE");

    int q_num_queries, q_dim, cand_topk, gt_rows, gt_k;
    float *q_d_data = read_queries_to_rpcmem_flat(query_file, &q_num_queries, &q_dim);
    ClusterSQData sq_data = read_cluster_sq_to_rpcmem(cluster_sq_file);
    int32 *d_candidates = NULL;
    float *centers = NULL;
    if (centers_file && centers_file[0]) {
        int center_dim = 0;
        centers = read_fvecs(centers_file, &cand_topk, &center_dim);
        if (!centers || center_dim != q_dim || cand_topk != sq_data.num_clusters) {
            fprintf(stderr, "ERROR: centroid file must match SQ dimensions and cluster count\n");
            free(centers);
            return AEE_EBADITEM;
        }
        if (env_int_or_default("CALC_UPDATE_EXP", 0) != 0) {
            fprintf(stderr, "ERROR: online centroid microbenchmark and update mode cannot be combined\n");
            free(centers);
            return AEE_EBADPARM;
        }
    } else {
        d_candidates = read_candidate_clusters_to_rpcmem(candidate_file, q_num_queries, &cand_topk);
    }
    read_variable_assignments(assign_file);
    int32_t *d_gt_data = read_gt_to_rpcmem(gt_file, &gt_rows, &gt_k);
    if (!q_d_data || (!d_candidates && !centers) || !d_gt_data) {
        printf("ERROR: failed to load one or more experiment inputs\n");
        return AEE_EBADITEM;
    }
    if (sq_data.dim != q_dim) {
        printf("ERROR: dim mismatch between query (%d) and sq data (%d)\n", q_dim, sq_data.dim);
        return AEE_EBADPARM;
    }
    if (gt_rows < q_num_queries) {
        printf("WARNING: groundtruth rows (%d) less than query rows (%d), clipping query_count later\n",
               gt_rows, q_num_queries);
    }

    int eval_topk = 10;
    int batch_size = parse_batch_size();
    int max_candidates_per_query = parse_max_candidates_per_query();
    int exact_rerank = env_int_or_default("CALC_EXP_EXACT_RERANK", 0) != 0;
    int actual_cand = env_int_or_default("CALC_EXP_ACTUAL_CAND", DEFAULT_ACTUAL_CAND);
    if (actual_cand <= 0)
        actual_cand = DEFAULT_ACTUAL_CAND;
    if (actual_cand > cand_topk)
        actual_cand = cand_topk;

    int rerank_candidates = env_int_or_default("CALC_EXP_RERANK_CANDIDATES", 0);
    if (rerank_candidates <= 0) {
        int rerank_multiplier = env_int_or_default("CALC_EXP_RERANK_MULTIPLIER", DEFAULT_RERANK_MULTIPLIER);
        if (rerank_multiplier <= 0)
            rerank_multiplier = DEFAULT_RERANK_MULTIPLIER;
        rerank_candidates = actual_cand * rerank_multiplier;
    }
    if (rerank_candidates < eval_topk)
        rerank_candidates = eval_topk;
    if (rerank_candidates > max_candidates_per_query)
        rerank_candidates = max_candidates_per_query;
    int rerank_percent = env_int_or_default("CALC_EXP_RERANK_PERCENT", 0);
    if (rerank_percent < 0 || rerank_percent > 100)
        return AEE_EBADPARM;
    int query_offset = env_int_or_default("CALC_EXP_QUERY_OFFSET", 0);
    int available_queries = q_num_queries < gt_rows ? q_num_queries : gt_rows;
    if (query_offset < 0 || query_offset >= available_queries) {
        fprintf(stderr, "ERROR: query offset outside of query and ground-truth rows\n");
        return AEE_EBADPARM;
    }
    int query_count = parse_query_limit(available_queries - query_offset);
    int warmup_queries = env_int_or_default("CALC_EXP_WARMUP_QUERIES", 0);
    if (warmup_queries < 0 || warmup_queries > query_offset)
        return AEE_EBADPARM;
    float inv_levels = 1.0f / (float)((1 << sq_data.bits) - 1);
    float levels_minus_1_f = (float)((1 << sq_data.bits) - 1);
    BaseFvecsMap base_map;
    memset(&base_map, 0, sizeof(base_map));
    base_map.fd = -1;

    if (exact_rerank) {
        if (!base_file || !base_file[0]) {
            printf("ERROR: CALC_EXP_EXACT_RERANK=1 requires CALC_EXP_BASE_FILE\n");
            return AEE_EBADPARM;
        }
        if (load_base_fvecs_map(base_file, q_dim, sq_data.total_vec, &base_map) != 0) {
            return AEE_EBADITEM;
        }
    }

    printf("Experiment setup: query_count=%d q_dim=%d cand_topk=%d actual_cand=%d rerank=%d batch_size=%d "
           "max_candidates=%d\n",
           query_count, q_dim, cand_topk, actual_cand, rerank_candidates, batch_size,
           max_candidates_per_query);

    size_t cluster_dim = (size_t)sq_data.num_clusters * (size_t)q_dim;
    float *processed_weights =
        (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, cluster_dim * sizeof(float));
    float *inv_scales_255 =
        (float *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, cluster_dim * sizeof(float));

    for (int i = 0; i < cluster_dim; ++i) {
        float scale = sq_data.d_cluster_scales[i];
        if (scale < 1e-6f)
            scale = 1e-6f;
        float sw = scale / 10.0f;
        processed_weights[i] = (sw > 20.0f) ? 20.0f : sw;
        inv_scales_255[i] = levels_minus_1_f / scale;
    }

    const char *modes_env_for_buffers = getenv("CALC_EXP_MODES");
    int buffer_count = mode_token_enabled(modes_env_for_buffers, "double_buffer") ? 2 : 1;
    PipelineBuffer buffers[2];
    memset(buffers, 0, sizeof(buffers));
    size_t max_candidates_batch = (size_t)batch_size * (size_t)max_candidates_per_query;
    for (int i = 0; i < buffer_count; i++) {
        buffers[i].collected_q =
            (int8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                   (size_t)batch_size * (size_t)actual_cand * (size_t)q_dim);
        buffers[i].collected_v = (int8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                                        max_candidates_batch * (size_t)q_dim);
        buffers[i].collected_diff = (int8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                                           max_candidates_batch * (size_t)q_dim);
        buffers[i].collected_cid = (int32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                                           max_candidates_batch * sizeof(int32_t));
        buffers[i].all_cluster_sizes =
            (int32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                    (size_t)batch_size * (size_t)actual_cand * sizeof(int32_t));
        buffers[i].all_dsp_out_ids = (int32_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                                             max_candidates_batch * sizeof(int32_t));
        buffers[i].current_batch_size = (int32_t *)malloc((size_t)batch_size * sizeof(int32_t));
        buffers[i].batch_dists =
            (float *)malloc((size_t)batch_size * (size_t)max_candidates_per_query * sizeof(float));
        buffers[i].batch_scored = (ScoredCandidate *)malloc(
            (size_t)batch_size * (size_t)max_candidates_per_query * sizeof(ScoredCandidate));
        if (centers) {
            buffers[i].ranked_centers = malloc((size_t)batch_size * cand_topk * sizeof(ScoredCandidate));
        }
        buffers[i].batch_base_scored = (UpdateScoredCandidate *)malloc(
            (size_t)batch_size * (size_t)max_candidates_per_query * sizeof(UpdateScoredCandidate));
        if (!buffers[i].collected_q || !buffers[i].collected_v || !buffers[i].collected_diff ||
            !buffers[i].collected_cid || !buffers[i].all_cluster_sizes || !buffers[i].all_dsp_out_ids ||
            !buffers[i].current_batch_size || !buffers[i].batch_dists || !buffers[i].batch_scored ||
            !buffers[i].batch_base_scored || (centers && !buffers[i].ranked_centers)) {
            printf("ERROR: buffer allocation failed\n");
            return AEE_ENOMEMORY;
        }
    }

    int32 *h_results = (int32 *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS,
                                             (query_count > warmup_queries ? query_count : warmup_queries) *
                                                 eval_topk * sizeof(int32));
    if (!h_results) {
        printf("ERROR: result allocation failed\n");
        return AEE_ENOMEMORY;
    }

    ExperimentData ed;
    ed.queries = q_d_data + (size_t)query_offset * q_dim;
    ed.centers = centers;
    ed.sq_data = &sq_data;
    ed.base_map = exact_rerank ? &base_map : NULL;
    ed.candidates = d_candidates ? d_candidates + (size_t)query_offset * cand_topk : NULL;
    ed.gt = d_gt_data + (size_t)query_offset * gt_k;
    ed.processed_weights = processed_weights;
    ed.inv_scales_255 = inv_scales_255;
    ed.q_dim = q_dim;
    ed.cand_topk = cand_topk;
    ed.gt_k = gt_k;
    ed.eval_topk = eval_topk;
    ed.batch_size = batch_size;
    ed.actual_cand = actual_cand;
    ed.rerank_candidates = rerank_candidates;
    ed.rerank_percent = rerank_percent;
    ed.max_candidates_per_query = max_candidates_per_query;
    ed.query_count = query_count;
    ed.inv_levels = inv_levels;
    ed.use_neon_128 = (q_dim == 128) && (env_int_or_default("CALC_EXP_DISABLE_NEON", 0) == 0);
    ed.exact_rerank = exact_rerank;
    ed.measure_query_window = env_int_or_default("CALC_EXP_QUERY_WINDOW_METRICS", 0) != 0;
    ed.update_state = NULL;

    const char *update_exp = getenv("CALC_UPDATE_EXP");
    if (update_exp && strcmp(update_exp, "1") == 0) {
        mkdir(RESULT_DIR, 0777);
        nErr = run_dynamic_update_experiment(handle, &ed, buffers, h_results, cluster_sq_file, assign_file);
        goto cleanup;
    }

    ExperimentConfig configs[] = {
        {EXP_CPU_ONLY, "cpu_only", 0, 0, 0},
        {EXP_DSP_DIFF_ONLY, "dsp_diff_only", 1, 0, 0},
        {EXP_DSP_DIFF_PREFETCH, "dsp_diff_prefetch", 1, 1, 0},
        {EXP_NO_DOUBLE_BUFFER, "no_double_buffer", 1, 1, 0},
        {EXP_DOUBLE_BUFFER, "double_buffer", 1, 1, 1},
    };
    int config_count = sizeof(configs) / sizeof(configs[0]);

    mkdir(RESULT_DIR, 0777);
    const char *result_csv_path = env_or_default("CALC_EXP_RESULTS_CSV", RESULT_CSV_PATH);
    FILE *csv = fopen(result_csv_path, "w");
    if (!csv) {
        printf("WARNING: failed to open result csv %s\n", result_csv_path);
    } else {
        fprintf(
            csv,
            "mode,query_count,batch_size,actual_cand,rerank_candidates,recall_at_10,recall_at_1,total_"
            "latency_ms,avg_latency_ms,cpu_prepare_ms,cpu_post_ms,host_dsp_call_ms,dsp_kernel_ms,fastrpc_"
            "cache_overhead_ms,candidate_read_bytes,candidate_read_bandwidth_gbps,diff_write_bytes,diff_"
            "write_bandwidth_gbps,dsp_prefetch,double_buffer,worker_count,worker_min_queries,worker_max_"
            "queries,worker_avg_queries,worker_min_us,worker_max_us,worker_avg_us\n");
    }

    for (int i = 0; i < config_count; i++) {
        if (!mode_enabled_by_env(configs[i].name))
            continue;

        memset(h_results, 0xff, query_count * eval_topk * sizeof(int32));
        ExperimentStats stats;
        reset_experiment_stats(&stats);
        printf("Running experiment mode: %s\n", configs[i].name);

        if (warmup_queries > 0) {
            ExperimentData warm = ed;
            ExperimentStats warm_stats;
            reset_experiment_stats(&warm_stats);
            warm.queries = q_d_data;
            warm.candidates = d_candidates;
            warm.gt = d_gt_data;
            warm.query_count = warmup_queries;
            warm.measure_query_window = 0;
            nErr = configs[i].double_buffer
                       ? run_experiment_double_buffer(handle, &configs[i], &warm, buffers, h_results,
                                                      &warm_stats)
                       : run_experiment_serial(handle, &configs[i], &warm, buffers, h_results, &warm_stats);
            if (nErr != AEE_SUCCESS) {
                printf("ERROR 0x%x: warm-up for %s failed\n", nErr, configs[i].name);
                break;
            }
        }

        if (configs[i].double_buffer) {
            nErr = run_experiment_double_buffer(handle, &configs[i], &ed, buffers, h_results, &stats);
        } else {
            nErr = run_experiment_serial(handle, &configs[i], &ed, buffers, h_results, &stats);
        }

        if (nErr != AEE_SUCCESS) {
            printf("ERROR 0x%x: experiment mode %s failed\n", nErr, configs[i].name);
            break;
        }

        print_and_write_result(csv, &configs[i], &ed, &stats);
        if (ed.measure_query_window) {
            long long index_bytes = file_bytes(cluster_sq_file) + file_bytes(assign_file) +
                                    file_bytes(centers ? centers_file : candidate_file);
            printf("SECTION72_METRICS,route=%s,offset=%d,warmup=%d,rerank_percent=%d,"
                   "avg_response_ms=%.6f,qps=%.6f,query_peak_rss_kib=%lld,"
                   "storage_read_bytes=%lld,index_bytes=%lld,service_bytes=%lld,"
                   "logical_centroid_bytes_per_query=%llu,logical_candidate_bytes_per_query=%.3f\n",
                   centers ? "online_flat_centroids" : "precomputed", query_offset, warmup_queries,
                   rerank_percent, stats.response_time_sum_ms / query_count,
                   1000.0 * query_count / stats.total_latency_ms, stats.query_peak_rss_kib,
                   stats.storage_read_bytes, index_bytes,
                   index_bytes + (exact_rerank ? file_bytes(base_file) : 0),
                   centers ? (unsigned long long)cand_topk * q_dim * sizeof(float) : 0ULL,
                   (double)stats.candidate_read_bytes / query_count);
        }
    }

    if (csv)
        fclose(csv);

cleanup:
    if (h_results)
        rpcmem_free(h_results);
    for (int i = 0; i < buffer_count; i++) {
        if (buffers[i].collected_q)
            rpcmem_free(buffers[i].collected_q);
        if (buffers[i].collected_v)
            rpcmem_free(buffers[i].collected_v);
        if (buffers[i].collected_diff)
            rpcmem_free(buffers[i].collected_diff);
        if (buffers[i].collected_cid)
            rpcmem_free(buffers[i].collected_cid);
        if (buffers[i].all_cluster_sizes)
            rpcmem_free(buffers[i].all_cluster_sizes);
        if (buffers[i].all_dsp_out_ids)
            rpcmem_free(buffers[i].all_dsp_out_ids);
        free(buffers[i].current_batch_size);
        free(buffers[i].batch_dists);
        free(buffers[i].batch_scored);
        free(buffers[i].ranked_centers);
        free(buffers[i].batch_base_scored);
    }
    if (processed_weights)
        rpcmem_free(processed_weights);
    if (inv_scales_255)
        rpcmem_free(inv_scales_255);
    if (d_candidates)
        rpcmem_free(d_candidates);
    free(centers);
    if (d_gt_data)
        rpcmem_free(d_gt_data);
    if (d_assign_ids)
        rpcmem_free(d_assign_ids);
    if (d_assign_offsets)
        rpcmem_free(d_assign_offsets);
    close_base_fvecs_map(&base_map);
    calculator_close(handle);
    free_sq_data(&sq_data, q_d_data);
    if (calculator_URI_domain)
        free(calculator_URI_domain);
    return nErr;
}
