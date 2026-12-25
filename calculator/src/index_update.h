#ifndef INDEX_UPDATE_H
#define INDEX_UPDATE_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    int32_t total_vec;
    int32_t delete_count;
    int32_t invalid_delete_count;
    uint8_t *deleted;
} TombstoneTable;

typedef struct {
    int32_t id;
    int32_t cluster_id;
} DeltaMeta;

typedef struct {
    int32_t dim;
    int32_t count;
    int32_t capacity;
    int32_t next_id;
    float *data;
    DeltaMeta *meta;
} DeltaBuffer;

typedef struct {
    TombstoneTable tombstones;
    DeltaBuffer delta;
    int32_t num_clusters;
    uint8_t *affected_clusters;
} IndexUpdateState;

typedef struct {
    int32_t id;
    float dist;
} UpdateScoredCandidate;

typedef struct {
    int count;
    double total_ms;
    double avg_ms;
    double p50_ms;
    double p95_ms;
    double max_ms;
} UpdateLatencySummary;

typedef struct {
    float *data;
    int32_t count;
    int32_t dim;
} InsertWorkload;

typedef struct {
    int32_t *ids;
    int32_t count;
    int32_t invalid_token_count;
} DeleteWorkload;

typedef struct {
    int merge_triggered;
    double merge_ms;
    int32_t affected_clusters;
    int64_t base_sq_bytes;
    int64_t updated_sq_bytes;
    int64_t base_assign_bytes;
    int64_t updated_assign_bytes;
    int64_t persistent_size_delta_bytes;
} BatchRewriteMetrics;

int update_state_init(IndexUpdateState *st, int32_t base_total_vec, int32_t dim, int32_t num_clusters);
void update_state_free(IndexUpdateState *st);
int update_is_deleted(const IndexUpdateState *st, int32_t id);
int update_mark_delete(IndexUpdateState *st, int32_t id);
int update_add_delta(IndexUpdateState *st, const float *vec, int32_t cluster_id);
int update_route_by_sq_center(const float *vec, int32_t dim, const float *mins, const float *scales,
                              int32_t num_clusters);
int update_delta_search_topk(const IndexUpdateState *st, const float *query, int32_t dim,
                             UpdateScoredCandidate *out, int topk);
int update_delta_search_topk_filtered(const IndexUpdateState *st, const float *query, int32_t dim,
                                      UpdateScoredCandidate *out, int topk,
                                      const int32_t *candidate_clusters, int candidate_count,
                                      int32_t num_clusters);
int update_merge_topk(const UpdateScoredCandidate *base, int base_count, const UpdateScoredCandidate *delta,
                      int delta_count, UpdateScoredCandidate *out, int topk);
int update_parse_delete_ids_text(IndexUpdateState *st, const char *text);
void update_latency_summary(const double *samples, int count, UpdateLatencySummary *out);
int update_load_insert_fvecs(const char *path, InsertWorkload *out);
void update_free_insert_workload(InsertWorkload *workload);
int update_load_delete_ids(const char *path, DeleteWorkload *out);
void update_free_delete_workload(DeleteWorkload *workload);
int update_load_delete_file(IndexUpdateState *st, const char *path);
int update_write_batch_files(const IndexUpdateState *st, const char *output_prefix,
                             const char *base_sq_path, const char *base_assign_path, int32_t dim,
                             int32_t bits, int32_t num_clusters, const float *cluster_mins,
                             const float *cluster_scales, const int32_t *vec_to_cluster,
                             const int8_t *codes_i8, const int32_t *assign_ids,
                             const int32_t *assign_offsets, BatchRewriteMetrics *metrics);

#endif
