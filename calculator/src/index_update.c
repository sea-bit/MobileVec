#include "index_update.h"

#include <ctype.h>
#include <float.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int ensure_tombstones(TombstoneTable *t) {
    if (!t)
        return -1;
    if (t->deleted)
        return 0;
    if (t->total_vec <= 0)
        return -1;
    t->deleted = (uint8_t *)calloc((size_t)t->total_vec, sizeof(uint8_t));
    return t->deleted ? 0 : -1;
}

static int reserve_delta(DeltaBuffer *d, int32_t needed) {
    int32_t new_cap;
    float *new_data;
    DeltaMeta *new_meta;

    if (!d || needed < 0)
        return -1;
    if (d->capacity >= needed)
        return 0;

    new_cap = d->capacity > 0 ? d->capacity * 2 : 64;
    while (new_cap < needed) {
        if (new_cap > INT32_MAX / 2)
            return -1;
        new_cap *= 2;
    }

    new_data = (float *)realloc(d->data, (size_t)new_cap * (size_t)d->dim * sizeof(float));
    if (!new_data)
        return -1;
    d->data = new_data;

    new_meta = (DeltaMeta *)realloc(d->meta, (size_t)new_cap * sizeof(DeltaMeta));
    if (!new_meta)
        return -1;
    d->meta = new_meta;
    d->capacity = new_cap;
    return 0;
}

static void insert_candidate_sorted(UpdateScoredCandidate *out, int *count, int topk,
                                    UpdateScoredCandidate cand) {
    int pos;

    if (!out || !count || topk <= 0)
        return;
    if (*count >= topk && cand.dist >= out[*count - 1].dist)
        return;

    pos = *count;
    if (pos < topk) {
        (*count)++;
    } else {
        pos = topk - 1;
    }

    while (pos > 0 && cand.dist < out[pos - 1].dist) {
        out[pos] = out[pos - 1];
        pos--;
    }
    out[pos] = cand;
}

static int compare_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db)
        return -1;
    if (da > db)
        return 1;
    return 0;
}

static int append_delete_id(DeleteWorkload *out, int32_t id) {
    int32_t new_count;
    int32_t *new_ids;

    if (!out)
        return -1;
    new_count = out->count + 1;
    new_ids = (int32_t *)realloc(out->ids, (size_t)new_count * sizeof(int32_t));
    if (!new_ids)
        return -1;
    out->ids = new_ids;
    out->ids[out->count] = id;
    out->count = new_count;
    return 0;
}

static int64_t file_size_or_zero(const char *path) {
    struct stat st;
    if (!path || stat(path, &st) != 0)
        return 0;
    return (int64_t)st.st_size;
}

static int build_output_path(char *dst, size_t dst_size, const char *prefix, const char *suffix) {
    int n;
    if (!dst || dst_size == 0 || !prefix || !suffix)
        return -1;
    n = snprintf(dst, dst_size, "%s%s", prefix, suffix);
    return (n >= 0 && (size_t)n < dst_size) ? 0 : -1;
}

static int append_member(int32_t **members, int32_t *count, int32_t *cap, int32_t id) {
    int32_t new_cap;
    int32_t *new_members;

    if (!members || !count || !cap)
        return -1;
    if (*count >= *cap) {
        new_cap = *cap > 0 ? *cap * 2 : 64;
        new_members = (int32_t *)realloc(*members, (size_t)new_cap * sizeof(int32_t));
        if (!new_members)
            return -1;
        *members = new_members;
        *cap = new_cap;
    }
    (*members)[(*count)++] = id;
    return 0;
}

static float reconstruct_value(const float *mins, const float *scales, const int8_t *codes_i8, int32_t dim,
                               int32_t vid, int32_t d) {
    return mins[d] + (float)(codes_i8[(size_t)vid * (size_t)dim + d] + 128) * (scales[d] / 255.0f);
}

static const float *find_delta_vector_by_id(const IndexUpdateState *st, int32_t id) {
    if (!st)
        return NULL;
    for (int i = 0; i < st->delta.count; i++) {
        if (st->delta.meta[i].id == id) {
            return st->delta.data + (size_t)i * (size_t)st->delta.dim;
        }
    }
    return NULL;
}

int update_state_init(IndexUpdateState *st, int32_t base_total_vec, int32_t dim, int32_t num_clusters) {
    if (!st || base_total_vec < 0 || dim <= 0 || num_clusters <= 0)
        return -1;
    memset(st, 0, sizeof(*st));
    st->tombstones.total_vec = base_total_vec;
    st->delta.dim = dim;
    st->delta.next_id = base_total_vec;
    st->num_clusters = num_clusters;
    st->affected_clusters = (uint8_t *)calloc((size_t)num_clusters, sizeof(uint8_t));
    if (!st->affected_clusters) {
        memset(st, 0, sizeof(*st));
        return -1;
    }
    return 0;
}

void update_state_free(IndexUpdateState *st) {
    if (!st)
        return;
    free(st->tombstones.deleted);
    free(st->delta.data);
    free(st->delta.meta);
    free(st->affected_clusters);
    memset(st, 0, sizeof(*st));
}

int update_is_deleted(const IndexUpdateState *st, int32_t id) {
    if (!st || !st->tombstones.deleted || id < 0 || id >= st->tombstones.total_vec)
        return 0;
    return st->tombstones.deleted[id] ? 1 : 0;
}

int update_mark_delete(IndexUpdateState *st, int32_t id) {
    if (!st)
        return -1;
    if (id < 0 || id >= st->tombstones.total_vec) {
        st->tombstones.invalid_delete_count++;
        return 0;
    }
    if (ensure_tombstones(&st->tombstones) != 0)
        return -1;
    if (!st->tombstones.deleted[id]) {
        st->tombstones.deleted[id] = 1;
        st->tombstones.delete_count++;
    }
    return 0;
}

int update_add_delta(IndexUpdateState *st, const float *vec, int32_t cluster_id) {
    int32_t idx;
    int32_t id;

    if (!st || !vec || cluster_id < 0 || cluster_id >= st->num_clusters)
        return -1;
    if (reserve_delta(&st->delta, st->delta.count + 1) != 0)
        return -1;

    idx = st->delta.count;
    id = st->delta.next_id++;
    memcpy(st->delta.data + (size_t)idx * (size_t)st->delta.dim, vec,
           (size_t)st->delta.dim * sizeof(float));
    st->delta.meta[idx].id = id;
    st->delta.meta[idx].cluster_id = cluster_id;
    st->delta.count++;
    if (st->affected_clusters)
        st->affected_clusters[cluster_id] = 1;
    return id;
}

int update_route_by_sq_center(const float *vec, int32_t dim, const float *mins, const float *scales,
                              int32_t num_clusters) {
    int best = -1;
    float best_dist = FLT_MAX;

    if (!vec || !mins || !scales || dim <= 0 || num_clusters <= 0)
        return -1;

    for (int c = 0; c < num_clusters; c++) {
        float dist = 0.0f;
        const float *c_mins = mins + (size_t)c * (size_t)dim;
        const float *c_scales = scales + (size_t)c * (size_t)dim;
        for (int d = 0; d < dim; d++) {
            float center = c_mins[d] + 0.5f * c_scales[d];
            float diff = vec[d] - center;
            dist += diff * diff;
        }
        if (dist < best_dist) {
            best_dist = dist;
            best = c;
        }
    }
    return best;
}

int update_delta_search_topk(const IndexUpdateState *st, const float *query, int32_t dim,
                             UpdateScoredCandidate *out, int topk) {
    int out_count = 0;

    if (!st || !query || !out || topk <= 0 || dim <= 0 || dim != st->delta.dim)
        return 0;

    for (int i = 0; i < st->delta.count; i++) {
        float dist = 0.0f;
        const float *v = st->delta.data + (size_t)i * (size_t)dim;
        UpdateScoredCandidate cand;
        for (int d = 0; d < dim; d++) {
            float diff = query[d] - v[d];
            dist += diff * diff;
        }
        cand.id = st->delta.meta[i].id;
        cand.dist = dist;
        insert_candidate_sorted(out, &out_count, topk, cand);
    }
    return out_count;
}

int update_delta_search_topk_filtered(const IndexUpdateState *st, const float *query, int32_t dim,
                                      UpdateScoredCandidate *out, int topk,
                                      const int32_t *candidate_clusters, int candidate_count,
                                      int32_t num_clusters) {
    int out_count = 0;
    uint8_t *allowed = NULL;

    if (!st || !query || !out || topk <= 0 || dim <= 0 || dim != st->delta.dim)
        return 0;
    if (!candidate_clusters || candidate_count <= 0 || num_clusters <= 0) {
        return update_delta_search_topk(st, query, dim, out, topk);
    }

    allowed = (uint8_t *)calloc((size_t)num_clusters, sizeof(uint8_t));
    if (!allowed) {
        return update_delta_search_topk(st, query, dim, out, topk);
    }
    for (int i = 0; i < candidate_count; i++) {
        int32_t cid = candidate_clusters[i];
        if (cid >= 0 && cid < num_clusters)
            allowed[cid] = 1;
    }

    for (int i = 0; i < st->delta.count; i++) {
        int32_t cid = st->delta.meta[i].cluster_id;
        if (cid < 0 || cid >= num_clusters || !allowed[cid])
            continue;
        float dist = 0.0f;
        const float *v = st->delta.data + (size_t)i * (size_t)dim;
        UpdateScoredCandidate cand;
        for (int d = 0; d < dim; d++) {
            float diff = query[d] - v[d];
            dist += diff * diff;
        }
        cand.id = st->delta.meta[i].id;
        cand.dist = dist;
        insert_candidate_sorted(out, &out_count, topk, cand);
    }

    free(allowed);
    return out_count;
}

int update_merge_topk(const UpdateScoredCandidate *base, int base_count, const UpdateScoredCandidate *delta,
                      int delta_count, UpdateScoredCandidate *out, int topk) {
    int out_count = 0;

    if (!out || topk <= 0)
        return 0;
    for (int i = 0; base && i < base_count; i++) {
        insert_candidate_sorted(out, &out_count, topk, base[i]);
    }
    for (int i = 0; delta && i < delta_count; i++) {
        insert_candidate_sorted(out, &out_count, topk, delta[i]);
    }
    return out_count;
}

int update_parse_delete_ids_text(IndexUpdateState *st, const char *text) {
    const char *p = text;

    if (!st || !text)
        return -1;

    while (*p) {
        char *end = NULL;
        long id;

        while (*p && (isspace((unsigned char)*p) || *p == ','))
            p++;
        if (!*p)
            break;

        errno = 0;
        id = strtol(p, &end, 10);
        if (end == p) {
            while (*p && !isspace((unsigned char)*p) && *p != ',')
                p++;
            st->tombstones.invalid_delete_count++;
            continue;
        }
        if (errno == ERANGE || id < INT32_MIN || id > INT32_MAX) {
            st->tombstones.invalid_delete_count++;
        } else if (update_mark_delete(st, (int32_t)id) != 0) {
            return -1;
        }
        p = end;
    }
    return 0;
}

void update_latency_summary(const double *samples, int count, UpdateLatencySummary *out) {
    double *copy;

    if (!out)
        return;
    memset(out, 0, sizeof(*out));
    out->count = count;
    if (!samples || count <= 0)
        return;

    copy = (double *)malloc((size_t)count * sizeof(double));
    if (!copy)
        return;
    memcpy(copy, samples, (size_t)count * sizeof(double));
    qsort(copy, (size_t)count, sizeof(double), compare_double_asc);

    for (int i = 0; i < count; i++) {
        out->total_ms += samples[i];
        if (samples[i] > out->max_ms)
            out->max_ms = samples[i];
    }
    out->avg_ms = out->total_ms / (double)count;
    out->p50_ms = copy[count / 2];
    out->p95_ms = copy[(int)((count - 1) * 0.95 + 0.999999)];
    free(copy);
}

int update_load_insert_fvecs(const char *path, InsertWorkload *out) {
    FILE *fp;
    long file_size;
    int32_t dim;
    int32_t count;
    int64_t row_bytes;
    float *data;

    if (!path || !out)
        return -1;
    memset(out, 0, sizeof(*out));

    fp = fopen(path, "rb");
    if (!fp)
        return -1;

    if (fread(&dim, sizeof(int32_t), 1, fp) != 1 || dim <= 0) {
        fclose(fp);
        return -1;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    file_size = ftell(fp);
    if (file_size <= 0) {
        fclose(fp);
        return -1;
    }
    row_bytes = (int64_t)sizeof(int32_t) + (int64_t)dim * (int64_t)sizeof(float);
    if (row_bytes <= 0 || file_size % row_bytes != 0) {
        fclose(fp);
        return -1;
    }
    count = (int32_t)(file_size / row_bytes);
    if (count <= 0) {
        fclose(fp);
        return -1;
    }

    data = (float *)malloc((size_t)count * (size_t)dim * sizeof(float));
    if (!data) {
        fclose(fp);
        return -1;
    }

    if (fseek(fp, 0, SEEK_SET) != 0) {
        free(data);
        fclose(fp);
        return -1;
    }

    for (int32_t i = 0; i < count; i++) {
        int32_t row_dim = 0;
        if (fread(&row_dim, sizeof(int32_t), 1, fp) != 1 || row_dim != dim) {
            free(data);
            fclose(fp);
            return -1;
        }
        if (fread(data + (size_t)i * (size_t)dim, sizeof(float), (size_t)dim, fp) != (size_t)dim) {
            free(data);
            fclose(fp);
            return -1;
        }
    }

    fclose(fp);
    out->data = data;
    out->count = count;
    out->dim = dim;
    return 0;
}

void update_free_insert_workload(InsertWorkload *workload) {
    if (!workload)
        return;
    free(workload->data);
    memset(workload, 0, sizeof(*workload));
}

int update_load_delete_ids(const char *path, DeleteWorkload *out) {
    FILE *fp;
    long file_size;
    char *text;
    const char *p;

    if (!path || !out)
        return -1;
    memset(out, 0, sizeof(*out));

    fp = fopen(path, "rb");
    if (!fp)
        return -1;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    file_size = ftell(fp);
    if (file_size < 0) {
        fclose(fp);
        return -1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }

    text = (char *)malloc((size_t)file_size + 1);
    if (!text) {
        fclose(fp);
        return -1;
    }
    if (file_size > 0 && fread(text, 1, (size_t)file_size, fp) != (size_t)file_size) {
        free(text);
        fclose(fp);
        return -1;
    }
    text[file_size] = '\0';
    fclose(fp);

    p = text;
    while (*p) {
        char *end = NULL;
        long id;

        while (*p && (isspace((unsigned char)*p) || *p == ','))
            p++;
        if (!*p)
            break;

        errno = 0;
        id = strtol(p, &end, 10);
        if (end == p) {
            while (*p && !isspace((unsigned char)*p) && *p != ',')
                p++;
            out->invalid_token_count++;
            continue;
        }
        if (errno == ERANGE || id < INT32_MIN || id > INT32_MAX) {
            out->invalid_token_count++;
        } else if (append_delete_id(out, (int32_t)id) != 0) {
            free(text);
            update_free_delete_workload(out);
            return -1;
        }
        p = end;
    }

    free(text);
    return 0;
}

void update_free_delete_workload(DeleteWorkload *workload) {
    if (!workload)
        return;
    free(workload->ids);
    memset(workload, 0, sizeof(*workload));
}

int update_load_delete_file(IndexUpdateState *st, const char *path) {
    FILE *fp;
    long file_size;
    char *text;
    int ret;

    if (!st || !path)
        return -1;
    fp = fopen(path, "rb");
    if (!fp)
        return -1;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }
    file_size = ftell(fp);
    if (file_size < 0) {
        fclose(fp);
        return -1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }

    text = (char *)malloc((size_t)file_size + 1);
    if (!text) {
        fclose(fp);
        return -1;
    }
    if (file_size > 0 && fread(text, 1, (size_t)file_size, fp) != (size_t)file_size) {
        free(text);
        fclose(fp);
        return -1;
    }
    text[file_size] = '\0';
    fclose(fp);

    ret = update_parse_delete_ids_text(st, text);
    free(text);
    return ret;
}

int update_write_batch_files(const IndexUpdateState *st, const char *output_prefix,
                             const char *base_sq_path, const char *base_assign_path, int32_t dim,
                             int32_t bits, int32_t num_clusters, const float *cluster_mins,
                             const float *cluster_scales, const int32_t *vec_to_cluster,
                             const int8_t *codes_i8, const int32_t *assign_ids,
                             const int32_t *assign_offsets, BatchRewriteMetrics *metrics) {
    char sq_path[512];
    char assign_path[512];
    char manifest_path[512];
    int32_t output_total;
    int32_t output_slots;
    int32_t *output_vtc = NULL;
    uint8_t *output_codes = NULL;
    float *output_mins = NULL;
    float *output_maxs = NULL;
    int32_t **members = NULL;
    int32_t *member_counts = NULL;
    int32_t *member_caps = NULL;
    uint8_t *touched_clusters = NULL;
    FILE *fp = NULL;
    int ret = -1;

    (void)vec_to_cluster;

    if (!st || !output_prefix || dim <= 0 || bits <= 0 || num_clusters <= 0 || !cluster_mins ||
        !cluster_scales || !codes_i8 || !assign_ids || !assign_offsets || !metrics) {
        return -1;
    }

    memset(metrics, 0, sizeof(*metrics));
    metrics->merge_triggered = 1;
    metrics->base_sq_bytes = file_size_or_zero(base_sq_path);
    metrics->base_assign_bytes = file_size_or_zero(base_assign_path);

    if (build_output_path(sq_path, sizeof(sq_path), output_prefix, "_cluster_sq.fvecs") != 0 ||
        build_output_path(assign_path, sizeof(assign_path), output_prefix, "_assignments.ivecs") != 0 ||
        build_output_path(manifest_path, sizeof(manifest_path), output_prefix, "_manifest.txt") != 0) {
        return -1;
    }

    output_total = st->tombstones.total_vec - st->tombstones.delete_count + st->delta.count;
    output_slots = st->tombstones.total_vec + st->delta.count;
    if (output_total < 0 || output_slots < output_total)
        return -1;

    output_vtc = (int32_t *)malloc((size_t)output_slots * sizeof(int32_t));
    output_codes = (uint8_t *)malloc((size_t)output_slots * (size_t)dim * sizeof(uint8_t));
    output_mins = (float *)malloc((size_t)num_clusters * (size_t)dim * sizeof(float));
    output_maxs = (float *)malloc((size_t)num_clusters * (size_t)dim * sizeof(float));
    members = (int32_t **)calloc((size_t)num_clusters, sizeof(int32_t *));
    member_counts = (int32_t *)calloc((size_t)num_clusters, sizeof(int32_t));
    member_caps = (int32_t *)calloc((size_t)num_clusters, sizeof(int32_t));
    touched_clusters = (uint8_t *)calloc((size_t)num_clusters, sizeof(uint8_t));
    if (!output_vtc || !output_codes || !output_mins || !output_maxs || !members || !member_counts ||
        !member_caps || !touched_clusters) {
        goto cleanup;
    }
    if (st->affected_clusters) {
        memcpy(touched_clusters, st->affected_clusters, (size_t)num_clusters * sizeof(uint8_t));
    }

    for (int32_t i = 0; i < output_slots; i++)
        output_vtc[i] = -1;
    memset(output_codes, 0, (size_t)output_slots * (size_t)dim * sizeof(uint8_t));

    for (int32_t c = 0; c < num_clusters; c++) {
        for (int32_t i = assign_offsets[c]; i < assign_offsets[c + 1]; i++) {
            int32_t id = assign_ids[i];
            if (id < 0 || id >= st->tombstones.total_vec)
                continue;
            if (update_is_deleted(st, id)) {
                touched_clusters[c] = 1;
                continue;
            }
            if (append_member(&members[c], &member_counts[c], &member_caps[c], id) != 0)
                goto cleanup;
        }
    }

    for (int32_t i = 0; i < st->delta.count; i++) {
        int32_t cid = st->delta.meta[i].cluster_id;
        int32_t id = st->delta.meta[i].id;
        if (cid < 0 || cid >= num_clusters || id < 0 || id >= output_slots)
            goto cleanup;
        if (append_member(&members[cid], &member_counts[cid], &member_caps[cid], id) != 0)
            goto cleanup;
    }

    memcpy(output_mins, cluster_mins, (size_t)num_clusters * (size_t)dim * sizeof(float));
    for (int32_t c = 0; c < num_clusters; c++) {
        for (int32_t d = 0; d < dim; d++) {
            output_maxs[(size_t)c * (size_t)dim + d] =
                cluster_mins[(size_t)c * (size_t)dim + d] + cluster_scales[(size_t)c * (size_t)dim + d];
        }
    }

    for (int32_t c = 0; c < num_clusters; c++) {
        int affected = touched_clusters[c] != 0;
        const float *old_mins = cluster_mins + (size_t)c * (size_t)dim;
        const float *old_scales = cluster_scales + (size_t)c * (size_t)dim;
        float *new_mins = output_mins + (size_t)c * (size_t)dim;
        float *new_maxs = output_maxs + (size_t)c * (size_t)dim;

        if (affected || st->tombstones.delete_count > 0) {
            for (int32_t d = 0; d < dim; d++) {
                new_mins[d] = FLT_MAX;
                new_maxs[d] = -FLT_MAX;
            }

            for (int32_t m = 0; m < member_counts[c]; m++) {
                int32_t id = members[c][m];
                const float *delta_vec = find_delta_vector_by_id(st, id);
                for (int32_t d = 0; d < dim; d++) {
                    float value = delta_vec ? delta_vec[d]
                                            : reconstruct_value(old_mins, old_scales, codes_i8, dim, id, d);
                    if (value < new_mins[d])
                        new_mins[d] = value;
                    if (value > new_maxs[d])
                        new_maxs[d] = value;
                }
            }

            if (member_counts[c] == 0) {
                memcpy(new_mins, old_mins, (size_t)dim * sizeof(float));
                for (int32_t d = 0; d < dim; d++)
                    new_maxs[d] = old_mins[d] + old_scales[d];
            } else {
                for (int32_t d = 0; d < dim; d++) {
                    if (new_maxs[d] - new_mins[d] < 1e-6f)
                        new_maxs[d] = new_mins[d] + 1e-6f;
                }
            }
        }

        for (int32_t m = 0; m < member_counts[c]; m++) {
            int32_t id = members[c][m];
            const float *delta_vec = find_delta_vector_by_id(st, id);
            if (id < 0 || id >= output_slots)
                goto cleanup;
            output_vtc[id] = c;
            for (int32_t d = 0; d < dim; d++) {
                float value = delta_vec ? delta_vec[d]
                                        : reconstruct_value(old_mins, old_scales, codes_i8, dim, id, d);
                float range = new_maxs[d] - new_mins[d];
                float q = (value - new_mins[d]) * 255.0f / range;
                if (q < 0.0f)
                    q = 0.0f;
                if (q > 255.0f)
                    q = 255.0f;
                output_codes[(size_t)id * (size_t)dim + d] = (uint8_t)(q + 0.5f);
            }
        }
    }

    fp = fopen(sq_path, "wb");
    if (!fp)
        goto cleanup;
    {
        int32_t header[4] = {dim, bits, output_slots, num_clusters};
        if (fwrite(header, sizeof(int32_t), 4, fp) != 4)
            goto cleanup;
        for (int32_t c = 0; c < num_clusters; c++) {
            if (fwrite(output_mins + (size_t)c * (size_t)dim, sizeof(float), (size_t)dim, fp) !=
                (size_t)dim)
                goto cleanup;
            if (fwrite(output_maxs + (size_t)c * (size_t)dim, sizeof(float), (size_t)dim, fp) !=
                (size_t)dim)
                goto cleanup;
        }
        if (fwrite(output_vtc, sizeof(int32_t), (size_t)output_slots, fp) != (size_t)output_slots)
            goto cleanup;
        if (fwrite(output_codes, sizeof(uint8_t), (size_t)output_slots * (size_t)dim, fp) !=
            (size_t)output_slots * (size_t)dim)
            goto cleanup;
    }
    fclose(fp);
    fp = NULL;

    fp = fopen(assign_path, "wb");
    if (!fp)
        goto cleanup;
    for (int32_t c = 0; c < num_clusters; c++) {
        if (fwrite(&member_counts[c], sizeof(int32_t), 1, fp) != 1)
            goto cleanup;
        if (member_counts[c] > 0 &&
            fwrite(members[c], sizeof(int32_t), (size_t)member_counts[c], fp) != (size_t)member_counts[c]) {
            goto cleanup;
        }
    }
    fclose(fp);
    fp = NULL;

    metrics->updated_sq_bytes = file_size_or_zero(sq_path);
    metrics->updated_assign_bytes = file_size_or_zero(assign_path);
    metrics->persistent_size_delta_bytes = (metrics->updated_sq_bytes + metrics->updated_assign_bytes) -
                                           (metrics->base_sq_bytes + metrics->base_assign_bytes);
    for (int32_t c = 0; c < num_clusters; c++) {
        if (touched_clusters[c])
            metrics->affected_clusters++;
    }

    fp = fopen(manifest_path, "w");
    if (!fp)
        goto cleanup;
    fprintf(fp, "base_total_vec=%d\n", st->tombstones.total_vec);
    fprintf(fp, "inserted_vectors=%d\n", st->delta.count);
    fprintf(fp, "deleted_vectors=%d\n", st->tombstones.delete_count);
    fprintf(fp, "invalid_deletes=%d\n", st->tombstones.invalid_delete_count);
    fprintf(fp, "output_slots=%d\n", output_slots);
    fprintf(fp, "surviving_vectors=%d\n", output_total);
    fprintf(fp, "num_clusters=%d\n", num_clusters);
    fprintf(fp, "affected_clusters=%d\n", metrics->affected_clusters);
    fprintf(fp, "base_sq_bytes=%lld\n", (long long)metrics->base_sq_bytes);
    fprintf(fp, "updated_sq_bytes=%lld\n", (long long)metrics->updated_sq_bytes);
    fprintf(fp, "base_assign_bytes=%lld\n", (long long)metrics->base_assign_bytes);
    fprintf(fp, "updated_assign_bytes=%lld\n", (long long)metrics->updated_assign_bytes);
    fprintf(fp, "persistent_size_delta_bytes=%lld\n", (long long)metrics->persistent_size_delta_bytes);
    fclose(fp);
    fp = NULL;

    ret = 0;

cleanup:
    if (fp)
        fclose(fp);
    if (members) {
        for (int32_t c = 0; c < num_clusters; c++)
            free(members[c]);
    }
    free(members);
    free(member_counts);
    free(member_caps);
    free(touched_clusters);
    free(output_vtc);
    free(output_codes);
    free(output_mins);
    free(output_maxs);
    return ret;
}
