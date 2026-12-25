#include "index_update.h"

#include <math.h>
#include <stdio.h>

#define ASSERT_TRUE(expr)                                                                                  \
    do {                                                                                                   \
        if (!(expr)) {                                                                                     \
            fprintf(stderr, "ASSERT_TRUE failed at %s:%d: %s\n", __FILE__, __LINE__, #expr);               \
            return 1;                                                                                      \
        }                                                                                                  \
    } while (0)
#define ASSERT_EQ_INT(a, b)                                                                                \
    do {                                                                                                   \
        int _a = (int)(a);                                                                                 \
        int _b = (int)(b);                                                                                 \
        if (_a != _b) {                                                                                    \
            fprintf(stderr, "ASSERT_EQ_INT failed at %s:%d: %s got %d expected %d\n", __FILE__, __LINE__,  \
                    #a, _a, _b);                                                                           \
            return 1;                                                                                      \
        }                                                                                                  \
    } while (0)
#define ASSERT_NEAR(a, b, eps)                                                                             \
    do {                                                                                                   \
        double _a = (double)(a);                                                                           \
        double _b = (double)(b);                                                                           \
        if (fabs(_a - _b) > (eps)) {                                                                       \
            fprintf(stderr, "ASSERT_NEAR failed at %s:%d: %s got %.9f expected %.9f\n", __FILE__,          \
                    __LINE__, #a, _a, _b);                                                                 \
            return 1;                                                                                      \
        }                                                                                                  \
    } while (0)

static int test_tombstone_parse_ignores_invalid_and_duplicates(void) {
    IndexUpdateState st;
    ASSERT_EQ_INT(update_state_init(&st, 5, 2, 2), 0);
    ASSERT_EQ_INT(update_parse_delete_ids_text(&st, "1, 2\n2 -1 99 4"), 0);
    ASSERT_EQ_INT(st.tombstones.delete_count, 3);
    ASSERT_EQ_INT(st.tombstones.invalid_delete_count, 2);
    ASSERT_EQ_INT(update_is_deleted(&st, 1), 1);
    ASSERT_EQ_INT(update_is_deleted(&st, 2), 1);
    ASSERT_EQ_INT(update_is_deleted(&st, 4), 1);
    ASSERT_EQ_INT(update_is_deleted(&st, 0), 0);
    update_state_free(&st);
    return 0;
}

static int test_delta_search_returns_inserted_ids_in_l2_order(void) {
    IndexUpdateState st;
    float a[2] = {0.0f, 0.0f};
    float b[2] = {3.0f, 4.0f};
    float q[2] = {0.0f, 1.0f};
    UpdateScoredCandidate out[2];
    ASSERT_EQ_INT(update_state_init(&st, 10, 2, 2), 0);
    ASSERT_EQ_INT(update_add_delta(&st, a, 0), 10);
    ASSERT_EQ_INT(update_add_delta(&st, b, 1), 11);
    ASSERT_EQ_INT(update_delta_search_topk(&st, q, 2, out, 2), 2);
    ASSERT_EQ_INT(out[0].id, 10);
    ASSERT_NEAR(out[0].dist, 1.0, 1e-6);
    ASSERT_EQ_INT(out[1].id, 11);
    ASSERT_NEAR(out[1].dist, 18.0, 1e-6);
    update_state_free(&st);
    return 0;
}

static int test_delta_search_filtered_skips_non_candidate_clusters(void) {
    IndexUpdateState st;
    float near_non_candidate[2] = {0.0f, 0.0f};
    float far_candidate[2] = {10.0f, 0.0f};
    float q[2] = {0.0f, 0.0f};
    int32_t candidate_clusters[1] = {1};
    UpdateScoredCandidate out[2];
    ASSERT_EQ_INT(update_state_init(&st, 20, 2, 3), 0);
    ASSERT_EQ_INT(update_add_delta(&st, near_non_candidate, 0), 20);
    ASSERT_EQ_INT(update_add_delta(&st, far_candidate, 1), 21);
    ASSERT_EQ_INT(update_delta_search_topk_filtered(&st, q, 2, out, 2, candidate_clusters, 1, 3), 1);
    ASSERT_EQ_INT(out[0].id, 21);
    ASSERT_NEAR(out[0].dist, 100.0, 1e-6);
    update_state_free(&st);
    return 0;
}

static int test_merge_topk_sorts_base_and_delta(void) {
    UpdateScoredCandidate base[3] = {{2, 5.0f}, {3, 1.0f}, {4, 9.0f}};
    UpdateScoredCandidate delta[2] = {{10, 0.5f}, {11, 7.0f}};
    UpdateScoredCandidate out[3];
    ASSERT_EQ_INT(update_merge_topk(base, 3, delta, 2, out, 3), 3);
    ASSERT_EQ_INT(out[0].id, 10);
    ASSERT_EQ_INT(out[1].id, 3);
    ASSERT_EQ_INT(out[2].id, 2);
    return 0;
}

static int test_route_by_sq_center(void) {
    float mins[4] = {0.0f, 0.0f, 10.0f, 10.0f};
    float scales[4] = {2.0f, 2.0f, 2.0f, 2.0f};
    float near_second[2] = {10.5f, 11.0f};
    ASSERT_EQ_INT(update_route_by_sq_center(near_second, 2, mins, scales, 2), 1);
    return 0;
}

static int test_latency_summary_percentiles(void) {
    double samples[5] = {5.0, 1.0, 3.0, 2.0, 4.0};
    UpdateLatencySummary s;
    update_latency_summary(samples, 5, &s);
    ASSERT_EQ_INT(s.count, 5);
    ASSERT_NEAR(s.total_ms, 15.0, 1e-6);
    ASSERT_NEAR(s.avg_ms, 3.0, 1e-6);
    ASSERT_NEAR(s.p50_ms, 3.0, 1e-6);
    ASSERT_NEAR(s.p95_ms, 5.0, 1e-6);
    ASSERT_NEAR(s.max_ms, 5.0, 1e-6);
    return 0;
}

static int test_assignment_builder_drops_deleted_and_appends_delta(void) {
    IndexUpdateState st;
    float v[2] = {9.0f, 9.0f};
    ASSERT_EQ_INT(update_state_init(&st, 4, 2, 2), 0);
    ASSERT_EQ_INT(update_mark_delete(&st, 1), 0);
    ASSERT_EQ_INT(update_add_delta(&st, v, 1), 4);
    ASSERT_EQ_INT(st.delta.count, 1);
    ASSERT_EQ_INT(st.delta.meta[0].cluster_id, 1);
    ASSERT_EQ_INT(update_is_deleted(&st, 1), 1);
    update_state_free(&st);
    return 0;
}

int main(void) {
    ASSERT_EQ_INT(test_tombstone_parse_ignores_invalid_and_duplicates(), 0);
    ASSERT_EQ_INT(test_delta_search_returns_inserted_ids_in_l2_order(), 0);
    ASSERT_EQ_INT(test_delta_search_filtered_skips_non_candidate_clusters(), 0);
    ASSERT_EQ_INT(test_merge_topk_sorts_base_and_delta(), 0);
    ASSERT_EQ_INT(test_route_by_sq_center(), 0);
    ASSERT_EQ_INT(test_latency_summary_percentiles(), 0);
    ASSERT_EQ_INT(test_assignment_builder_drops_deleted_and_appends_delta(), 0);
    printf("index_update_test passed\n");
    return 0;
}
