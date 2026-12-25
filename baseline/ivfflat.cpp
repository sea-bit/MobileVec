#include <algorithm>

#include <chrono>

#include <cstring>

#include <fstream>

#include <iomanip>

#include <iostream>

#include <numeric>

#include <queue>

#include <random>

#include <stdexcept>

#include <string>

#include <unordered_set>

#include <utility>

#include <vector>

#ifdef _OPENMP

#include <omp.h>

#endif

using namespace std;

using namespace chrono;

struct FloatMatrix {

    vector<float> data;

    size_t n = 0;

    size_t d = 0;

    const float *row(size_t i) const { return data.data() + i * d; }
};

FloatMatrix read_fvecs_flat(const string &filename) {

    ifstream input(filename, ios::binary);

    if (!input) {

        throw runtime_error("Cannot open file: " + filename);
    }

    FloatMatrix matrix;

    while (true) {

        int dim = 0;

        input.read(reinterpret_cast<char *>(&dim), sizeof(int));

        if (!input) {

            break;
        }

        if (dim <= 0) {

            throw runtime_error("Invalid vector dimension in: " + filename);
        }

        if (matrix.d == 0) {

            matrix.d = static_cast<size_t>(dim);

        } else if (matrix.d != static_cast<size_t>(dim)) {

            throw runtime_error("Inconsistent vector dimension in: " + filename);
        }

        size_t old_size = matrix.data.size();

        matrix.data.resize(old_size + matrix.d);

        input.read(reinterpret_cast<char *>(matrix.data.data() + old_size),

                   matrix.d * sizeof(float));

        if (!input) {

            throw runtime_error("Truncated fvecs file: " + filename);
        }

        ++matrix.n;
    }

    return matrix;
}

vector<vector<int>> read_ivecs(const string &filename) {

    ifstream input(filename, ios::binary);

    if (!input) {

        throw runtime_error("Cannot open file: " + filename);
    }

    vector<vector<int>> data;

    while (true) {

        int dim = 0;

        input.read(reinterpret_cast<char *>(&dim), sizeof(int));

        if (!input) {

            break;
        }

        if (dim <= 0) {

            throw runtime_error("Invalid vector dimension in: " + filename);
        }

        vector<int> vec(dim);

        input.read(reinterpret_cast<char *>(vec.data()), dim * sizeof(int));

        if (!input) {

            throw runtime_error("Truncated ivecs file: " + filename);
        }

        data.push_back(std::move(vec));
    }

    return data;
}

inline float l2_distance_ptr(const float *a, const float *b, size_t d) {

    float dist = 0.0f;

    for (size_t i = 0; i < d; ++i) {

        float diff = a[i] - b[i];

        dist += diff * diff;
    }

    return dist;
}

float compute_recall(const vector<int> &gt, const vector<int> &pred, int k) {

    unordered_set<int> gt_set(gt.begin(), gt.begin() + min(k, static_cast<int>(gt.size())));

    int hit = 0;

    for (int i = 0; i < k && i < static_cast<int>(pred.size()); ++i) {

        if (gt_set.count(pred[i])) {

            ++hit;
        }
    }

    return hit / static_cast<float>(k);
}

class IVFIndexFlat {

  public:
    IVFIndexFlat(size_t dim, int nlist)

        : d_(dim),

          nlist_(nlist),

          centroids_(static_cast<size_t>(nlist) * dim),

          inverted_lists_(nlist) {

        if (dim == 0 || nlist <= 0) {

            throw invalid_argument("Invalid IVF parameters");
        }
    }

    void train(const FloatMatrix &base, int iterations = 8, size_t train_size = 0) {

        if (base.d != d_ || base.n < static_cast<size_t>(nlist_)) {

            throw invalid_argument("Training data dimension or size is invalid");
        }

        if (train_size == 0) {

            train_size = min(base.n, max<size_t>(static_cast<size_t>(nlist_) * 5, 5000));
        }

        train_size = min(train_size, base.n);

        train_size = max(train_size, static_cast<size_t>(nlist_));

        mt19937 rng(1234);

        vector<int> sample_ids(base.n);

        iota(sample_ids.begin(), sample_ids.end(), 0);

        shuffle(sample_ids.begin(), sample_ids.end(), rng);

        sample_ids.resize(train_size);

        for (int c = 0; c < nlist_; ++c) {

            const float *src = base.row(sample_ids[c]);

            memcpy(centroids_.data() + static_cast<size_t>(c) * d_, src, d_ * sizeof(float));
        }

        uniform_int_distribution<size_t> sample_pick(0, train_size - 1);

        for (int iter = 0; iter < iterations; ++iter) {

            vector<float> sums(static_cast<size_t>(nlist_) * d_, 0.0f);

            vector<int> counts(nlist_, 0);

#ifdef _OPENMP

            int thread_count = omp_get_max_threads();

            vector<vector<float>> local_sums(thread_count,
                                             vector<float>(static_cast<size_t>(nlist_) * d_, 0.0f));

            vector<vector<int>> local_counts(thread_count, vector<int>(nlist_, 0));

#pragma omp parallel for schedule(static)

            for (long long i = 0; i < static_cast<long long>(train_size); ++i) {

                int tid = omp_get_thread_num();

                const float *x = base.row(sample_ids[static_cast<size_t>(i)]);

                int cid = nearest_centroid(x);

                float *sum = local_sums[tid].data() + static_cast<size_t>(cid) * d_;

                for (size_t j = 0; j < d_; ++j) {

                    sum[j] += x[j];
                }

                local_counts[tid][cid] += 1;
            }

            for (int t = 0; t < thread_count; ++t) {

                for (int c = 0; c < nlist_; ++c) {

                    counts[c] += local_counts[t][c];

                    float *dst = sums.data() + static_cast<size_t>(c) * d_;

                    const float *src = local_sums[t].data() + static_cast<size_t>(c) * d_;

                    for (size_t j = 0; j < d_; ++j) {

                        dst[j] += src[j];
                    }
                }
            }

#else

            for (size_t i = 0; i < train_size; ++i) {

                const float *x = base.row(sample_ids[i]);

                int cid = nearest_centroid(x);

                float *sum = sums.data() + static_cast<size_t>(cid) * d_;

                for (size_t j = 0; j < d_; ++j) {

                    sum[j] += x[j];
                }

                counts[cid] += 1;
            }

#endif

            for (int c = 0; c < nlist_; ++c) {

                float *centroid = centroids_.data() + static_cast<size_t>(c) * d_;

                if (counts[c] == 0) {

                    const float *replacement = base.row(sample_ids[sample_pick(rng)]);

                    memcpy(centroid, replacement, d_ * sizeof(float));

                    continue;
                }

                const float inv_count = 1.0f / counts[c];

                const float *sum = sums.data() + static_cast<size_t>(c) * d_;

                for (size_t j = 0; j < d_; ++j) {

                    centroid[j] = sum[j] * inv_count;
                }
            }
        }
    }

    void add(const FloatMatrix &base) {

        if (base.d != d_) {

            throw invalid_argument("Base data dimension mismatch");
        }

        inverted_lists_.assign(nlist_, {});

        vector<int> assignments(base.n);

#ifdef _OPENMP

#pragma omp parallel for schedule(static)

#endif

        for (long long i = 0; i < static_cast<long long>(base.n); ++i) {

            assignments[static_cast<size_t>(i)] = nearest_centroid(base.row(static_cast<size_t>(i)));
        }

        vector<int> counts(nlist_, 0);

        for (int cid : assignments) {

            ++counts[cid];
        }

        for (int c = 0; c < nlist_; ++c) {

            inverted_lists_[c].reserve(counts[c]);
        }

        for (size_t i = 0; i < base.n; ++i) {

            inverted_lists_[assignments[i]].push_back(static_cast<int>(i));
        }
    }

    vector<pair<float, int>> search_candidates(const FloatMatrix &base,

                                               const float *query,

                                               int top_candidates,

                                               int nprobe) const {

        if (base.d != d_) {

            throw invalid_argument("Base data dimension mismatch");
        }

        nprobe = min(nprobe, nlist_);

        if (nprobe <= 0) {

            return {};
        }

        vector<pair<float, int>> centroid_dist;

        centroid_dist.reserve(nlist_);

        for (int c = 0; c < nlist_; ++c) {

            float dist = l2_distance_ptr(query, centroid(c), d_);

            centroid_dist.emplace_back(dist, c);
        }

        if (nprobe < nlist_) {

            nth_element(centroid_dist.begin(),

                        centroid_dist.begin() + nprobe,

                        centroid_dist.end());
        }

        centroid_dist.resize(nprobe);

        priority_queue<pair<float, int>> heap;

        for (const auto &item : centroid_dist) {

            int cid = item.second;

            for (int idx : inverted_lists_[cid]) {

                float dist = l2_distance_ptr(query, base.row(static_cast<size_t>(idx)), d_);

                if (static_cast<int>(heap.size()) < top_candidates) {

                    heap.emplace(dist, idx);

                } else if (dist < heap.top().first) {

                    heap.pop();

                    heap.emplace(dist, idx);
                }
            }
        }

        vector<pair<float, int>> result;

        result.reserve(heap.size());

        while (!heap.empty()) {

            result.push_back(heap.top());

            heap.pop();
        }

        sort(result.begin(), result.end());

        return result;
    }

  private:
    const float *centroid(int cid) const { return centroids_.data() + static_cast<size_t>(cid) * d_; }

    int nearest_centroid(const float *x) const {

        int best_id = 0;

        float best_dist = l2_distance_ptr(x, centroid(0), d_);

        for (int c = 1; c < nlist_; ++c) {

            float dist = l2_distance_ptr(x, centroid(c), d_);

            if (dist < best_dist) {

                best_dist = dist;

                best_id = c;
            }
        }

        return best_id;
    }

    size_t d_;

    int nlist_;

    vector<float> centroids_;

    vector<vector<int>> inverted_lists_;
};

int main() {

    string db_file = "data/sift/sift_base.fvecs";

    string query_file = "data/sift/sift_query.fvecs";

    string gt_file = "data/sift/sift_groundtruth.ivecs";

    auto database = read_fvecs_flat(db_file);

    auto queries = read_fvecs_flat(query_file);

    auto groundtruth = read_ivecs(gt_file);

    size_t d = database.d;

    size_t nb = database.n;

    size_t nq = queries.n;

    if (queries.d != d) {

        throw runtime_error("Query dimension mismatch");
    }

    if (groundtruth.size() < nq) {

        throw runtime_error("Groundtruth size is smaller than query size");
    }

    int nlist = 1000;

    int nprobe = 30;

    int top_candidates = 100;

    int topk = 10;

    cout << "Creating self-implemented IVF-Flat index..." << endl;

    IVFIndexFlat index(d, nlist);

    cout << "Training IVF-Flat index..." << endl;

    auto train_start = high_resolution_clock::now();

    index.train(database);

    auto train_end = high_resolution_clock::now();

    cout << "Training time: "

         << fixed << setprecision(2)

         << duration_cast<milliseconds>(train_end - train_start).count() / 1000.0

         << " s" << endl;

    cout << "Adding data to IVF-Flat index..." << endl;

    auto add_start = high_resolution_clock::now();

    index.add(database);

    auto add_end = high_resolution_clock::now();

    cout << "Add time: "

         << fixed << setprecision(2)

         << duration_cast<milliseconds>(add_end - add_start).count() / 1000.0

         << " s" << endl;

    vector<vector<int>> final_results(nq, vector<int>(topk, -1));

    double total_approx_time = 0.0;

    double total_rerank_time = 0.0;

    vector<double> per_query_time(nq);

    cout << "\nStarting retrieval with re-ranking..." << endl;

    for (size_t i = 0; i < nq; ++i) {

        const float *query_ptr = queries.row(i);

        auto approx_start = high_resolution_clock::now();

        vector<pair<float, int>> candidates =

            index.search_candidates(database, query_ptr, top_candidates, nprobe);

        auto approx_end = high_resolution_clock::now();

        double approx_duration =

            duration_cast<microseconds>(approx_end - approx_start).count() / 1000.0;

        auto rerank_start = high_resolution_clock::now();

        vector<pair<float, int>> candidate_dist;

        candidate_dist.reserve(candidates.size());

        unordered_set<int> seen;

        seen.reserve(candidates.size() * 2 + 1);

        for (const auto &candidate : candidates) {

            int idx = candidate.second;

            if (idx < 0 || idx >= static_cast<int>(nb)) {

                continue;
            }

            if (!seen.insert(idx).second) {

                continue;
            }

            float dist = l2_distance_ptr(query_ptr, database.row(static_cast<size_t>(idx)), d);

            candidate_dist.emplace_back(dist, idx);
        }

        sort(candidate_dist.begin(), candidate_dist.end());

        int take = min(topk, static_cast<int>(candidate_dist.size()));

        for (int j = 0; j < take; ++j) {

            final_results[i][j] = candidate_dist[j].second;
        }

        auto rerank_end = high_resolution_clock::now();

        double rerank_duration =

            duration_cast<microseconds>(rerank_end - rerank_start).count() / 1000.0;

        total_approx_time += approx_duration;

        total_rerank_time += rerank_duration;

        per_query_time[i] = approx_duration + rerank_duration;
    }

    double avg_approx_time = total_approx_time / nq;

    double avg_rerank_time = total_rerank_time / nq;

    double avg_total_time = (total_approx_time + total_rerank_time) / nq;

    double min_time = *min_element(per_query_time.begin(), per_query_time.end());

    double max_time = *max_element(per_query_time.begin(), per_query_time.end());

    cout << "\n=== Timing (top" << topk << ") ===" << endl;

    cout << "Mean approximate search time: " << fixed << setprecision(4) << avg_approx_time << " ms" << endl;

    cout << "Mean rerank time:   " << fixed << setprecision(4) << avg_rerank_time << " ms" << endl;

    cout << "Mean total time:       " << fixed << setprecision(4) << avg_total_time << " ms" << endl;

    cout << "Minimum total time:       " << fixed << setprecision(4) << min_time << " ms" << endl;

    cout << "Maximum total time:       " << fixed << setprecision(4) << max_time << " ms" << endl;

    cout << "\n=== Recall ===" << endl;

    float total_recall = 0.0f;

    for (size_t i = 0; i < nq; ++i) {

        total_recall += compute_recall(groundtruth[i], final_results[i], topk);
    }

    cout << "Recall@" << topk << " = " << fixed << setprecision(4)

         << total_recall / nq << endl;

    return 0;
}
