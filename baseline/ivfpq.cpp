#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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

        const size_t old_size = matrix.data.size();
        matrix.data.resize(old_size + matrix.d);
        input.read(reinterpret_cast<char *>(matrix.data.data() + old_size), matrix.d * sizeof(float));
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

        vector<int> vec(static_cast<size_t>(dim));
        input.read(reinterpret_cast<char *>(vec.data()), static_cast<size_t>(dim) * sizeof(int));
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
        const float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return dist;
}

float compute_recall(const vector<int> &gt, const vector<int> &pred, int k) {
    const int gt_take = min(k, static_cast<int>(gt.size()));
    unordered_set<int> gt_set(gt.begin(), gt.begin() + gt_take);

    int hit = 0;
    for (int i = 0; i < k && i < static_cast<int>(pred.size()); ++i) {
        if (gt_set.count(pred[static_cast<size_t>(i)])) {
            ++hit;
        }
    }
    return hit / static_cast<float>(k);
}

class IVFPQIndex {
  public:
    struct Entry {
        int id = -1;
        vector<uint8_t> code;
    };

    IVFPQIndex(size_t dim, int nlist, int m, int nbits)
        : d_(dim), nlist_(nlist), m_(m), nbits_(nbits), ksub_(1 << nbits),
          centroids_(static_cast<size_t>(nlist) * dim), inverted_lists_(static_cast<size_t>(nlist)) {
        if (dim == 0 || nlist <= 0 || m <= 0 || nbits <= 0 || nbits > 8) {
            throw invalid_argument("Invalid IVFPQ parameters");
        }
        if (static_cast<size_t>(m_) > d_) {
            throw invalid_argument("M cannot be larger than vector dimension");
        }

        sub_offsets_.resize(static_cast<size_t>(m_) + 1);
        for (int i = 0; i <= m_; ++i) {
            sub_offsets_[static_cast<size_t>(i)] = static_cast<size_t>(i) * d_ / static_cast<size_t>(m_);
        }

        pq_codebooks_.resize(static_cast<size_t>(m_));
        for (int sub = 0; sub < m_; ++sub) {
            const size_t sub_dim = sub_dimension(sub);
            pq_codebooks_[static_cast<size_t>(sub)].resize(static_cast<size_t>(ksub_) * sub_dim);
        }
    }

    void train(const FloatMatrix &base, int coarse_iterations = 8, int pq_iterations = 6,
               size_t train_size = 0) {
        if (base.d != d_) {
            throw invalid_argument("Training data dimension mismatch");
        }
        if (base.n < static_cast<size_t>(nlist_) || base.n < static_cast<size_t>(ksub_)) {
            throw invalid_argument("Training data is too small for nlist or PQ codebook size");
        }

        if (train_size == 0) {
            train_size = max<size_t>(static_cast<size_t>(nlist_) * 20, 10000);
            train_size = max<size_t>(train_size, static_cast<size_t>(ksub_) * 40);
        }
        train_size = min(train_size, base.n);
        train_size = max(train_size, static_cast<size_t>(nlist_));
        train_size = max(train_size, static_cast<size_t>(ksub_));

        mt19937 rng(1234);
        vector<int> sample_ids(base.n);
        iota(sample_ids.begin(), sample_ids.end(), 0);
        shuffle(sample_ids.begin(), sample_ids.end(), rng);
        sample_ids.resize(train_size);

        train_coarse_quantizer(base, sample_ids, coarse_iterations, rng);

        vector<int> coarse_assignments(train_size);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long i = 0; i < static_cast<long long>(train_size); ++i) {
            coarse_assignments[static_cast<size_t>(i)] =
                nearest_centroid(base.row(static_cast<size_t>(sample_ids[static_cast<size_t>(i)])));
        }

        train_residual_pq(base, sample_ids, coarse_assignments, pq_iterations, rng);
    }

    void add(const FloatMatrix &base) {
        if (base.d != d_) {
            throw invalid_argument("Base data dimension mismatch");
        }

        inverted_lists_.assign(static_cast<size_t>(nlist_), {});

        vector<int> assignments(base.n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long i = 0; i < static_cast<long long>(base.n); ++i) {
            assignments[static_cast<size_t>(i)] = nearest_centroid(base.row(static_cast<size_t>(i)));
        }

        vector<int> counts(static_cast<size_t>(nlist_), 0);
        for (int cid : assignments) {
            ++counts[static_cast<size_t>(cid)];
        }
        for (int c = 0; c < nlist_; ++c) {
            inverted_lists_[static_cast<size_t>(c)].reserve(static_cast<size_t>(counts[c]));
        }

        for (size_t i = 0; i < base.n; ++i) {
            const int cid = assignments[i];
            Entry entry;
            entry.id = static_cast<int>(i);
            entry.code = encode_residual(base.row(i), cid);
            inverted_lists_[static_cast<size_t>(cid)].push_back(std::move(entry));
        }
    }

    vector<pair<float, int>> search_approx(const float *query, int top_candidates, int nprobe) const {
        if (top_candidates <= 0) {
            return {};
        }

        nprobe = min(nprobe, nlist_);
        if (nprobe <= 0) {
            return {};
        }

        vector<pair<float, int>> centroid_dist;
        centroid_dist.reserve(static_cast<size_t>(nlist_));
        for (int c = 0; c < nlist_; ++c) {
            centroid_dist.emplace_back(l2_distance_ptr(query, centroid(c), d_), c);
        }
        if (nprobe < nlist_) {
            nth_element(centroid_dist.begin(), centroid_dist.begin() + nprobe, centroid_dist.end());
        }
        centroid_dist.resize(static_cast<size_t>(nprobe));

        priority_queue<pair<float, int>> heap;
        vector<float> distance_table(static_cast<size_t>(m_) * static_cast<size_t>(ksub_));

        for (const auto &item : centroid_dist) {
            const int cid = item.second;
            build_distance_table(query, cid, distance_table);

            const vector<Entry> &list = inverted_lists_[static_cast<size_t>(cid)];
            for (const Entry &entry : list) {
                float approx_dist = 0.0f;
                for (int sub = 0; sub < m_; ++sub) {
                    const uint8_t code = entry.code[static_cast<size_t>(sub)];
                    approx_dist += distance_table[static_cast<size_t>(sub) * static_cast<size_t>(ksub_) +
                                                  static_cast<size_t>(code)];
                }

                if (static_cast<int>(heap.size()) < top_candidates) {
                    heap.emplace(approx_dist, entry.id);
                } else if (approx_dist < heap.top().first) {
                    heap.pop();
                    heap.emplace(approx_dist, entry.id);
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

    size_t sub_offset(int sub) const { return sub_offsets_[static_cast<size_t>(sub)]; }

    size_t sub_dimension(int sub) const {
        return sub_offsets_[static_cast<size_t>(sub + 1)] - sub_offsets_[static_cast<size_t>(sub)];
    }

    const float *codeword(int sub, int code) const {
        return pq_codebooks_[static_cast<size_t>(sub)].data() +
               static_cast<size_t>(code) * sub_dimension(sub);
    }

    int nearest_centroid(const float *x) const {
        int best_id = 0;
        float best_dist = l2_distance_ptr(x, centroid(0), d_);

        for (int c = 1; c < nlist_; ++c) {
            const float dist = l2_distance_ptr(x, centroid(c), d_);
            if (dist < best_dist) {
                best_dist = dist;
                best_id = c;
            }
        }
        return best_id;
    }

    void train_coarse_quantizer(const FloatMatrix &base, const vector<int> &sample_ids, int iterations,
                                mt19937 &rng) {
        const size_t train_size = sample_ids.size();

        for (int c = 0; c < nlist_; ++c) {
            const float *src = base.row(static_cast<size_t>(sample_ids[static_cast<size_t>(c)]));
            memcpy(centroids_.data() + static_cast<size_t>(c) * d_, src, d_ * sizeof(float));
        }

        uniform_int_distribution<size_t> sample_pick(0, train_size - 1);

        for (int iter = 0; iter < iterations; ++iter) {
            vector<float> sums(static_cast<size_t>(nlist_) * d_, 0.0f);
            vector<int> counts(static_cast<size_t>(nlist_), 0);

#ifdef _OPENMP
            const int thread_count = omp_get_max_threads();
            vector<vector<float>> local_sums(static_cast<size_t>(thread_count),
                                             vector<float>(static_cast<size_t>(nlist_) * d_, 0.0f));
            vector<vector<int>> local_counts(static_cast<size_t>(thread_count),
                                             vector<int>(static_cast<size_t>(nlist_), 0));

#pragma omp parallel for schedule(static)
            for (long long i = 0; i < static_cast<long long>(train_size); ++i) {
                const int tid = omp_get_thread_num();
                const float *x = base.row(static_cast<size_t>(sample_ids[static_cast<size_t>(i)]));
                const int cid = nearest_centroid(x);
                float *sum = local_sums[static_cast<size_t>(tid)].data() + static_cast<size_t>(cid) * d_;
                for (size_t j = 0; j < d_; ++j) {
                    sum[j] += x[j];
                }
                local_counts[static_cast<size_t>(tid)][static_cast<size_t>(cid)] += 1;
            }

            for (int t = 0; t < thread_count; ++t) {
                for (int c = 0; c < nlist_; ++c) {
                    counts[static_cast<size_t>(c)] +=
                        local_counts[static_cast<size_t>(t)][static_cast<size_t>(c)];
                    float *dst = sums.data() + static_cast<size_t>(c) * d_;
                    const float *src =
                        local_sums[static_cast<size_t>(t)].data() + static_cast<size_t>(c) * d_;
                    for (size_t j = 0; j < d_; ++j) {
                        dst[j] += src[j];
                    }
                }
            }
#else
            for (size_t i = 0; i < train_size; ++i) {
                const float *x = base.row(static_cast<size_t>(sample_ids[i]));
                const int cid = nearest_centroid(x);
                float *sum = sums.data() + static_cast<size_t>(cid) * d_;
                for (size_t j = 0; j < d_; ++j) {
                    sum[j] += x[j];
                }
                counts[static_cast<size_t>(cid)] += 1;
            }
#endif

            for (int c = 0; c < nlist_; ++c) {
                float *dst = centroids_.data() + static_cast<size_t>(c) * d_;
                const int count = counts[static_cast<size_t>(c)];
                if (count == 0) {
                    const float *replacement = base.row(static_cast<size_t>(sample_ids[sample_pick(rng)]));
                    memcpy(dst, replacement, d_ * sizeof(float));
                    continue;
                }

                const float inv_count = 1.0f / static_cast<float>(count);
                const float *sum = sums.data() + static_cast<size_t>(c) * d_;
                for (size_t j = 0; j < d_; ++j) {
                    dst[j] = sum[j] * inv_count;
                }
            }
        }
    }

    void train_residual_pq(const FloatMatrix &base, const vector<int> &sample_ids,
                           const vector<int> &coarse_assignments, int iterations, mt19937 &rng) {
        const size_t train_size = sample_ids.size();

        for (int sub = 0; sub < m_; ++sub) {
            train_one_subquantizer(base, sample_ids, coarse_assignments, sub, iterations, rng);
        }
    }

    void train_one_subquantizer(const FloatMatrix &base, const vector<int> &sample_ids,
                                const vector<int> &coarse_assignments, int sub, int iterations,
                                mt19937 &rng) {
        const size_t train_size = sample_ids.size();
        const size_t offset = sub_offset(sub);
        const size_t sub_dim = sub_dimension(sub);
        vector<float> &codebook = pq_codebooks_[static_cast<size_t>(sub)];

        for (int k = 0; k < ksub_; ++k) {
            const size_t sid_pos = static_cast<size_t>(k) % train_size;
            const float *x = base.row(static_cast<size_t>(sample_ids[sid_pos]));
            const float *c = centroid(coarse_assignments[sid_pos]);
            float *dst = codebook.data() + static_cast<size_t>(k) * sub_dim;
            for (size_t j = 0; j < sub_dim; ++j) {
                dst[j] = x[offset + j] - c[offset + j];
            }
        }

        uniform_int_distribution<size_t> sample_pick(0, train_size - 1);

        for (int iter = 0; iter < iterations; ++iter) {
            vector<float> sums(static_cast<size_t>(ksub_) * sub_dim, 0.0f);
            vector<int> counts(static_cast<size_t>(ksub_), 0);

            for (size_t i = 0; i < train_size; ++i) {
                const float *x = base.row(static_cast<size_t>(sample_ids[i]));
                const float *c = centroid(coarse_assignments[i]);
                const int code = nearest_codeword_for_residual_subvector(x, c, sub);

                float *sum = sums.data() + static_cast<size_t>(code) * sub_dim;
                for (size_t j = 0; j < sub_dim; ++j) {
                    sum[j] += x[offset + j] - c[offset + j];
                }
                counts[static_cast<size_t>(code)] += 1;
            }

            for (int k = 0; k < ksub_; ++k) {
                float *dst = codebook.data() + static_cast<size_t>(k) * sub_dim;
                const int count = counts[static_cast<size_t>(k)];

                if (count == 0) {
                    const size_t sid_pos = sample_pick(rng);
                    const float *x = base.row(static_cast<size_t>(sample_ids[sid_pos]));
                    const float *c = centroid(coarse_assignments[sid_pos]);
                    for (size_t j = 0; j < sub_dim; ++j) {
                        dst[j] = x[offset + j] - c[offset + j];
                    }
                    continue;
                }

                const float inv_count = 1.0f / static_cast<float>(count);
                const float *sum = sums.data() + static_cast<size_t>(k) * sub_dim;
                for (size_t j = 0; j < sub_dim; ++j) {
                    dst[j] = sum[j] * inv_count;
                }
            }
        }
    }

    int nearest_codeword_for_residual_subvector(const float *x, const float *coarse_centroid,
                                                int sub) const {
        const size_t offset = sub_offset(sub);
        const size_t sub_dim = sub_dimension(sub);
        const vector<float> &codebook = pq_codebooks_[static_cast<size_t>(sub)];

        int best_code = 0;
        float best_dist = numeric_limits<float>::max();

        for (int k = 0; k < ksub_; ++k) {
            const float *cw = codebook.data() + static_cast<size_t>(k) * sub_dim;
            float dist = 0.0f;
            for (size_t j = 0; j < sub_dim; ++j) {
                const float residual = x[offset + j] - coarse_centroid[offset + j];
                const float diff = residual - cw[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_code = k;
            }
        }
        return best_code;
    }

    vector<uint8_t> encode_residual(const float *x, int cid) const {
        const float *c = centroid(cid);
        vector<uint8_t> code(static_cast<size_t>(m_));

        for (int sub = 0; sub < m_; ++sub) {
            const int best_code = nearest_codeword_for_residual_subvector(x, c, sub);
            code[static_cast<size_t>(sub)] = static_cast<uint8_t>(best_code);
        }
        return code;
    }

    void build_distance_table(const float *query, int cid, vector<float> &distance_table) const {
        const float *c = centroid(cid);

        for (int sub = 0; sub < m_; ++sub) {
            const size_t offset = sub_offset(sub);
            const size_t sub_dim = sub_dimension(sub);
            float *table = distance_table.data() + static_cast<size_t>(sub) * static_cast<size_t>(ksub_);

            for (int k = 0; k < ksub_; ++k) {
                const float *cw = codeword(sub, k);
                float dist = 0.0f;
                for (size_t j = 0; j < sub_dim; ++j) {
                    const float query_residual = query[offset + j] - c[offset + j];
                    const float diff = query_residual - cw[j];
                    dist += diff * diff;
                }
                table[static_cast<size_t>(k)] = dist;
            }
        }
    }

    size_t d_;
    int nlist_;
    int m_;
    int nbits_;
    int ksub_;
    vector<size_t> sub_offsets_;
    vector<float> centroids_;
    vector<vector<float>> pq_codebooks_;
    vector<vector<Entry>> inverted_lists_;
};

int main() {
    string db_file = "data/sift/sift_base.fvecs";
    string query_file = "data/sift/sift_query.fvecs";
    string gt_file = "data/sift/sift_groundtruth.ivecs";

    const auto database = read_fvecs_flat(db_file);
    const auto queries = read_fvecs_flat(query_file);
    const auto groundtruth = read_ivecs(gt_file);

    const size_t d = database.d;
    const size_t nb = database.n;
    const size_t nq = queries.n;

    if (queries.d != d) {
        throw runtime_error("Query dimension mismatch");
    }
    if (groundtruth.size() < nq) {
        throw runtime_error("Groundtruth size is smaller than query size");
    }

    const int nlist = 1000;
    const int nprobe = 30;
    const int top_candidates = 100;
    const int topk = 10;

    const int M = 16;
    const int nbits = 8;

    cout << "Database vectors: " << nb << ", dim: " << d << endl;
    cout << "Query vectors:    " << nq << endl;
    cout << "IVFPQ params:     nlist=" << nlist << ", nprobe=" << nprobe << ", M=" << M
         << ", nbits=" << nbits << ", top_candidates=" << top_candidates << ", topk=" << topk << endl;

    cout << "\nCreating self-implemented IVFPQ index..." << endl;
    IVFPQIndex index(d, nlist, M, nbits);

    cout << "Training IVFPQ index..." << endl;
    const auto train_start = high_resolution_clock::now();
    index.train(database);
    const auto train_end = high_resolution_clock::now();
    cout << "Training time: " << fixed << setprecision(2)
         << duration_cast<milliseconds>(train_end - train_start).count() / 1000.0 << " s" << endl;

    cout << "Encoding and adding vectors to IVFPQ inverted lists..." << endl;
    const auto add_start = high_resolution_clock::now();
    index.add(database);
    const auto add_end = high_resolution_clock::now();
    cout << "Add time: " << fixed << setprecision(2)
         << duration_cast<milliseconds>(add_end - add_start).count() / 1000.0 << " s" << endl;

    vector<vector<int>> final_results(nq, vector<int>(static_cast<size_t>(topk), -1));

    double total_approx_time = 0.0;
    double total_rerank_time = 0.0;
    vector<double> per_query_time(nq, 0.0);

    cout << "\nStarting IVFPQ retrieval with exact reranking..." << endl;
    for (size_t i = 0; i < nq; ++i) {
        const float *query_ptr = queries.row(i);

        const auto approx_start = high_resolution_clock::now();
        const vector<pair<float, int>> candidates = index.search_approx(query_ptr, top_candidates, nprobe);
        const auto approx_end = high_resolution_clock::now();
        const double approx_duration =
            duration_cast<microseconds>(approx_end - approx_start).count() / 1000.0;

        const auto rerank_start = high_resolution_clock::now();
        vector<pair<float, int>> exact_dist;
        exact_dist.reserve(candidates.size());
        unordered_set<int> seen;
        seen.reserve(candidates.size() * 2 + 1);

        for (const auto &candidate : candidates) {
            const int idx = candidate.second;
            if (idx < 0 || idx >= static_cast<int>(nb)) {
                continue;
            }
            if (!seen.insert(idx).second) {
                continue;
            }

            const float dist = l2_distance_ptr(query_ptr, database.row(static_cast<size_t>(idx)), d);
            exact_dist.emplace_back(dist, idx);
        }

        sort(exact_dist.begin(), exact_dist.end());
        const int take = min(topk, static_cast<int>(exact_dist.size()));
        for (int j = 0; j < take; ++j) {
            final_results[i][static_cast<size_t>(j)] = exact_dist[static_cast<size_t>(j)].second;
        }

        const auto rerank_end = high_resolution_clock::now();
        const double rerank_duration =
            duration_cast<microseconds>(rerank_end - rerank_start).count() / 1000.0;

        total_approx_time += approx_duration;
        total_rerank_time += rerank_duration;
        per_query_time[i] = approx_duration + rerank_duration;
    }

    const double avg_approx_time = total_approx_time / static_cast<double>(nq);
    const double avg_rerank_time = total_rerank_time / static_cast<double>(nq);
    const double avg_total_time = (total_approx_time + total_rerank_time) / static_cast<double>(nq);
    const double min_time = *min_element(per_query_time.begin(), per_query_time.end());
    const double max_time = *max_element(per_query_time.begin(), per_query_time.end());

    cout << "\n=== Time statistics (top" << topk << ") ===" << endl;
    cout << "Approximate search average time: " << fixed << setprecision(4) << avg_approx_time << " ms"
         << endl;
    cout << "Exact rerank average time:       " << fixed << setprecision(4) << avg_rerank_time << " ms"
         << endl;
    cout << "Total average time:              " << fixed << setprecision(4) << avg_total_time << " ms"
         << endl;
    cout << "Min total time:                  " << fixed << setprecision(4) << min_time << " ms" << endl;
    cout << "Max total time:                  " << fixed << setprecision(4) << max_time << " ms" << endl;

    cout << "\n=== Recall result ===" << endl;
    float total_recall = 0.0f;
    for (size_t i = 0; i < nq; ++i) {
        total_recall += compute_recall(groundtruth[i], final_results[i], topk);
    }
    cout << "Recall@" << topk << " = " << fixed << setprecision(4) << total_recall / static_cast<float>(nq)
         << endl;

    return 0;
}
