#include <iostream>
#include <vector>
#include <fstream>
#include <cstring>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <random>
#include <numeric>
#include <queue>
#include <limits>
#include <stdexcept>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace chrono;

using idx_t = int64_t;

struct FvecsData {
    size_t n = 0;
    size_t d = 0;
    vector<float> data;
};

FvecsData read_fvecs_flat(const string &filename) {
    ifstream input(filename, ios::binary);
    if (!input) {
        throw runtime_error("Cannot open file: " + filename);
    }

    FvecsData result;

    while (true) {
        int dim = 0;
        input.read(reinterpret_cast<char *>(&dim), sizeof(int));
        if (!input)
            break;

        if (dim <= 0) {
            throw runtime_error("Invalid dimension in file: " + filename);
        }

        if (result.n == 0) {
            result.d = static_cast<size_t>(dim);
        } else if (result.d != static_cast<size_t>(dim)) {
            throw runtime_error("Inconsistent dimension in file: " + filename);
        }

        size_t old_size = result.data.size();
        result.data.resize(old_size + result.d);

        input.read(reinterpret_cast<char *>(result.data.data() + old_size),
                   static_cast<streamsize>(result.d * sizeof(float)));

        if (!input) {
            throw runtime_error("Broken fvecs file: " + filename);
        }

        result.n++;
    }

    return result;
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
        if (!input)
            break;

        if (dim <= 0) {
            throw runtime_error("Invalid dimension in file: " + filename);
        }

        vector<int> vec(dim);
        input.read(reinterpret_cast<char *>(vec.data()), static_cast<streamsize>(dim * sizeof(int)));

        if (!input) {
            throw runtime_error("Broken ivecs file: " + filename);
        }

        data.push_back(std::move(vec));
    }

    return data;
}

inline float l2_sqr(const float *a, const float *b, size_t d) {
    float sum = 0.0f;
    for (size_t i = 0; i < d; i++) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

class IVFIndexFlat {
  public:
    IVFIndexFlat(size_t dim, int list_count)
        : d(dim), nlist(list_count), nprobe(1), centroids(static_cast<size_t>(list_count) * dim) {
        if (d == 0) {
            throw invalid_argument("Dimension must be positive");
        }
        if (nlist <= 0) {
            throw invalid_argument("nlist must be positive");
        }

        list_ids.resize(nlist);
        list_vecs.resize(nlist);
    }

    void train(size_t n, const float *x, int iterations = 20, size_t max_train_points = 100000,
               bool verbose = true) {
        if (n < static_cast<size_t>(nlist)) {
            throw runtime_error("Training points must be >= nlist");
        }

        size_t ntrain = min(n, max_train_points);
        ntrain = max(ntrain, static_cast<size_t>(nlist));

        vector<size_t> train_ids(ntrain);

        if (ntrain == n) {
            iota(train_ids.begin(), train_ids.end(), 0);
        } else {
            for (size_t i = 0; i < ntrain; i++) {
                train_ids[i] = i * n / ntrain;
            }
        }

        mt19937 rng(12345);
        shuffle(train_ids.begin(), train_ids.end(), rng);

        for (int c = 0; c < nlist; c++) {
            const float *src = x + train_ids[static_cast<size_t>(c)] * d;
            float *dst = centroids.data() + static_cast<size_t>(c) * d;
            memcpy(dst, src, d * sizeof(float));
        }

        vector<int> assign(ntrain, 0);

        for (int iter = 0; iter < iterations; iter++) {
            vector<float> sums(static_cast<size_t>(nlist) * d, 0.0f);
            vector<size_t> counts(nlist, 0);

#ifdef _OPENMP
#pragma omp parallel
            {
                vector<float> local_sums(static_cast<size_t>(nlist) * d, 0.0f);
                vector<size_t> local_counts(nlist, 0);

#pragma omp for schedule(static)
                for (long long ii = 0; ii < static_cast<long long>(ntrain); ii++) {
                    size_t i = static_cast<size_t>(ii);
                    const float *vec = x + train_ids[i] * d;
                    int best = nearest_centroid(vec);
                    assign[i] = best;

                    float *sum_ptr = local_sums.data() + static_cast<size_t>(best) * d;
                    for (size_t j = 0; j < d; j++) {
                        sum_ptr[j] += vec[j];
                    }
                    local_counts[best]++;
                }

#pragma omp critical
                {
                    for (size_t i = 0; i < sums.size(); i++) {
                        sums[i] += local_sums[i];
                    }
                    for (int c = 0; c < nlist; c++) {
                        counts[c] += local_counts[c];
                    }
                }
            }
#else
            for (size_t i = 0; i < ntrain; i++) {
                const float *vec = x + train_ids[i] * d;
                int best = nearest_centroid(vec);
                assign[i] = best;

                float *sum_ptr = sums.data() + static_cast<size_t>(best) * d;
                for (size_t j = 0; j < d; j++) {
                    sum_ptr[j] += vec[j];
                }
                counts[best]++;
            }
#endif

            uniform_int_distribution<size_t> pick(0, ntrain - 1);

            for (int c = 0; c < nlist; c++) {
                float *centroid = centroids.data() + static_cast<size_t>(c) * d;

                if (counts[c] == 0) {
                    const float *src = x + train_ids[pick(rng)] * d;
                    memcpy(centroid, src, d * sizeof(float));
                    continue;
                }

                const float inv_count = 1.0f / static_cast<float>(counts[c]);
                const float *sum_ptr = sums.data() + static_cast<size_t>(c) * d;

                for (size_t j = 0; j < d; j++) {
                    centroid[j] = sum_ptr[j] * inv_count;
                }
            }

            if (verbose) {
                cout << "KMeans iteration " << (iter + 1) << "/" << iterations << " finished" << endl;
            }
        }

        trained = true;
    }

    void add(size_t n, const float *x) {
        if (!trained) {
            throw runtime_error("Index must be trained before add()");
        }

        for (int c = 0; c < nlist; c++) {
            list_ids[c].clear();
            list_vecs[c].clear();
        }

        vector<int> assign(n);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long ii = 0; ii < static_cast<long long>(n); ii++) {
            size_t i = static_cast<size_t>(ii);
            assign[i] = nearest_centroid(x + i * d);
        }

        vector<size_t> counts(nlist, 0);
        for (size_t i = 0; i < n; i++) {
            counts[assign[i]]++;
        }

        for (int c = 0; c < nlist; c++) {
            list_ids[c].reserve(counts[c]);
            list_vecs[c].reserve(counts[c] * d);
        }

        for (size_t i = 0; i < n; i++) {
            int c = assign[i];
            list_ids[c].push_back(static_cast<idx_t>(i));

            const float *vec = x + i * d;
            list_vecs[c].insert(list_vecs[c].end(), vec, vec + d);
        }

        ntotal = n;
    }

    void search(size_t nq, const float *queries, int topk, float *distances, idx_t *labels) const {
        if (!trained) {
            throw runtime_error("Index must be trained before search()");
        }
        if (topk <= 0) {
            throw invalid_argument("topk must be positive");
        }

        for (size_t qi = 0; qi < nq; qi++) {
            search_one(queries + qi * d, topk, distances + qi * static_cast<size_t>(topk),
                       labels + qi * static_cast<size_t>(topk));
        }
    }

    int nprobe;

  private:
    size_t d;
    int nlist;
    size_t ntotal = 0;
    bool trained = false;

    vector<float> centroids;
    vector<vector<idx_t>> list_ids;
    vector<vector<float>> list_vecs;

    int nearest_centroid(const float *vec) const {
        int best = 0;
        float best_dist = numeric_limits<float>::max();

        for (int c = 0; c < nlist; c++) {
            const float *centroid = centroids.data() + static_cast<size_t>(c) * d;
            float dist = l2_sqr(vec, centroid, d);

            if (dist < best_dist) {
                best_dist = dist;
                best = c;
            }
        }

        return best;
    }

    void search_one(const float *query, int topk, float *distances, idx_t *labels) const {
        const int probe = max(1, min(nprobe, nlist));

        vector<pair<float, int>> centroid_dists(nlist);
        for (int c = 0; c < nlist; c++) {
            const float *centroid = centroids.data() + static_cast<size_t>(c) * d;
            centroid_dists[c] = {l2_sqr(query, centroid, d), c};
        }

        if (probe < nlist) {
            nth_element(centroid_dists.begin(), centroid_dists.begin() + probe, centroid_dists.end());
        }

        sort(centroid_dists.begin(), centroid_dists.begin() + probe);

        priority_queue<pair<float, idx_t>> heap;

        for (int pi = 0; pi < probe; pi++) {
            int list_no = centroid_dists[pi].second;
            const vector<idx_t> &ids = list_ids[list_no];
            const vector<float> &vecs = list_vecs[list_no];

            for (size_t i = 0; i < ids.size(); i++) {
                const float *vec = vecs.data() + i * d;
                float dist = l2_sqr(query, vec, d);

                if (static_cast<int>(heap.size()) < topk) {
                    heap.push({dist, ids[i]});
                } else if (dist < heap.top().first) {
                    heap.pop();
                    heap.push({dist, ids[i]});
                }
            }
        }

        for (int i = 0; i < topk; i++) {
            distances[i] = numeric_limits<float>::infinity();
            labels[i] = -1;
        }

        for (int i = static_cast<int>(heap.size()) - 1; i >= 0; i--) {
            distances[i] = heap.top().first;
            labels[i] = heap.top().second;
            heap.pop();
        }
    }
};

float compute_recall(const vector<int> &gt, const vector<idx_t> &pred, int K) {
    int hit = 0;

    for (int i = 0; i < K && i < static_cast<int>(gt.size()); i++) {
        for (int j = 0; j < K && j < static_cast<int>(pred.size()); j++) {
            if (pred[j] == static_cast<idx_t>(gt[i])) {
                hit++;
                break;
            }
        }
    }

    return hit / static_cast<float>(K);
}

int main() {
    string db_file = "data/sift/sift_base.fvecs";
    string query_file = "data/sift/sift_query.fvecs";
    string gt_file = "data/sift/sift_groundtruth.ivecs";

    cout << "Loading data..." << endl;

    FvecsData database = read_fvecs_flat(db_file);
    FvecsData queries = read_fvecs_flat(query_file);
    vector<vector<int>> groundtruth = read_ivecs(gt_file);

    if (database.d != queries.d) {
        throw runtime_error("Database dimension and query dimension are different");
    }

    size_t d = database.d;
    size_t nb = database.n;
    size_t nq = queries.n;

    cout << "Database vectors: " << nb << endl;
    cout << "Query vectors: " << nq << endl;
    cout << "Dimension: " << d << endl;

    int nlist = 1000;
    int nprobe = 10;
    int kmeans_iters = 20;
    size_t max_train_points = 20000;

    cout << "Creating custom IVF-Flat index..." << endl;
    IVFIndexFlat index(d, nlist);

    cout << "Training custom IVF-Flat index..." << endl;
    index.train(nb, database.data.data(), kmeans_iters, max_train_points, true);

    cout << "Adding data to custom IVF-Flat index..." << endl;
    index.add(nb, database.data.data());

    index.nprobe = nprobe;

    const int topk = 10;
    vector<float> distances(nq * topk);
    vector<idx_t> labels(nq * topk);

    cout << "\nTesting single query time (top10)..." << endl;

    double total_time = 0.0;
    vector<double> per_query_time(nq);

    for (size_t i = 0; i < nq; i++) {
        const float *query_ptr = queries.data.data() + i * d;

        auto start = high_resolution_clock::now();

        index.search(1, query_ptr, topk, distances.data() + i * topk, labels.data() + i * topk);

        auto end = high_resolution_clock::now();

        double duration = duration_cast<microseconds>(end - start).count() / 1000.0;
        per_query_time[i] = duration;
        total_time += duration;
    }

    double avg_time = total_time / static_cast<double>(nq);
    double min_time = *min_element(per_query_time.begin(), per_query_time.end());
    double max_time = *max_element(per_query_time.begin(), per_query_time.end());

    cout << "\n=== Per-query timing (top10) ===" << endl;
    cout << "Mean time: " << fixed << setprecision(4) << avg_time << " ms" << endl;
    cout << "Minimum time: " << fixed << setprecision(4) << min_time << " ms" << endl;
    cout << "Maximum time: " << fixed << setprecision(4) << max_time << " ms" << endl;

    cout << "\n=== Recall ===" << endl;

    float total_recall = 0.0f;

    for (size_t i = 0; i < nq; i++) {
        vector<idx_t> pred(labels.begin() + i * topk, labels.begin() + i * topk + topk);

        total_recall += compute_recall(groundtruth[i], pred, topk);
    }

    cout << "Recall@10 = " << fixed << setprecision(4) << total_recall / static_cast<float>(nq) << endl;

    return 0;
}
