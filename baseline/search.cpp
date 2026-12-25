#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "../hnswlib-master/hnswlib/hnswlib.h"
#include "sweep_utils.h"

using namespace std;
using namespace chrono;

struct FvecsData {
    vector<float> data;
    size_t n = 0;
    size_t d = 0;

    const float *row(size_t i) const { return data.data() + i * d; }
};

struct SearchOptions {
    string dataset = "sift";
    string index_file = "indexes/hnsw/sift_M16_efc200.bin";
    string query_file = "data/sift/sift_query.fvecs";
    string gt_file = "data/sift/sift_groundtruth.ivecs";
    string ef_search_csv = "10,20,40,80,100,150,200,300";
    size_t nbase = 0;
    size_t dim = 0;
    size_t query_offset = 0;
    size_t max_queries = 0;
    size_t warmup_queries = 0;
    size_t num_threads = thread::hardware_concurrency();
    int topk = 10;
    int M = 16;
    int ef_construction = 200;
    double target_recall10 = 0.0;
    bool stop_after_target = false;
    bool section_7_2 = false;
    bool profile_vector_reads = false;
};

#if defined(__aarch64__)
class NeonL2Space : public hnswlib::SpaceInterface<float> {
  public:
    explicit NeonL2Space(size_t dim) : dim_(dim) {}

    size_t get_data_size() override { return dim_ * sizeof(float); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return squared_distance; }
    void *get_dist_func_param() override { return &dim_; }

  private:
    static float squared_distance(const void *lhs, const void *rhs, const void *dim_param) {
        const auto *a = static_cast<const float *>(lhs);
        const auto *b = static_cast<const float *>(rhs);
        const size_t dim = *static_cast<const size_t *>(dim_param);
        float32x4_t sum0 = vdupq_n_f32(0.0f);
        float32x4_t sum1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 8 <= dim; i += 8) {
            const float32x4_t delta0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
            const float32x4_t delta1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
            sum0 = vfmaq_f32(sum0, delta0, delta0);
            sum1 = vfmaq_f32(sum1, delta1, delta1);
        }
        float result = vaddvq_f32(vaddq_f32(sum0, sum1));
        for (; i < dim; ++i) {
            const float delta = a[i] - b[i];
            result += delta * delta;
        }
        return result;
    }

    size_t dim_;
};
#endif

int64_t read_proc_counter(const char *filename, const string &field) {
    ifstream input(filename);
    string key;
    while (input >> key) {
        if (key == field) {
            int64_t value;
            if (input >> value)
                return value;
            return -1;
        }
        string rest;
        getline(input, rest);
    }
    return -1;
}

bool reset_process_rss_peak() {
    ofstream reset("/proc/self/clear_refs");
    reset << "5\n";
    reset.close();
    return !reset.fail();
}

struct VectorReadProfile {
    hnswlib::DISTFUNC<float> distance;
    const void *distance_param;
    mutable uint64_t distance_calls = 0;

    static float count_distance(const void *lhs, const void *rhs, const void *param) {
        const auto &profile = *static_cast<const VectorReadProfile *>(param);
        ++profile.distance_calls;
        return profile.distance(lhs, rhs, profile.distance_param);
    }
};

uint64_t profile_vector_reads(hnswlib::HierarchicalNSW<float> &index, const FvecsData &queries,
                              size_t topk) {
    VectorReadProfile profile{index.fstdistfunc_, index.dist_func_param_};
    void *original_param = index.dist_func_param_;
    index.fstdistfunc_ = VectorReadProfile::count_distance;
    index.dist_func_param_ = &profile;
    for (size_t row = 0; row < queries.n; ++row) {
        index.searchKnn(queries.row(row), topk);
    }
    index.fstdistfunc_ = profile.distance;
    index.dist_func_param_ = original_param;
    return profile.distance_calls * queries.d * sizeof(float);
}

template <class Function> void parallel_for(size_t start, size_t end, size_t num_threads, Function fn) {
    if (num_threads <= 1 || end <= start + 1) {
        for (size_t id = start; id < end; ++id) {
            fn(id, 0);
        }
        return;
    }

    vector<thread> threads;
    atomic<size_t> current(start);
    exception_ptr last_exception = nullptr;
    mutex exception_mutex;

    for (size_t thread_id = 0; thread_id < num_threads; ++thread_id) {
        threads.emplace_back([&, thread_id] {
            while (true) {
                const size_t id = current.fetch_add(1);
                if (id >= end) {
                    break;
                }
                try {
                    fn(id, thread_id);
                } catch (...) {
                    lock_guard<mutex> lock(exception_mutex);
                    last_exception = current_exception();
                    current = end;
                    break;
                }
            }
        });
    }

    for (thread &worker : threads) {
        worker.join();
    }
    if (last_exception) {
        rethrow_exception(last_exception);
    }
}

FvecsData read_fvecs_flat(const string &filename, size_t limit = 0, size_t offset = 0) {
    ifstream input(filename, ios::binary);
    if (!input) {
        throw runtime_error("Cannot open file: " + filename);
    }

    FvecsData matrix;
    size_t skipped = 0;
    while (limit == 0 || matrix.n < limit) {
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

        if (skipped < offset) {
            input.seekg(static_cast<streamoff>(matrix.d * sizeof(float)), ios::cur);
            if (!input)
                throw runtime_error("Cannot skip rows in: " + filename);
            ++skipped;
            continue;
        }

        const size_t old_size = matrix.data.size();
        matrix.data.resize(old_size + matrix.d);
        input.read(reinterpret_cast<char *>(matrix.data.data() + old_size),
                   static_cast<streamsize>(matrix.d * sizeof(float)));
        if (!input) {
            throw runtime_error("Truncated fvecs file: " + filename);
        }
        ++matrix.n;
    }
    if (skipped < offset)
        throw runtime_error("Query offset extends beyond: " + filename);
    return matrix;
}

vector<vector<int>> read_ivecs(const string &filename, size_t limit = 0, size_t offset = 0) {
    ifstream input(filename, ios::binary);
    if (!input) {
        throw runtime_error("Cannot open file: " + filename);
    }

    vector<vector<int>> data;
    size_t skipped = 0;
    while (limit == 0 || data.size() < limit) {
        int dim = 0;
        input.read(reinterpret_cast<char *>(&dim), sizeof(int));
        if (!input) {
            break;
        }
        if (dim <= 0) {
            throw runtime_error("Invalid vector dimension in: " + filename);
        }

        if (skipped < offset) {
            input.seekg(static_cast<streamoff>(dim) * sizeof(int), ios::cur);
            if (!input)
                throw runtime_error("Cannot skip rows in: " + filename);
            ++skipped;
            continue;
        }

        vector<int> vec(static_cast<size_t>(dim));
        input.read(reinterpret_cast<char *>(vec.data()), static_cast<streamsize>(dim * sizeof(int)));
        if (!input) {
            throw runtime_error("Truncated ivecs file: " + filename);
        }
        data.push_back(std::move(vec));
    }
    if (skipped < offset)
        throw runtime_error("Ground truth offset extends beyond: " + filename);
    return data;
}

string need_value(int &i, int argc, char **argv, const string &name) {
    if (i + 1 >= argc) {
        throw invalid_argument("missing value for " + name);
    }
    ++i;
    return argv[i];
}

SearchOptions parse_args(int argc, char **argv) {
    SearchOptions options;
    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            cerr << "Usage: " << argv[0] << " [options]\n"
                 << "  --dataset NAME\n"
                 << "  --index PATH\n"
                 << "  --query PATH\n"
                 << "  --groundtruth PATH\n"
                 << "  --ef-search-list CSV\n"
                 << "  --nbase N\n"
                 << "  --dim N\n"
                 << "  --query-offset N      skip N matched query/ground-truth rows\n"
                 << "  --max-queries N\n"
                 << "  --warmup-queries N    use N rows from the skipped prefix\n"
                 << "  --section-7-2         report response latency and query-window counters\n"
                 << "  --profile-vector-reads  count distance payload reads in an untimed pass\n"
                 << "  --threads N\n"
                 << "  --topk N\n"
                 << "  --M N\n"
                 << "  --ef-construction N\n"
                 << "  --target-recall10 X\n"
                 << "  --stop-after-target\n";
            exit(0);
        } else if (arg == "--dataset") {
            options.dataset = need_value(i, argc, argv, arg);
        } else if (arg == "--index") {
            options.index_file = need_value(i, argc, argv, arg);
        } else if (arg == "--query") {
            options.query_file = need_value(i, argc, argv, arg);
        } else if (arg == "--groundtruth") {
            options.gt_file = need_value(i, argc, argv, arg);
        } else if (arg == "--ef-search-list") {
            options.ef_search_csv = need_value(i, argc, argv, arg);
        } else if (arg == "--nbase") {
            options.nbase = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else if (arg == "--dim") {
            options.dim = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else if (arg == "--query-offset") {
            options.query_offset = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else if (arg == "--max-queries") {
            options.max_queries = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else if (arg == "--warmup-queries") {
            options.warmup_queries = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else if (arg == "--section-7-2") {
            options.section_7_2 = true;
        } else if (arg == "--profile-vector-reads") {
            options.profile_vector_reads = true;
        } else if (arg == "--threads") {
            options.num_threads = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else if (arg == "--topk") {
            options.topk = stoi(need_value(i, argc, argv, arg));
        } else if (arg == "--M") {
            options.M = stoi(need_value(i, argc, argv, arg));
        } else if (arg == "--ef-construction") {
            options.ef_construction = stoi(need_value(i, argc, argv, arg));
        } else if (arg == "--target-recall10") {
            options.target_recall10 = stod(need_value(i, argc, argv, arg));
        } else if (arg == "--stop-after-target") {
            options.stop_after_target = true;
        } else {
            throw invalid_argument("unknown option: " + arg);
        }
    }
    if (options.topk <= 0) {
        throw invalid_argument("topk must be positive");
    }
    if (options.num_threads == 0) {
        options.num_threads = 1;
    }
    if (options.warmup_queries > options.query_offset) {
        throw invalid_argument("warmup must fit within the skipped calibration prefix");
    }
    if (options.profile_vector_reads && !options.section_7_2) {
        throw invalid_argument("--profile-vector-reads requires --section-7-2");
    }
    return options;
}

int main(int argc, char **argv) {
    try {
        SearchOptions options = parse_args(argc, argv);
        vector<int> ef_values = parse_nprobe_list(options.ef_search_csv);

        cerr << "Loading queries: " << options.query_file << '\n';
        FvecsData queries = read_fvecs_flat(options.query_file, options.max_queries, options.query_offset);
        if (queries.n == 0)
            throw runtime_error("No queries selected");
        if (options.section_7_2 && options.max_queries && queries.n != options.max_queries) {
            throw runtime_error("Fewer evaluation queries than requested");
        }
        vector<vector<int>> groundtruth = read_ivecs(options.gt_file, queries.n, options.query_offset);
        FvecsData warmup;
        if (options.warmup_queries != 0)
            warmup = read_fvecs_flat(options.query_file, options.warmup_queries);
        if (warmup.n != options.warmup_queries) {
            throw runtime_error("Fewer calibration queries than requested");
        }

        if (groundtruth.size() < queries.n) {
            throw runtime_error("groundtruth size is smaller than query size");
        }
        if (options.section_7_2 &&
            (options.topk < 10 || any_of(groundtruth.begin(), groundtruth.end(),
                                         [](const vector<int> &row) { return row.size() < 10; }))) {
            throw runtime_error(
                "Section 7.2 requires predictions and ground truth with at least 10 IDs per query");
        }
        if (options.dim == 0) {
            options.dim = queries.d;
        }
        if (queries.d != options.dim) {
            throw runtime_error("query dimension does not match --dim");
        }

        cerr << "Loading HNSW index: " << options.index_file << '\n';
#if defined(__aarch64__)
        NeonL2Space space(options.dim);
        const char *distance_kernel = "aarch64_neon_f32";
#else
        hnswlib::L2Space space(static_cast<int>(options.dim));
        const char *distance_kernel = "hnswlib_l2";
#endif
        hnswlib::HierarchicalNSW<float> index(&space, options.index_file);
        if (options.nbase == 0) {
            options.nbase = index.getCurrentElementCount();
        }
        if (index.label_offset_ != index.offsetData_ + space.get_data_size()) {
            throw runtime_error("index vector size does not match query dimension");
        }
        if (options.section_7_2) {
            options.nbase = index.getCurrentElementCount();
            options.M = static_cast<int>(index.M_);
            options.ef_construction = static_cast<int>(index.ef_construction_);
        }

        cout << "method,dataset,nbase,nquery,dim,M,ef_construction,ef_search,topk,"
             << "recall_at_1,recall_at_10,avg_latency_ms,min_latency_ms,max_latency_ms,qps";
        streamoff index_bytes = 0;
        if (options.section_7_2) {
            ifstream serialized(options.index_file, ios::binary | ios::ate);
            index_bytes = serialized.tellg();
            cout
                << ",query_offset,warmup_queries,threads,distance_kernel,total_query_window_ms,index_bytes,"
                << "query_peak_rss_kib,storage_read_bytes,storage_read_bytes_per_query";
        }
        if (options.profile_vector_reads)
            cout << ",logical_vector_read_bytes_per_query";
        cout << '\n';

        for (int ef_search : ef_values) {
            index.setEf(static_cast<size_t>(ef_search));

            vector<vector<hnswlib::labeltype>> final_results(
                queries.n, vector<hnswlib::labeltype>(static_cast<size_t>(options.topk),
                                                      static_cast<hnswlib::labeltype>(-1)));
            vector<double> per_query_time(queries.n, 0.0);

            for (size_t row = 0; row < warmup.n; ++row) {
                index.searchKnn(warmup.row(row), static_cast<size_t>(options.topk));
            }
            const bool measure_peak = options.section_7_2 && reset_process_rss_peak();
            const int64_t read_before =
                options.section_7_2 ? read_proc_counter("/proc/self/io", "read_bytes:") : -1;
            const auto sweep_start = steady_clock::now();
            parallel_for(0, queries.n, options.num_threads, [&](size_t row, size_t) {
                const auto query_start = steady_clock::now();
                priority_queue<pair<float, hnswlib::labeltype>> result =
                    index.searchKnn(queries.row(row), static_cast<size_t>(options.topk));
                const auto search_end = steady_clock::now();

                size_t rank = result.size();
                while (!result.empty()) {
                    final_results[row][--rank] = result.top().second;
                    result.pop();
                }
                const auto query_end = options.section_7_2 ? steady_clock::now() : search_end;
                per_query_time[row] = duration<double, milli>(query_end - query_start).count();
            });
            const auto sweep_end = steady_clock::now();
            const int64_t read_after =
                options.section_7_2 ? read_proc_counter("/proc/self/io", "read_bytes:") : -1;
            const int64_t peak_rss = measure_peak ? read_proc_counter("/proc/self/status", "VmHWM:") : -1;
            const uint64_t vector_read_bytes =
                options.profile_vector_reads
                    ? profile_vector_reads(index, queries, static_cast<size_t>(options.topk))
                    : 0;

            double recall1 = 0.0;
            double recall10 = 0.0;
            for (size_t i = 0; i < queries.n; ++i) {
                recall1 += recall_at_k(groundtruth[i], final_results[i], 1);
                recall10 += recall_at_k(groundtruth[i], final_results[i], 10);
            }

            const double total_wall_ms = duration<double, milli>(sweep_end - sweep_start).count();
            double avg_latency_ms = total_wall_ms / static_cast<double>(queries.n);
            if (options.section_7_2) {
                double total_response_ms = 0.0;
                for (double latency : per_query_time)
                    total_response_ms += latency;
                avg_latency_ms = total_response_ms / static_cast<double>(queries.n);
            }
            const double min_latency_ms = *min_element(per_query_time.begin(), per_query_time.end());
            const double max_latency_ms = *max_element(per_query_time.begin(), per_query_time.end());
            const double qps = queries.n / (total_wall_ms / 1000.0);
            const double recall1_avg = recall1 / static_cast<double>(queries.n);
            const double recall10_avg = recall10 / static_cast<double>(queries.n);

            cout << "HNSW," << options.dataset << ',' << options.nbase << ',' << queries.n << ','
                 << options.dim << ',' << options.M << ',' << options.ef_construction << ',' << ef_search
                 << ',' << options.topk << ',' << fixed << setprecision(6) << recall1_avg << ','
                 << recall10_avg << ',' << avg_latency_ms << ',' << min_latency_ms << ',' << max_latency_ms
                 << ',' << qps;
            if (options.section_7_2) {
                cout << ',' << options.query_offset << ',' << warmup.n << ',' << options.num_threads << ','
                     << distance_kernel << ',' << total_wall_ms << ',';
                if (index_bytes >= 0)
                    cout << index_bytes;
                cout << ',';
                if (peak_rss >= 0)
                    cout << peak_rss;
                cout << ',';
                if (read_before >= 0 && read_after >= read_before) {
                    const auto read_bytes = read_after - read_before;
                    cout << read_bytes << ',' << static_cast<double>(read_bytes) / queries.n;
                } else {
                    cout << ',';
                }
            }
            if (options.profile_vector_reads)
                cout << ',' << static_cast<double>(vector_read_bytes) / queries.n;
            cout << '\n';
            if (options.stop_after_target && options.target_recall10 > 0.0 &&
                recall10_avg >= options.target_recall10) {
                break;
            }
        }
    } catch (const exception &e) {
        cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
