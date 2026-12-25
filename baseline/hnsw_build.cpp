#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../hnswlib-master/hnswlib/hnswlib.h"

using namespace std;
using namespace chrono;

struct FvecsData {
    vector<float> data;
    size_t n = 0;
    size_t d = 0;

    const float *row(size_t i) const { return data.data() + i * d; }
};

struct BuildOptions {
    string dataset = "sift";
    string base_file = "data/sift/sift_base.fvecs";
    string index_file = "indexes/hnsw/sift_M16_efc200.bin";
    int M = 16;
    int ef_construction = 200;
    size_t max_base = 0;
    size_t num_threads = thread::hardware_concurrency();
};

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

FvecsData read_fvecs_flat(const string &filename, size_t limit = 0) {
    ifstream input(filename, ios::binary);
    if (!input) {
        throw runtime_error("Cannot open file: " + filename);
    }

    FvecsData matrix;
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

        const size_t old_size = matrix.data.size();
        matrix.data.resize(old_size + matrix.d);
        input.read(reinterpret_cast<char *>(matrix.data.data() + old_size),
                   static_cast<streamsize>(matrix.d * sizeof(float)));
        if (!input) {
            throw runtime_error("Truncated fvecs file: " + filename);
        }
        ++matrix.n;
    }
    return matrix;
}

string need_value(int &i, int argc, char **argv, const string &name) {
    if (i + 1 >= argc) {
        throw invalid_argument("missing value for " + name);
    }
    ++i;
    return argv[i];
}

BuildOptions parse_args(int argc, char **argv) {
    BuildOptions options;
    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            cerr << "Usage: " << argv[0] << " [options]\n"
                 << "  --dataset NAME\n"
                 << "  --base PATH\n"
                 << "  --index PATH\n"
                 << "  --M N\n"
                 << "  --ef-construction N\n"
                 << "  --max-base N\n"
                 << "  --threads N\n";
            exit(0);
        } else if (arg == "--dataset") {
            options.dataset = need_value(i, argc, argv, arg);
        } else if (arg == "--base") {
            options.base_file = need_value(i, argc, argv, arg);
        } else if (arg == "--index") {
            options.index_file = need_value(i, argc, argv, arg);
        } else if (arg == "--M") {
            options.M = stoi(need_value(i, argc, argv, arg));
        } else if (arg == "--ef-construction") {
            options.ef_construction = stoi(need_value(i, argc, argv, arg));
        } else if (arg == "--max-base") {
            options.max_base = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else if (arg == "--threads") {
            options.num_threads = static_cast<size_t>(stoull(need_value(i, argc, argv, arg)));
        } else {
            throw invalid_argument("unknown option: " + arg);
        }
    }
    if (options.M <= 0 || options.ef_construction <= 0) {
        throw invalid_argument("M and ef_construction must be positive");
    }
    if (options.num_threads == 0) {
        options.num_threads = 1;
    }
    return options;
}

int main(int argc, char **argv) {
    try {
        const BuildOptions options = parse_args(argc, argv);

        cerr << "Loading base vectors: " << options.base_file << '\n';
        FvecsData base = read_fvecs_flat(options.base_file, options.max_base);
        cerr << "Loaded dataset=" << options.dataset << " nbase=" << base.n << " dim=" << base.d
             << " M=" << options.M << " ef_construction=" << options.ef_construction
             << " threads=" << options.num_threads << '\n';

        hnswlib::L2Space space(static_cast<int>(base.d));
        hnswlib::HierarchicalNSW<float> index(&space, base.n, static_cast<size_t>(options.M),
                                              static_cast<size_t>(options.ef_construction));

        const auto build_start = high_resolution_clock::now();
        parallel_for(0, base.n, options.num_threads,
                     [&](size_t row, size_t) { index.addPoint(const_cast<float *>(base.row(row)), row); });
        const auto build_end = high_resolution_clock::now();
        const double build_s = duration_cast<milliseconds>(build_end - build_start).count() / 1000.0;

        cerr << "Saving HNSW index: " << options.index_file << '\n';
        index.saveIndex(options.index_file);

        cout << "method,dataset,nbase,dim,M,ef_construction,build_s,index_path\n";
        cout << "HNSW," << options.dataset << ',' << base.n << ',' << base.d << ',' << options.M << ','
             << options.ef_construction << ',' << fixed << build_s << ',' << options.index_file << '\n';
    } catch (const exception &e) {
        cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
