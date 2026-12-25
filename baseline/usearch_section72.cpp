#include <algorithm>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "usearch.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t top_k = 10;

std::size_t file_size(const char *path) {
    struct stat info {};
    if (stat(path, &info) != 0 || info.st_size <= 0) {
        throw std::runtime_error(std::string("could not determine size of ") + path);
    }
    return static_cast<std::size_t>(info.st_size);
}

class VecsFile {
  public:
    explicit VecsFile(const char *path) : bytes_(file_size(path)) {
        if (bytes_ < 8) {
            throw std::runtime_error("undersized vecs file");
        }
        int fd = open(path, O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error(std::string("could not open ") + path);
        }
        void *mapping = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED) {
            throw std::runtime_error(std::string("could not map ") + path);
        }
        data_ = static_cast<const unsigned char *>(mapping);
        std::uint32_t first_dimension;
        std::memcpy(&first_dimension, data_, sizeof(first_dimension));
        dimension = first_dimension;
        if (dimension == 0 || dimension > bytes_ / 4 || bytes_ % ((dimension + 1) * 4) != 0) {
            munmap(const_cast<unsigned char *>(data_), bytes_);
            throw std::runtime_error(std::string("invalid vecs layout in ") + path);
        }
        rows = bytes_ / ((dimension + 1) * 4);
    }

    ~VecsFile() { munmap(const_cast<unsigned char *>(data_), bytes_); }
    VecsFile(const VecsFile &) = delete;
    VecsFile &operator=(const VecsFile &) = delete;

    template <typename T> const T *row(std::size_t index) const {
        const unsigned char *record = data_ + index * (dimension + 1) * 4;
        std::uint32_t row_dimension;
        std::memcpy(&row_dimension, record, sizeof(row_dimension));
        if (row_dimension != dimension) {
            throw std::runtime_error("inconsistent dimensions in vecs row");
        }
        return reinterpret_cast<const T *>(record + 4);
    }

    std::size_t rows;
    std::size_t dimension;

  private:
    std::size_t bytes_;
    const unsigned char *data_;
};

void require_success(usearch_error_t error) {
    if (error) {
        throw std::runtime_error(error);
    }
}

class Index {
  public:
    explicit Index(usearch_init_options_t &options) {
        usearch_error_t error = nullptr;
        index = usearch_init(&options, &error);
        require_success(error);
        if (!index) {
            throw std::runtime_error("USearch initialization failed");
        }
    }
    ~Index() {
        usearch_error_t error = nullptr;
        usearch_free(index, &error);
    }
    Index(const Index &) = delete;
    Index &operator=(const Index &) = delete;
    usearch_index_t index;
};

std::size_t positive_int(const char *text) {
    std::size_t len = 0;
    if (*text < '0' || *text > '9') {
        throw std::invalid_argument("expected a positive integer");
    }
    const auto result = std::stoull(text, &len);
    if (!result || text[len] != '\0' || result > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("expected a positive integer");
    }
    return static_cast<std::size_t>(result);
}

std::string read_proc_counter(const char *filename, const std::string &field) {
    std::ifstream file(filename);
    std::string line;
    while (std::getline(file, line)) {
        if (line.compare(0, field.size(), field) == 0) {
            return line.substr(field.size());
        }
    }
    return {};
}

std::string process_read_delta(const std::string &before, const std::string &after, std::size_t queries) {
    if (before.empty() || after.empty()) {
        return {};
    }
    const std::uint64_t first = std::stoull(before);
    const std::uint64_t last = std::stoull(after);
    if (last < first) {
        return {};
    }
    return std::to_string(static_cast<double>(last - first) / queries);
}

void build_index(int argc, char **argv) {
    if (argc != 7 && argc != 8) {
        throw std::invalid_argument(
            "build BASE.fvecs INDEX CONNECTIVITY CONSTRUCTION_EXPANSION THREADS [BASE_LIMIT]");
    }
    const VecsFile base(argv[2]);
    std::size_t count = argc == 8 ? positive_int(argv[7]) : base.rows;
    if (count > base.rows) {
        throw std::invalid_argument("base limit exceeds file size");
    }
    usearch_init_options_t options{};
    options.metric_kind = usearch_metric_l2sq_k;
    options.quantization = usearch_scalar_f32_k;
    options.dimensions = base.dimension;
    options.connectivity = positive_int(argv[4]);
    options.expansion_add = positive_int(argv[5]);
    const std::size_t threads = positive_int(argv[6]);
    if (threads > 64 || options.expansion_add < options.connectivity) {
        throw std::invalid_argument("use at most 64 build threads and expansion >= connectivity");
    }

    Index handle(options);
    usearch_error_t error = nullptr;
    usearch_change_threads_add(handle.index, threads, &error);
    require_success(error);
    usearch_reserve(handle.index, count, &error);
    require_success(error);

    const auto begin = Clock::now();
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex errors;
    std::string failure;
    std::vector<std::thread> workers;
    for (std::size_t thread = 0; thread < threads; ++thread) {
        workers.emplace_back([&] {
            try {
                while (!failed.load(std::memory_order_relaxed)) {
                    const std::size_t start = next.fetch_add(32, std::memory_order_relaxed);
                    if (start >= count) {
                        return;
                    }
                    for (std::size_t i = start; i < std::min(start + 32, count); ++i) {
                        usearch_error_t thread_error = nullptr;
                        usearch_add(handle.index, i, base.row<float>(i), usearch_scalar_f32_k,
                                    &thread_error);
                        require_success(thread_error);
                    }
                }
            } catch (const std::exception &e) {
                std::lock_guard<std::mutex> lock(errors);
                failure = e.what();
                failed.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
    if (failed) {
        throw std::runtime_error(failure);
    }
    if (usearch_size(handle.index, &error) != count) {
        require_success(error);
        throw std::runtime_error("index count does not match input");
    }
    require_success(error);
    usearch_save(handle.index, argv[3], &error);
    require_success(error);
    std::cerr << "USearch " << usearch_version() << " index built with " << count
              << " vectors, connectivity " << options.connectivity << ", construction expansion "
              << options.expansion_add << ", and " << threads << " threads in "
              << std::chrono::duration<double>(Clock::now() - begin).count() << " s\n";
}

void search(int argc, char **argv, bool calibration) {
    if (argc < 8 || argc > 9) {
        throw std::invalid_argument(
            "search|calibrate DATASET QUERY.fvecs TRUTH.ivecs INDEX EXPANSION REPEATS [LIMIT]");
    }
    const VecsFile queries(argv[3]);
    const VecsFile truth(argv[4]);
    const char *path = argv[5];
    const std::size_t expansion = positive_int(argv[6]);
    const std::size_t repeats = positive_int(argv[7]);
    const std::size_t prefix = queries.rows / 5;
    const std::size_t offset = calibration ? 0 : prefix;
    const std::size_t split_count = calibration ? prefix : queries.rows - prefix;
    const std::size_t count = argc == 9 ? positive_int(argv[8]) : split_count;
    if (truth.rows != queries.rows || truth.dimension < top_k || !count || count > split_count ||
        expansion < top_k) {
        throw std::invalid_argument("query/GT dimensions, split limit, or expansion is invalid");
    }

    usearch_init_options_t options{};
    usearch_error_t error = nullptr;
    usearch_metadata(path, &options, &error);
    require_success(error);
    if (options.dimensions != queries.dimension || options.metric_kind != usearch_metric_l2sq_k ||
        options.quantization != usearch_scalar_f32_k) {
        throw std::invalid_argument("index must be float32 L2 with the query dimension");
    }
    options.expansion_search = expansion;
    Index handle(options);
    usearch_change_threads_search(handle.index, 1, &error);
    require_success(error);
    usearch_view(handle.index, path, &error);
    require_success(error);
    usearch_change_expansion_search(handle.index, expansion, &error);
    require_success(error);
    const std::size_t nbase = usearch_size(handle.index, &error);
    require_success(error);
    const std::size_t connectivity = usearch_connectivity(handle.index, &error);
    require_success(error);
    const char *isa = usearch_hardware_acceleration(handle.index, &error);
    require_success(error);
    if (nbase < top_k) {
        throw std::invalid_argument("index contains fewer than 10 vectors");
    }
    const std::size_t bytes = file_size(path);

    std::vector<usearch_key_t> predictions(count * top_k);
    std::vector<double> latencies(count);
    usearch_distance_t distances[top_k];
    auto query_one = [&](std::size_t i) {
        usearch_error_t query_error = nullptr;
        const std::size_t hits =
            usearch_search(handle.index, queries.row<float>(offset + i), usearch_scalar_f32_k, top_k,
                           predictions.data() + i * top_k, distances, &query_error);
        require_success(query_error);
        if (hits != top_k) {
            throw std::runtime_error("USearch returned fewer than 10 neighbors");
        }
    };

    std::cerr << "USearch " << usearch_version() << ", SIMD " << isa
              << ", read-only mmap, 1 search thread, warmup on selected query split\n";
    for (std::size_t i = 0; i < count; ++i) {
        query_one(i);
    }

    std::cout << "method,dataset,nbase,nquery,dim,query_offset,connectivity,search_expansion,"
                 "threads,repeat,recall_at_1,recall_at_10,avg_latency_ms,p95_latency_ms,qps,"
                 "index_bytes,peak_rss_kib,storage_read_bytes_per_query,cache_state,simd,version\n";
    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
        const std::string read_before = read_proc_counter("/proc/self/io", "read_bytes:");
        const auto start = Clock::now();
        for (std::size_t i = 0; i < count; ++i) {
            const auto begin = Clock::now();
            query_one(i);
            latencies[i] = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        }
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        const std::string read_after = read_proc_counter("/proc/self/io", "read_bytes:");
        const std::string rss = read_proc_counter("/proc/self/status", "VmHWM:");
        std::size_t hit1 = 0;
        std::size_t hit10 = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::int32_t *gt = truth.row<std::int32_t>(offset + i);
            const usearch_key_t *found = predictions.data() + i * top_k;
            if (gt[0] >= 0 && found[0] == static_cast<usearch_key_t>(gt[0])) {
                ++hit1;
            }
            for (std::size_t j = 0; j < top_k; ++j) {
                if (found[j] >= nbase || std::find(found, found + j, found[j]) != found + j) {
                    throw std::runtime_error("invalid or duplicate returned ID");
                }
                if (std::find(gt, gt + top_k, static_cast<std::int64_t>(found[j])) != gt + top_k) {
                    ++hit10;
                }
            }
        }
        double sum_ms = 0;
        for (const double latency : latencies) {
            sum_ms += latency;
        }
        std::sort(latencies.begin(), latencies.end());
        const std::size_t p95_index = (count * 95 + 99) / 100 - 1;
        std::cout << std::fixed << std::setprecision(8) << "USearch-mmap," << argv[2] << ',' << nbase << ','
                  << count << ',' << queries.dimension << ',' << offset << ',' << connectivity << ','
                  << expansion << ",1," << repeat + 1 << ',' << static_cast<double>(hit1) / count << ','
                  << static_cast<double>(hit10) / (count * top_k) << ',' << sum_ms / count << ','
                  << latencies[p95_index] << ',' << (1000 * count) / elapsed_ms << ',' << bytes << ',';
        if (!rss.empty()) {
            std::cout << std::stoull(rss);
        }
        std::cout << ',' << process_read_delta(read_before, read_after, count)
                  << (calibration ? ",warmed_prefix," : ",warmed_suffix,") << isa << ','
                  << usearch_version() << '\n'
                  << std::flush;
    }
}

}

int main(int argc, char **argv) {
    try {
        if (argc >= 2 && std::strcmp(argv[1], "build") == 0) {
            build_index(argc, argv);
        } else if (argc >= 2 && std::strcmp(argv[1], "search") == 0) {
            search(argc, argv, false);
        } else if (argc >= 2 && std::strcmp(argv[1], "calibrate") == 0) {
            search(argc, argv, true);
        } else {
            throw std::invalid_argument("use build, calibrate, or search");
        }
    } catch (const std::exception &error) {
        std::cerr << "USearch section 7.2: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
