#include "sweep_utils.h"

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr std::size_t k = 10;
using Clock = std::chrono::steady_clock;
using Labels = std::array<faiss::idx_t, k>;

std::size_t file_size(const std::string &path) {
    struct stat info {};
    if (stat(path.c_str(), &info) != 0 || info.st_size <= 0) {
        throw std::runtime_error("missing or empty file: " + path);
    }
    return static_cast<std::size_t>(info.st_size);
}

template <typename Scalar> class VecsFile {
  public:
    explicit VecsFile(const std::string &path, bool bbin = false) : bytes_(file_size(path)), bbin_(bbin) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("cannot open " + path);
        data_ = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (data_ == MAP_FAILED)
            throw std::runtime_error("cannot mmap " + path);
        try {
            if (bbin_) {
                std::uint32_t header[2];
                if (bytes_ < sizeof(header))
                    throw std::runtime_error("missing bbin shape in " + path);
                std::memcpy(header, data_, sizeof(header));
                if (header[0] == 0 || header[1] == 0 || header[1] > INT32_MAX) {
                    throw std::runtime_error("invalid bbin shape in " + path);
                }
                rows = header[0];
                dim = static_cast<std::int32_t>(header[1]);
                stride_ = static_cast<std::size_t>(dim) * sizeof(Scalar);
                if ((bytes_ - sizeof(header)) % stride_ != 0 ||
                    (bytes_ - sizeof(header)) / stride_ != rows) {
                    throw std::runtime_error("inconsistent bbin row size in " + path);
                }
                return;
            }
            if (bytes_ < sizeof(std::int32_t))
                throw std::runtime_error("missing vector dimension in " + path);
            std::memcpy(&dim, data_, sizeof(dim));
            if (dim <= 0)
                throw std::runtime_error("invalid vector dimension in " + path);
            stride_ = (static_cast<std::size_t>(dim) + 1) * sizeof(Scalar);
            if (bytes_ % stride_ != 0)
                throw std::runtime_error("inconsistent row size in " + path);
            rows = bytes_ / stride_;
        } catch (...) {
            munmap(data_, bytes_);
            throw;
        }
    }
    ~VecsFile() { munmap(data_, bytes_); }
    VecsFile(const VecsFile &) = delete;
    VecsFile &operator=(const VecsFile &) = delete;

    const Scalar *row(std::size_t i) const {
        if (i >= rows)
            throw std::out_of_range("vector row out of range");
        if (bbin_) {
            return reinterpret_cast<const Scalar *>(static_cast<const char *>(data_) + 8 + i * stride_);
        }
        const auto *header = static_cast<const char *>(data_) + i * stride_;
        std::int32_t row_dim;
        std::memcpy(&row_dim, header, sizeof(row_dim));
        if (row_dim != dim)
            throw std::runtime_error("unexpected vector dimension at row " + std::to_string(i));
        return reinterpret_cast<const Scalar *>(header + sizeof(row_dim));
    }

    std::size_t bytes() const { return bytes_; }
    std::size_t rows = 0;
    std::int32_t dim = 0;

  private:
    std::size_t bytes_;
    std::size_t stride_ = 0;
    void *data_ = nullptr;
    bool bbin_ = false;
};

struct Options {
    std::string dataset;
    std::string index;
    std::string queries;
    std::string truth;
    std::vector<int> probes;
    std::string base;
    bool base_bbin = false;
    std::size_t rerank = 0;
    std::size_t warmup = 128;
    std::size_t limit = 0;
    std::size_t repeats = 1;
    std::optional<std::size_t> offset;
};

std::size_t parse_size(const std::string &text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected a nonnegative integer: " + text);
    }
    return std::stoull(text);
}

Options parse_options(int argc, char **argv) {
    if (argc < 6 || argc % 2 != 0) {
        throw std::invalid_argument("usage: sec72_ivf_faiss DATASET INDEX QUERY GT EFFORTS "
                                    "[--base FVEC --rerank K] [--base-format fvecs|bbin] "
                                    "[--warmup N] [--offset N] [--limit N] [--repeats N]");
    }
    Options opt;
    opt.dataset = argv[1];
    opt.index = argv[2];
    opt.queries = argv[3];
    opt.truth = argv[4];
    opt.probes = parse_nprobe_list(argv[5]);
    for (int i = 6; i < argc; i += 2) {
        const std::string name = argv[i];
        const std::string value = argv[i + 1];
        if (name == "--base")
            opt.base = value;
        else if (name == "--base-format") {
            if (value != "fvecs" && value != "bbin")
                throw std::invalid_argument("unknown base format");
            opt.base_bbin = value == "bbin";
        } else if (name == "--rerank")
            opt.rerank = parse_size(value);
        else if (name == "--warmup")
            opt.warmup = parse_size(value);
        else if (name == "--offset")
            opt.offset = parse_size(value);
        else if (name == "--limit")
            opt.limit = parse_size(value);
        else if (name == "--repeats")
            opt.repeats = parse_size(value);
        else
            throw std::invalid_argument("unknown option " + name);
    }
    if (opt.repeats == 0 || (opt.base_bbin && opt.base.empty()) ||
        (!opt.base.empty()) != (opt.rerank >= k) || (opt.rerank != 0 && opt.rerank < k)) {
        throw std::invalid_argument("use both --base and --rerank >= 10, and at least one repeat");
    }
    return opt;
}

std::optional<std::uint64_t> proc_counter(const char *path, const std::string &label) {
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        if (line.compare(0, label.size(), label) == 0) {
            return std::stoull(line.substr(label.size()));
        }
    }
    return std::nullopt;
}

bool reset_rss_peak() {
    std::ofstream reset("/proc/self/clear_refs");
    reset << "5\n";
    reset.flush();
    return reset.good();
}

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

class Search {
  public:
    Search(faiss::Index &index, const VecsFile<float> *base, std::size_t rerank)
        : index_(index), base_(base), approximate_(std::max(k, rerank)), distances_(approximate_.size()) {
        if (base_)
            exact_.reserve(rerank);
    }

    std::size_t run(const float *query, Labels &results) {
        index_.search(1, query, approximate_.size(), distances_.data(), approximate_.data());
        if (!base_) {
            std::copy_n(approximate_.begin(), k, results.begin());
            return 0;
        }
        exact_.clear();
        for (faiss::idx_t id : approximate_) {
            if (id < 0)
                continue;
            if (static_cast<std::size_t>(id) >= base_->rows)
                throw std::runtime_error("invalid result id");
            exact_.emplace_back(faiss::fvec_L2sqr(query, base_->row(id), base_->dim), id);
        }
        const std::size_t take = std::min(k, exact_.size());
        std::partial_sort(exact_.begin(), exact_.begin() + take, exact_.end());
        results.fill(-1);
        for (std::size_t i = 0; i < take; ++i)
            results[i] = exact_[i].second;
        return exact_.size();
    }

  private:
    faiss::Index &index_;
    const VecsFile<float> *base_;
    std::vector<faiss::idx_t> approximate_;
    std::vector<float> distances_;
    std::vector<std::pair<float, faiss::idx_t>> exact_;
};

std::size_t recall_hits(const std::int32_t *truth, const Labels &labels) {
    std::size_t hits = 0;
    for (faiss::idx_t id : labels) {
        if (id >= 0 && std::find(truth, truth + k, id) != truth + k)
            ++hits;
    }
    return hits;
}

}

int main(int argc, char **argv) {
    try {
        const Options opt = parse_options(argc, argv);
        omp_set_dynamic(0);
        omp_set_num_threads(1);
        const VecsFile<float> queries(opt.queries);
        const VecsFile<std::int32_t> truth(opt.truth);
        std::unique_ptr<faiss::Index> owner(faiss::read_index(opt.index.c_str()));
        auto &index = *owner;
        auto *ivf = dynamic_cast<faiss::IndexIVF *>(&index);
        auto *graph = dynamic_cast<faiss::IndexHNSWSQ *>(&index);
        if (index.metric_type != faiss::METRIC_L2 || index.d != queries.dim || truth.dim < k ||
            truth.rows != queries.rows) {
            throw std::runtime_error("expected an L2 index and matching query/GT files");
        }
        if (ivf && !dynamic_cast<faiss::IndexFlatL2 *>(ivf->quantizer)) {
            throw std::runtime_error("expected IVF with flat centroid routing");
        }

        std::string method;
        std::size_t pq_subquantizers = 0;
        std::size_t code_size = ivf ? ivf->code_size : 0;
        if (dynamic_cast<faiss::IndexIVFFlat *>(&index)) {
            method = "IVF-Flat";
        } else if (const auto *pq = dynamic_cast<faiss::IndexIVFPQ *>(&index)) {
            method = "IVF-PQ";
            pq_subquantizers = pq->pq.M;
        } else if (const auto *sq = dynamic_cast<faiss::IndexIVFScalarQuantizer *>(&index)) {
            if (sq->sq.qtype != faiss::ScalarQuantizer::QT_8bit ||
                code_size != static_cast<std::size_t>(index.d)) {
                throw std::runtime_error("the scalar quantizer must use one byte per coordinate");
            }
            method = "IVF-SQ8";
        } else if (graph) {
            const auto *sq = dynamic_cast<faiss::IndexScalarQuantizer *>(graph->storage);
            if (!sq || sq->sq.qtype != faiss::ScalarQuantizer::QT_8bit ||
                sq->code_size != static_cast<std::size_t>(index.d)) {
                throw std::runtime_error("expected one byte per coordinate in HNSW-SQ8");
            }
            code_size = sq->code_size;
            method = "HNSW-SQ8";
        } else {
            throw std::runtime_error("unsupported Faiss index");
        }

        std::unique_ptr<VecsFile<float>> base;
        if (opt.rerank) {
            base = std::make_unique<VecsFile<float>>(opt.base, opt.base_bbin);
            if (base->dim != index.d || base->rows != static_cast<std::size_t>(index.ntotal)) {
                throw std::runtime_error("the raw reranking file must match the index");
            }
        }
        const std::size_t offset = opt.offset.value_or(queries.rows / 5);
        if (offset >= queries.rows)
            throw std::invalid_argument("query offset outside the source file");
        const auto warmup = std::min(opt.warmup, offset);
        const auto nqueries =
            opt.limit ? std::min(opt.limit, queries.rows - offset) : queries.rows - offset;
        const auto index_bytes = file_size(opt.index);
        Search search(index, base.get(), opt.rerank);

        std::cout << "method,dataset,nbase,dim,";
        if (graph)
            std::cout << "M,ef_search,ef_construction,";
        else
            std::cout << "nlist,nprobe,pq_subquantizers,";
        std::cout << "code_bytes,rerank_candidates,"
                     "query_offset,nquery,warmup,repeat,index_bytes,service_bytes,recall_at_1,recall_at_10,"
                     "mean_latency_ms,p95_latency_ms,qps,query_wall_ms,scanned_codes_per_query,"
                     "logical_payload_bytes_per_query,storage_read_bytes,storage_read_bytes_per_query,"
                     "rss_peak_kib,rss_peak_reset\n";
        std::vector<Labels> predictions(nqueries);
        std::vector<double> timings(nqueries);
        for (int effort : opt.probes) {
            if (ivf) {
                if (static_cast<std::size_t>(effort) > ivf->nlist)
                    throw std::invalid_argument("nprobe exceeds nlist");
                ivf->nprobe = effort;
            } else {
                graph->hnsw.efSearch = effort;
            }
            Labels unused{};
            for (std::size_t i = 0; i < warmup; ++i)
                search.run(queries.row(i), unused);

            for (std::size_t repeat = 1; repeat <= opt.repeats; ++repeat) {
                faiss::indexIVF_stats.reset();
                faiss::hnsw_stats.reset();
                const bool reset_ok = reset_rss_peak();
                const auto read_begin = proc_counter("/proc/self/io", "read_bytes:");
                std::size_t reranked = 0;
                const auto wall_begin = Clock::now();
                for (std::size_t i = 0; i < nqueries; ++i) {
                    const auto start = Clock::now();
                    reranked += search.run(queries.row(offset + i), predictions[i]);
                    timings[i] = elapsed_ms(start, Clock::now());
                }
                const double wall_ms = elapsed_ms(wall_begin, Clock::now());
                const auto read_end = proc_counter("/proc/self/io", "read_bytes:");
                const auto rss_peak = proc_counter("/proc/self/status", "VmHWM:");

                double sum_ms = 0.0;
                std::size_t hits1 = 0;
                std::size_t hits10 = 0;
                for (std::size_t i = 0; i < nqueries; ++i) {
                    const auto *correct = truth.row(offset + i);
                    sum_ms += timings[i];
                    hits1 += predictions[i][0] == correct[0];
                    hits10 += recall_hits(correct, predictions[i]);
                }
                const auto p95 = (95 * nqueries + 99) / 100 - 1;
                std::nth_element(timings.begin(), timings.begin() + p95, timings.end());
                const auto scanned = ivf ? faiss::indexIVF_stats.ndis : faiss::hnsw_stats.ndis;
                const double scanned_per_query = static_cast<double>(scanned) / nqueries;
                const double logical_bytes =
                    scanned_per_query * code_size +
                    (static_cast<double>(reranked) / nqueries + (ivf ? ivf->nlist : 0)) * index.d *
                        sizeof(float);
                std::cout << method << ',' << opt.dataset << ',' << index.ntotal << ',' << index.d;
                if (graph)
                    std::cout << ',' << graph->hnsw.nb_neighbors(1) << ',' << effort << ','
                              << graph->hnsw.efConstruction;
                else
                    std::cout << ',' << ivf->nlist << ',' << effort << ',' << pq_subquantizers;
                std::cout << ',' << code_size << ',' << opt.rerank << ',' << offset << ',' << nqueries
                          << ',' << warmup << ',' << repeat << ',' << index_bytes << ','
                          << index_bytes + (base ? base->bytes() : 0) << std::fixed << std::setprecision(6)
                          << ',' << static_cast<double>(hits1) / nqueries << ','
                          << static_cast<double>(hits10) / (nqueries * k) << ',' << sum_ms / nqueries << ','
                          << timings[p95] << ',' << nqueries * 1000.0 / wall_ms << ',' << wall_ms << ','
                          << scanned_per_query << ',' << logical_bytes << ',';
                if (read_begin && read_end && *read_end >= *read_begin) {
                    const auto read_bytes = *read_end - *read_begin;
                    std::cout << read_bytes << ',' << static_cast<double>(read_bytes) / nqueries;
                } else {
                    std::cout << ',';
                }
                std::cout << ',';
                if (rss_peak)
                    std::cout << *rss_peak;
                std::cout << ',' << reset_ok << std::endl;
            }
        }
    } catch (const std::exception &error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
