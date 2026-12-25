#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

struct Mapped {
    size_t size = 0;
    const uint8_t *data = nullptr;
    explicit Mapped(const char *path) {
        auto fd = open(path, O_RDONLY);
        struct stat s {};
        if (fd < 0 || fstat(fd, &s) < 0 || s.st_size <= 0)
            throw std::runtime_error(path);
        size = s.st_size;
        auto *p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED)
            throw std::runtime_error(path);
        data = static_cast<const uint8_t *>(p);
    }
    ~Mapped() { munmap(const_cast<uint8_t *>(data), size); }
    Mapped(const Mapped &) = delete;
};
struct Node {
    int32_t left, right, a, b;
    float shift;
};
static_assert(sizeof(Node) == 20);
struct Index {
    Mapped map, raw;
    const uint32_t *header;
    const uint32_t *roots;
    const Node *nodes;
    const uint32_t *ids;
    explicit Index(const char *tree, const char *vec)
        : map(tree), raw(vec), header(reinterpret_cast<const uint32_t *>(map.data)), roots(header + 8),
          nodes(reinterpret_cast<const Node *>(roots + header[4])),
          ids(reinterpret_cast<const uint32_t *>(nodes + header[5])) {
        if (header[0] != 0x45444745 || header[2] != 128 ||
            map.size != 32ull + 4ull * header[4] + 20ull * header[5] + 4ull * header[6] ||
            raw.size < 516ull * header[1])
            throw std::runtime_error("Index/vector header mismatch");
    }
    const float *vector(uint32_t id) const {
        return reinterpret_cast<const float *>(raw.data + 516ull * id + 4);
    }
};
struct Frame {
    float score;
    uint32_t index;
    bool operator<(const Frame &rhs) const {
        return score != rhs.score ? score < rhs.score : index < rhs.index;
    }
};
static float l2(const float *a, const float *b) {
#if defined(__aarch64__)
    float32x4_t s0{}, s1{}, s2{}, s3{};
    for (int i = 0; i < 128; i += 16) {
        auto d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        auto d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        auto d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        auto d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float acc = 0.f;
    for (int i = 0; i < 128; ++i) {
        float d = a[i] - b[i];
        acc += d * d;
    }
    return acc;
#endif
}

static float margin(const float *q, const float *a, const float *b, float shift) {
#if defined(__aarch64__)
    float32x4_t dp{}, norm{};
    const auto half = vdupq_n_f32(.5f);
    for (int i = 0; i < 128; i += 4) {
        const auto x = vld1q_f32(a + i), y = vld1q_f32(b + i);
        const auto d = vsubq_f32(y, x);
        const auto cent = vmulq_f32(vaddq_f32(x, y), half);
        dp = vfmaq_f32(dp, vsubq_f32(vld1q_f32(q + i), cent), d);
        norm = vfmaq_f32(norm, d, d);
    }
    const float n = vaddvq_f32(norm);
    return (n > 0 ? vaddvq_f32(dp) / std::sqrt(n) : 0) - shift;
#else
    float dp = 0, n = 0;
    for (int i = 0; i < 128; ++i) {
        float d = b[i] - a[i];
        n += d * d;
        dp += (q[i] - (a[i] + b[i]) * .5f) * d;
    }
    return (n > 0 ? dp / std::sqrt(n) : 0) - shift;
#endif
}
struct Searcher {
    const Index &idx;
    std::vector<uint32_t> seen, candidates;
    uint32_t epoch = 0;
    explicit Searcher(const Index &index) : idx(index), seen(index.header[1], 0) {}
    struct Result {
        std::vector<uint32_t> ids;
        uint64_t anchor_reads, exact_reads, leaves;
    };
    Result search(const float *q, uint32_t trees, uint32_t budget) {
        if (++epoch == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            ++epoch;
        }
        candidates.clear();
        std::priority_queue<Frame> todo;
        for (uint32_t i = 0; i < trees; ++i)
            todo.push({std::numeric_limits<float>::infinity(), idx.roots[i]});
        uint64_t leaves = 0, anchors = 0;
        while (!todo.empty() && leaves < budget) {
            auto [score, id] = todo.top();
            todo.pop();
            const auto &n = idx.nodes[id];
            if (n.a < 0) {
                ++leaves;
                for (int32_t j = 0; j < n.right; ++j) {
                    auto v = idx.ids[n.left + j];
                    if (seen[v] == epoch)
                        continue;
                    seen[v] = epoch;
                    candidates.push_back(v);
                }
            } else {
                auto d = margin(q, idx.vector(n.a), idx.vector(n.b), n.shift);
                anchors += 2;

                todo.push({std::min(score, -d), static_cast<uint32_t>(n.left)});
                todo.push({std::min(score, d), static_cast<uint32_t>(n.right)});
            }
        }
        std::sort(candidates.begin(), candidates.end());
        using DistId = std::pair<float, uint32_t>;
        std::priority_queue<DistId> top;
        for (auto id : candidates) {
            DistId x{l2(q, idx.vector(id)), id};
            if (top.size() < 10)
                top.push(x);
            else if (x < top.top()) {
                top.pop();
                top.push(x);
            }
        }
        std::vector<uint32_t> labels;
        while (!top.empty()) {
            labels.push_back(top.top().second);
            top.pop();
        }
        std::reverse(labels.begin(), labels.end());
        return {std::move(labels), anchors, candidates.size(), leaves};
    }
};
static uint64_t read_counter(const char *path, const std::string &label) {
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line))
        if (line.compare(0, label.size(), label) == 0)
            return std::stoull(line.substr(label.size()));
    return 0;
}
int main(int argc, char **argv) {
    try {
        if (argc != 9 && argc != 10) {
            std::cerr << "usage: edge_query forest base.fvecs query.fvecs gt.ivecs trees begin count "
                         "leaf_budget [warm=128]\n";
            return 2;
        }
        Index idx(argv[1], argv[2]);
        Mapped queries(argv[3]), truth(argv[4]);
        uint32_t trees = std::stoul(argv[5]), begin = std::stoul(argv[6]), n = std::stoul(argv[7]),
                 budget = std::stoul(argv[8]), warm = argc == 10 ? std::stoul(argv[9]) : 128;
        auto *gt = reinterpret_cast<const uint32_t *>(truth.data);
        const auto gt_stride = gt[0] + 1;
        if (trees == 0 || trees > idx.header[4] || n == 0 || gt_stride < 11 ||
            516ull * std::max(begin + n, warm) > queries.size ||
            4ull * gt_stride * (begin + n) > truth.size)
            throw std::runtime_error("Invalid query ranges or number of trees");
        Searcher searcher(idx);
        auto load = [&](uint32_t qi) {
            return reinterpret_cast<const float *>(queries.data + 516ull * qi + 4);
        };
        for (uint32_t i = 0; i < warm; ++i)
            searcher.search(load(i), trees, budget);
        std::ofstream reset("/proc/self/clear_refs");
        reset << "5\n";
        reset.close();
        const bool reset_peak_ok = !reset.fail();
        auto io0 = read_counter("/proc/self/io", "read_bytes:");
        auto wall0 = std::chrono::steady_clock::now();
        uint64_t hits = 0, hits1 = 0, anchors = 0, exact = 0, leaves = 0;
        std::vector<double> times;
        double total_ms = 0;
        for (uint32_t i = begin; i < begin + n; ++i) {
            const auto *q = load(i);
            auto t = std::chrono::steady_clock::now();
            auto r = searcher.search(q, trees, budget);
            double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
            if (r.ids.size() != 10)
                throw std::runtime_error("Fewer than 10 unique results");
            auto *ref = gt + gt_stride * i + 1;
            hits1 += r.ids.front() == ref[0];
            for (auto j : r.ids)
                hits += (std::find(ref, ref + 10, j) != ref + 10);
            times.push_back(ms);
            total_ms += ms;
            anchors += r.anchor_reads;
            exact += r.exact_reads;
            leaves += r.leaves;
        }
        auto wall1 = std::chrono::steady_clock::now();
        auto io1 = read_counter("/proc/self/io", "read_bytes:");
        struct rusage ru {};
        getrusage(RUSAGE_SELF, &ru);
        auto peak = read_counter("/proc/self/status", "VmHWM:");
        if (!peak)
            peak = ru.ru_maxrss;
        std::sort(times.begin(), times.end());
        auto pct = [&](double p) { return times[static_cast<size_t>(std::ceil(p * n)) - 1]; };
        std::cout
            << "trees,begin,queries,warm,budget,recall,mean_ms,p50_ms,p95_ms,p99_ms,forest_bytes,full_"
               "bytes,"
               "peak_rss_kib,physical_read_bytes,logical_vector_bytes_per_query,anchor_reads_per_query,"
               "exact_candidates_per_query,leaves_per_query,hits,rss_reset_ok,wall_qps,recall_at_1\n"
            << trees << ',' << begin << ',' << n << ',' << warm << ',' << budget << ','
            << double(hits) / (n * 10.0) << ',' << total_ms / n << ',' << pct(.5) << ',' << pct(.95) << ','
            << pct(.99) << ',' << idx.map.size << ',' << idx.map.size + idx.raw.size << ',' << peak << ','
            << (io1 >= io0 ? io1 - io0 : 0) << ',' << double(512 * (anchors + exact)) / n << ','
            << double(anchors) / n << ',' << double(exact) / n << ',' << double(leaves) / n << ',' << hits
            << ',' << reset_peak_ok << ',' << n / std::chrono::duration<double>(wall1 - wall0).count()
            << ',' << double(hits1) / n << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
