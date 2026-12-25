#include "mobilevec_paper_index.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
using namespace mobilevec;
constexpr uint32_t K = 10;
#ifndef SECTION73_DIM
#define SECTION73_DIM 128
#endif
constexpr uint32_t D = SECTION73_DIM;
static_assert(D > 0 && D % 4 == 0, "The payload kernels consume groups of four coordinates");
enum class Kind { Float32, GlobalSQ8, ClusterSQ8 };

struct Package {
    Mapping map;
    Kind kind;
    uint32_t n = 0, clusters = 0, dim = 0;
    const uint32_t *offsets = nullptr;
    const uint32_t *ids = nullptr;
    const float *params = nullptr;
    const float *fp = nullptr;
    const uint8_t *sq = nullptr;
    std::vector<float> inv;
    explicit Package(const char *path) : map(path) {
        Reader r{map};
        const auto *h = r.take<uint32_t>(8);
        require(h[0] == 0x3150574d || h[0] == 0x3153514d, "Incorrect payload magic");
        kind = h[0] == 0x3153514d ? Kind::ClusterSQ8 : h[4] == 0 ? Kind::Float32 : Kind::GlobalSQ8;
        dim = h[1];
        n = h[2];
        clusters = h[3];
        require(dim == D && n > 0 && clusters > 0, "Unexpected payload shape");
        offsets = r.take<uint32_t>(size_t(clusters) + 1);
        ids = r.take<uint32_t>(n);
        require(offsets[0] == 0 && offsets[clusters] == n &&
                    std::is_sorted(offsets, offsets + clusters + 1),
                "Invalid offsets");
        uint32_t pc = kind == Kind::Float32 ? 0u : kind == Kind::GlobalSQ8 ? 1u : clusters;
        if (pc)
            params = r.take<float>(2ull * pc * dim);
        r.take<uint8_t>((128 - r.pos % 128) % 128);
        if (kind == Kind::Float32)
            fp = r.take<float>(size_t(n) * dim);
        else
            sq = r.take<uint8_t>(size_t(n) * dim);
        require(r.pos == map.size, "Payload has unconsumed bytes");
        require(std::all_of(ids, ids + n, [&](uint32_t x) { return x < n; }), "Out-of-range ID");
        inv.resize(size_t(pc) * dim);
        for (uint32_t c = 0; c < pc; ++c)
            for (uint32_t j = 0; j < dim; ++j) {
                const float a = params[(2ull * c) * dim + j], s = params[(2ull * c + 1) * dim + j];
                require(std::isfinite(a) && s > 0 && std::isfinite(s), "Invalid SQ parameters");
                inv[size_t(c) * dim + j] = 1.f / s;
            }
    }
    uint32_t param_cluster(uint32_t cid) const { return kind == Kind::GlobalSQ8 ? 0 : cid; }
    const float *min(uint32_t cid) const { return params + 2ull * param_cluster(cid) * dim; }
    const float *step(uint32_t cid) const { return min(cid) + dim; }
    const float *inverse(uint32_t cid) const { return inv.data() + size_t(param_cluster(cid)) * dim; }
    const char *name() const {
        return kind == Kind::Float32 ? "Float32" : kind == Kind::GlobalSQ8 ? "Global-SQ8" : "Cluster-SQ8";
    }
    int code_width() const { return kind == Kind::Float32 ? 4 : 1; }
};

struct FixedRoutes {
    Mapping map;
    uint32_t nq, budget, nc, ef;
    const uint32_t *ids;
    explicit FixedRoutes(const char *path) : map(path) {
        Reader r{map};
        auto *header = r.take<uint32_t>(8);
        require(header[0] == 0x3150434d, "Invalid fixed route file");
        nq = header[1];
        budget = header[2];
        nc = header[3];
        ef = header[4];
        require(nq > 0 && nc > 0 && budget > 0 && budget <= ef && ef <= nc, "Invalid fixed route shape");
        ids = r.take<uint32_t>(size_t(nq) * budget);
        require(r.pos == map.size, "Unexpected fixed route suffix");
        require(std::all_of(ids, ids + size_t(nq) * budget, [&](uint32_t x) { return x < nc; }),
                "Invalid cluster ID");
    }
    const uint32_t *row(uint32_t i) const { return ids + size_t(i) * budget; }
};

uint32_t positive(const char *text) {
    size_t p;
    auto x = std::stoul(text, &p);
    require(p == std::strlen(text) && x <= UINT32_MAX, "Invalid number");
    return uint32_t(x);
}

void export_fixed(const char *path, const char *qfile, const char *outfile, uint32_t b, uint32_t ef) {
    Rows q(qfile);
    Router router(path);
    require(router.dim == q.dim, "Dimension mismatch");
    uint32_t header[8] = {0x3150434d, q.n, b, router.n, ef, 0, 0, 0};
    std::ofstream f(outfile, std::ios::binary);
    require(bool(f), "Could not open route output");
    f.write(reinterpret_cast<const char *>(header), sizeof(header));
    for (uint32_t i = 0; i < q.n; ++i) {
        auto result = router.search(q.row<float>(i), b, ef);
        for (auto [score, id] : result.top) {
            (void)score;
            f.write(reinterpret_cast<const char *>(&id), sizeof(id));
        }
    }
    require(bool(f), "Could not write complete routes");
}

template <bool l1> float float_dist(const float *q, const float *v) {
#if defined(__aarch64__)
    float32x4_t sum[4]{};
    for (uint32_t i = 0; i + 16 <= D; i += 16)
        for (uint32_t j = 0; j < 4; ++j) {
            auto d = vsubq_f32(vld1q_f32(q + i + 4 * j), vld1q_f32(v + i + 4 * j));
            if constexpr (l1)
                sum[j] = vaddq_f32(sum[j], vabsq_f32(d));
            else
                sum[j] = vfmaq_f32(sum[j], d, d);
        }
    for (uint32_t i = D - D % 16; i < D; i += 4) {
        auto d = vsubq_f32(vld1q_f32(q + i), vld1q_f32(v + i));
        auto &acc = sum[(i % 16) / 4];
        if constexpr (l1)
            acc = vaddq_f32(acc, vabsq_f32(d));
        else
            acc = vfmaq_f32(acc, d, d);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
#else
    float result = 0;
    for (uint32_t j = 0; j < D; ++j) {
        float d = q[j] - v[j];
        result += l1 ? std::abs(d) : d * d;
    }
    return result;
#endif
}

#if defined(__aarch64__)

inline uint8x8_t load_four(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return vcreate_u8(v);
}
inline float32x4_t four_floats(uint8x8_t v) {
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v))));
}
template <typename F> void unpack(uint8x16_t v, F f) {
    auto l = vmovl_u8(vget_low_u8(v)), h = vmovl_u8(vget_high_u8(v));
    f(0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l))));
    f(1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l))));
    f(2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h))));
    f(3, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h))));
}
#endif

float weighted(const uint8_t *q, const uint8_t *v, const float *step) {
#if defined(__aarch64__)
    float32x4_t sum[4]{};
    for (uint32_t i = 0; i + 16 <= D; i += 16) {
        unpack(vabdq_u8(vld1q_u8(q + i), vld1q_u8(v + i)), [&](uint32_t j, float32x4_t d) {
            sum[j] = vfmaq_f32(sum[j], d, vld1q_f32(step + i + 4 * j));
        });
    }
    for (uint32_t i = D - D % 16; i < D; i += 4) {
        auto d = four_floats(vabd_u8(load_four(q + i), load_four(v + i)));
        auto &acc = sum[(i % 16) / 4];
        acc = vfmaq_f32(acc, d, vld1q_f32(step + i));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
#else
    float val = 0;
    for (uint32_t i = 0; i < D; ++i)
        val += std::abs(int(q[i]) - int(v[i])) * step[i];
    return val;
#endif
}

float reconstruct_l2(const float *q, const uint8_t *code, const float *lo, const float *step) {
#if defined(__aarch64__)
    float32x4_t sum[4]{};
    for (uint32_t i = 0; i + 16 <= D; i += 16) {
        unpack(vld1q_u8(code + i), [&](uint32_t j, float32x4_t z) {
            uint32_t t = i + 4 * j;
            auto v = vfmaq_f32(vld1q_f32(lo + t), vld1q_f32(step + t), z);
            auto d = vsubq_f32(vld1q_f32(q + t), v);
            sum[j] = vfmaq_f32(sum[j], d, d);
        });
    }
    for (uint32_t i = D - D % 16; i < D; i += 4) {
        auto v = vfmaq_f32(vld1q_f32(lo + i), vld1q_f32(step + i), four_floats(load_four(code + i)));
        auto d = vsubq_f32(vld1q_f32(q + i), v);
        auto &acc = sum[(i % 16) / 4];
        acc = vfmaq_f32(acc, d, d);
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(sum[0], sum[1]), vaddq_f32(sum[2], sum[3])));
#else
    float val = 0;
    for (uint32_t i = 0; i < D; ++i) {
        float d = q[i] - (lo[i] + step[i] * code[i]);
        val += d * d;
    }
    return val;
#endif
}

struct Candidate {
    float dist;
    uint32_t row, cid;
};
struct Result {
    std::array<uint32_t, K> ids{};
    uint64_t scan = 0, rerank = 0;
    double ms = 0;
};

class Search {
    const Package &data;
    std::vector<Candidate> scores;

  public:
    explicit Search(const Package &p) : data(p) {}
    template <bool f32> Result search(const float *q, const uint32_t *clusters, uint32_t count) {
        Result result;
        result.ids.fill(UINT32_MAX);
        scores.clear();
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t c = clusters[i];
            std::array<uint8_t, D> z{};
            if constexpr (!f32) {
                const auto *a = data.min(c);
                const auto *inv = data.inverse(c);
                if (data.kind == Kind::ClusterSQ8 || i == 0) {
                    for (uint32_t j = 0; j < D; ++j) {
                        auto x = (q[j] - a[j]) * inv[j];
                        z[j] = uint8_t(std::max(0.f, std::min(255.f, x)) + .5f);
                    }
                    if (data.kind == Kind::GlobalSQ8)
                        global_query_ = z;
                } else {
                    z = global_query_;
                }
                const auto *w = data.step(c);
                for (uint32_t j = data.offsets[c]; j < data.offsets[c + 1]; ++j)
                    scores.push_back({weighted(z.data(), data.sq + size_t(j) * D, w), j, c});
            } else {
                for (uint32_t j = data.offsets[c]; j < data.offsets[c + 1]; ++j)
                    scores.push_back({float_dist<true>(q, data.fp + size_t(j) * D), j, c});
            }
        }
        result.scan = scores.size();
        auto less = [&](const Candidate &a, const Candidate &b) {
            return a.dist != b.dist ? a.dist < b.dist : data.ids[a.row] < data.ids[b.row];
        };
        auto n = std::min(scores.size(), std::max<size_t>(K, (scores.size() + 4) / 5));
        result.rerank = n;
        if (n < scores.size())
            std::nth_element(scores.begin(), scores.begin() + n, scores.end(), less);
        for (size_t j = 0; j < n; ++j) {
            auto &x = scores[j];
            if constexpr (f32)
                x.dist = float_dist<false>(q, data.fp + size_t(x.row) * D);
            else
                x.dist = reconstruct_l2(q, data.sq + size_t(x.row) * D, data.min(x.cid), data.step(x.cid));
        }
        auto k = std::min<size_t>(K, n);
        std::partial_sort(scores.begin(), scores.begin() + k, scores.begin() + n, less);
        for (size_t j = 0; j < k; ++j)
            result.ids[j] = data.ids[scores[j].row];
        return result;
    }
    Result run(const float *q, const uint32_t *c, uint32_t count) {
        if (data.kind == Kind::Float32)
            return search<true>(q, c, count);
        return search<false>(q, c, count);
    }

  private:
    std::array<uint8_t, D> global_query_{};
};

double now() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int64_t proc(const char *path, const std::string &key) {
    std::ifstream f(path);
    std::string s;
    while (std::getline(f, s))
        if (s.compare(0, key.size(), key) == 0)
            return std::stoll(s.substr(key.size()));
    return -1;
}

void benchmark(const char *payload, const char *route, const char *query, const char *exact, uint32_t start,
               uint32_t n, uint32_t warm, uint32_t repeats, const char *detail_prefix) {
    Package data(payload);
    Rows q(query), gt(exact);
    FixedRoutes routes(route);
    require(data.dim == q.dim && routes.nq == q.n && routes.nc == data.clusters && gt.dim >= K && n > 0 &&
                start < q.n && n <= q.n - start && uint64_t(start) + n <= gt.n && warm <= start &&
                repeats > 0,
            "Inconsistent query or payload config");
    Search engine(data);
    for (uint32_t i = 0; i < warm; ++i)
        engine.run(q.row<float>(i), routes.row(i), routes.budget);
    std::cout
        << "encoding,budget,ef_search,query_offset,queries,warmup,repeat,recall_at_1,recall_at_10,"
           "mean_ms,p50_ms,p95_ms,p99_ms,wall_ms,qps,payload_bytes,code_bytes_per_vector,scanned_per_query,"
           "reranked_per_query,logical_scanned_bytes_per_query,logical_rerank_bytes_per_query,"
           "rss_peak_kib,rss_reset,physical_read_bytes\n";
    std::vector<Result> results(n);
    for (uint32_t r = 1; r <= repeats; ++r) {
        std::ofstream reset("/proc/self/clear_refs");
        reset << "5\n";
        reset.close();
        const bool ok = reset.good();
        int64_t io0 = proc("/proc/self/io", "read_bytes:");
        double start_wall = now();
        for (uint32_t i = 0; i < n; ++i) {
            auto start_query = now();
            results[i] = engine.run(q.row<float>(start + i), routes.row(start + i), routes.budget);
            results[i].ms = now() - start_query;
        }
        double wall = now() - start_wall;
        auto io1 = proc("/proc/self/io", "read_bytes:"),
             rss = ok ? proc("/proc/self/status", "VmHWM:") : -1;
        std::vector<double> times;
        double sum = 0;
        uint64_t hit = 0, hit1 = 0, scan = 0, rerank = 0;
        std::ofstream details(std::string(detail_prefix) + "_r" + std::to_string(r) + ".csv");
        require(bool(details), "Couldn't write details");
        details << "qid,hits10,hit1,scanned,reranked,ms";
        for (uint32_t j = 0; j < K; ++j)
            details << ",id" << j;
        details << '\n' << std::fixed << std::setprecision(8);
        for (uint32_t i = 0; i < n; ++i) {
            auto &x = results[i];
            auto *ref = gt.row<uint32_t>(start + i);
            uint32_t found = 0;
            for (auto id : x.ids)
                found += id != UINT32_MAX && std::find(ref, ref + K, id) != ref + K;
            hit += found;
            hit1 += ref[0] == x.ids[0];
            sum += x.ms;
            times.push_back(x.ms);
            scan += x.scan;
            rerank += x.rerank;
            details << start + i << ',' << found << ',' << (ref[0] == x.ids[0]) << ',' << x.scan << ','
                    << x.rerank << ',' << x.ms;
            for (uint32_t id : x.ids)
                details << ',' << id;
            details << '\n';
        }
        std::sort(times.begin(), times.end());
        auto pct = [&](double q) { return times[size_t(std::ceil(q * n)) - 1]; };
        std::cout << std::fixed << std::setprecision(8) << data.name() << ',' << routes.budget << ','
                  << routes.ef << ',' << start << ',' << n << ',' << warm << ',' << r << ','
                  << double(hit1) / n << ',' << double(hit) / (n * K) << ',' << sum / n << ',' << pct(.50)
                  << ',' << pct(.95) << ',' << pct(.99) << ',' << wall << ',' << n * 1000. / wall << ','
                  << data.map.size << ',' << D * data.code_width() << ',' << double(scan) / n << ','
                  << double(rerank) / n << ',' << double(scan * D * data.code_width()) / n << ','
                  << double(rerank * D * data.code_width()) / n << ',' << rss << ',' << ok << ','
                  << (io0 >= 0 && io1 >= io0 ? io1 - io0 : -1) << std::endl;
    }
}
}

int main(int argc, char **argv) {
    try {
        if (argc == 7 && std::string(argv[1]) == "routes") {
            export_fixed(argv[2], argv[3], argv[4], positive(argv[5]), positive(argv[6]));
        } else if (argc == 11 && std::string(argv[1]) == "bench") {
            benchmark(argv[2], argv[3], argv[4], argv[5], positive(argv[6]), positive(argv[7]),
                      positive(argv[8]), positive(argv[9]), argv[10]);
        } else {
            std::cerr << "usage: section73_payload routes ROUTER QUERY OUTPUT PROBES EFSEARCH\n"
                      << "   or: section73_payload bench PAYLOAD FIXED_ROUTES QUERY GT OFFSET N WARM "
                         "REPEATS DETAIL_PREFIX\n";
            return 2;
        }
    } catch (const std::exception &e) {
        std::cerr << "section73_payload: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
