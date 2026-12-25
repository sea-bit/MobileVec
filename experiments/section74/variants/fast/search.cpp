#include "mobilevec_paper_index.hpp"
#include "mobilevec_paper_kernels.hpp"

#include <array>
#include <chrono>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if 0
#include "calculator.h"
#include "rpcmem.h"
#else
using remote_handle64 = uint64_t;
#endif

namespace mobilevec {
constexpr uint32_t topk = 10, invalid = UINT32_MAX;
using Ids = std::array<uint32_t, topk>;

double now() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
std::string env(const char *key, const char *fallback = "") {
    auto *v = std::getenv(key);
    return v && *v ? v : fallback;
}
uint32_t uint_env(const char *key, uint32_t def) {
    auto s = env(key);
    if (s.empty())
        return def;
    size_t used;
    auto v = std::stoul(s, &used);
    require(used == s.size() && v <= UINT32_MAX, "Invalid integer option");
    return uint32_t(v);
}
int64_t proc(const char *path, const std::string &key) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line))
        if (line.compare(0, key.size(), key) == 0)
            return std::stoll(line.substr(key.size()));
    return -1;
}

struct Stats {
    uint64_t scanned = 0, reranked = 0, code_reads = 0, flat_center_reads = 0, adj_bytes = 0;
    uint64_t dsp_rounds = 0, dsp_lanes = 0, dsp_vectors = 0, dsp_workers = 0;
    double route_ms = 0, prep_ms = 0, rpc_ms = 0, hvx_ms = 0, cpu_post_ms = 0, wait_ms = 0;
};

struct Item {
    uint32_t row, cluster;
    float score;
};
struct State {
    uint32_t qid, intervals, probed = 0, target, step, maximum, rounds = 0, stable = 0;
    bool done = false;
    const char *stop = "";
    double cv, begin_ms, latency_ms = 0;
    uint64_t scanned = 0, reranked = 0;
    uint32_t routed_hits = 0, coarse_hits = 0;
    uint32_t coarse_truth_mask = 0;
    std::vector<Router::Pair> routed;
    std::vector<Item> scores;
    Ids ids;
};

struct Metadata {
    uint32_t qid, bin, clusters, rounds;
    double cv, response_ms;
    uint64_t scanned, reranked;
    uint32_t hits, r1;
    const char *stop;
    Ids ids;
    uint32_t centroid_hits = 0, centroid_coverage = 0;
};

class Buffer {
    void *data_ = nullptr;
    size_t bytes_ = 0;
    bool shared_;

  public:
    explicit Buffer(bool shared) : shared_(shared) {}
    ~Buffer() { release(); }
    Buffer(const Buffer &) = delete;
    void release() {
        if (!data_)
            return;
#if 0
        if (shared_) rpcmem_free(data_); else
#endif
        std::free(data_);
        data_ = nullptr;
        bytes_ = 0;
    }
    template <typename T> T *resize(size_t n) {
        require(n <= size_t(INT32_MAX) / sizeof(T), "FastRPC buffer exceeds INT32_MAX");
        size_t size = std::max<size_t>(sizeof(T), n * sizeof(T));
        if (size > bytes_) {
            release();
#if 0
            if (shared_) data_=rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,size);
            else
#endif
            data_ = std::malloc(size);
            require(data_ != nullptr, "Unable to allocate search buffer");
            bytes_ = size;
        }
        return static_cast<T *>(data_);
    }
};

struct Slot {
    std::vector<State> states;
    std::vector<size_t> lanes;
    uint32_t stride = 0, probes = 0, dim = 0;
    Buffer q_store, v_store, diff_store, sizes_store;
    uint8_t *q = nullptr, *v = nullptr, *diff = nullptr;
    int32_t *sizes = nullptr;
    std::vector<float> clipped_offsets;
    uint64_t sequence = 0;
    double route_start = 0, route_end = 0, prep_start = 0, prep_end = 0, pack_ms = 0, quant_ms = 0;
    double wait_start = 0, wait_end = 0, submit = 0;
    explicit Slot(bool shared)
        : q_store(shared), v_store(shared), diff_store(shared), sizes_store(shared) {}
    bool pending() const {
        return std::any_of(states.begin(), states.end(), [](const State &s) { return !s.done; });
    }
};

struct Call {
    int code = 0;
    double ms = 0;
    double begin = 0, end = 0;
    std::array<uint64_t, 11> profile{};
};

inline float weighted_neon(const uint8_t *q, const uint8_t *code, const float *scale, uint32_t d) {
    uint32_t j = 0;
    float32x4_t a{}, b{}, c{}, e{};
    for (; j + 16 <= d; j += 16) {
        auto v = vabdq_u8(vld1q_u8(q + j), vld1q_u8(code + j));
        auto l = vmovl_u8(vget_low_u8(v)), h = vmovl_u8(vget_high_u8(v));
        a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l))), vld1q_f32(scale + j));
        b = vfmaq_f32(b, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l))), vld1q_f32(scale + j + 4));
        c = vfmaq_f32(c, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h))), vld1q_f32(scale + j + 8));
        e = vfmaq_f32(e, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h))), vld1q_f32(scale + j + 12));
    }
    float result = vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, e)));
    for (; j < d; ++j)
        result += std::abs(int(q[j]) - int(code[j])) * scale[j];
    return result;
}

inline float quantize_query(const float *q, const float *mins, const float *scales, const float *inv,
                            uint8_t *z, uint32_t dim, bool clip) {
    uint32_t j = 0;
    float penalty = 0;
    const auto zero = vdupq_n_f32(0.f);
    const auto hi = vdupq_n_f32(255.f);
    const auto half = vdupq_n_f32(.5f);
    for (; j + 8 <= dim; j += 8) {
        auto quant4 = [&](uint32_t t) {
            auto x = vld1q_f32(q + t);
            auto lo = vld1q_f32(mins + t);
            auto delta = vsubq_f32(x, lo);
            auto a = vmulq_f32(delta, vld1q_f32(inv + t));
            if (clip) {
                auto top = vaddq_f32(lo, vmulq_f32(hi, vld1q_f32(scales + t)));
                auto p = vmaxq_f32(zero, vmaxq_f32(vnegq_f32(delta), vsubq_f32(x, top)));
                penalty += vgetq_lane_f32(p, 0);
                penalty += vgetq_lane_f32(p, 1);
                penalty += vgetq_lane_f32(p, 2);
                penalty += vgetq_lane_f32(p, 3);
            }
            auto clamped = vmaxq_f32(zero, vminq_f32(hi, a));
            return vmovn_u32(vcvtq_u32_f32(vaddq_f32(clamped, half)));
        };
        auto first = quant4(j);
        auto second = quant4(j + 4);
        vst1_u8(z + j, vmovn_u16(vcombine_u16(first, second)));
    }
    for (; j < dim; ++j) {
        float a = (q[j] - mins[j]) * inv[j];
        z[j] = uint8_t(std::max(0.f, std::min(255.f, a)) + .5f);
        if (clip)
            penalty += std::max(0.f, std::max(mins[j] - q[j], q[j] - (mins[j] + 255.f * scales[j])));
    }
    return penalty;
}

struct RowAcc {
    float32x4_t a{}, b{}, c{}, e{};
    __attribute__((always_inline)) void accumulate(uint8x16_t query, uint8x16_t row, float32x4_t s0,
                                                   float32x4_t s1, float32x4_t s2, float32x4_t s3) {

        auto lo = vabdl_u8(vget_low_u8(query), vget_low_u8(row));
        auto hi = vabdl_high_u8(query, row);
        a = vfmaq_f32(a, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), s0);
        b = vfmaq_f32(b, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), s1);
        c = vfmaq_f32(c, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), s2);
        e = vfmaq_f32(e, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), s3);
    }
    float sum() const { return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, e))); }
};

template <unsigned D>
__attribute__((noinline)) void score_rows(const uint8_t *q, const uint8_t *code, const float *step,
                                          uint32_t row, uint32_t c, uint32_t n, float penalty,
                                          std::vector<Item> &scores) {
    uint32_t j = 0;
    for (; j + 4 <= n; j += 4, code += 4 * D) {
        RowAcc r0{}, r1{}, r2{}, r3{};
#pragma clang loop unroll(disable)
        for (unsigned t = 0; t + 16 <= D; t += 16) {
            auto query = vld1q_u8(q + t);
            auto a = vld1q_f32(step + t);
            auto b = vld1q_f32(step + t + 4);
            auto e = vld1q_f32(step + t + 8);
            auto f = vld1q_f32(step + t + 12);
            r0.accumulate(query, vld1q_u8(code + t), a, b, e, f);
            r1.accumulate(query, vld1q_u8(code + D + t), a, b, e, f);
            r2.accumulate(query, vld1q_u8(code + 2 * D + t), a, b, e, f);
            r3.accumulate(query, vld1q_u8(code + 3 * D + t), a, b, e, f);
        }
        float a0 = r0.sum(), a1 = r1.sum(), a2 = r2.sum(), a3 = r3.sum();
#pragma clang loop unroll(disable)
        for (unsigned t = D / 16 * 16; t < D; ++t) {
            a0 += std::abs(int(q[t]) - int(code[t])) * step[t];
            a1 += std::abs(int(q[t]) - int(code[t + D])) * step[t];
            a2 += std::abs(int(q[t]) - int(code[t + 2 * D])) * step[t];
            a3 += std::abs(int(q[t]) - int(code[t + 3 * D])) * step[t];
        }
        scores.push_back({row + j, c, a0 + penalty});
        scores.push_back({row + j + 1, c, a1 + penalty});
        scores.push_back({row + j + 2, c, a2 + penalty});
        scores.push_back({row + j + 3, c, a3 + penalty});
    }
    for (; j < n; ++j, code += D)
        scores.push_back({row + j, c, weighted_neon(q, code, step, D) + penalty});
}

template <typename Less>
void select_in_scan_order(const std::vector<Item> &pool, std::vector<Item> &scratch, size_t k, Less less) {
    const size_t n = pool.size();
    if (scratch.size() < n)
        scratch.resize(n);
    if (k == n) {
        std::copy(pool.begin(), pool.end(), scratch.begin());
        return;
    }
    size_t m = 0, rank = k;
    if (n >= 8192) {
        auto bin = [](float x) {
            uint32_t u;
            std::memcpy(&u, &x, sizeof(u));
            return (u >> 19) & 4095u;
        };
        uint32_t histogram[4096] = {};
        for (const auto &x : pool)
            ++histogram[bin(x.score)];
        uint32_t b = 0;
        while (rank >= histogram[b])
            rank -= histogram[b++];
        for (const auto &x : pool) {
            scratch[m] = x;
            m += bin(x.score) == b;
        }
    } else {
        std::copy(pool.begin(), pool.end(), scratch.begin());
        m = n;
    }
    std::nth_element(scratch.begin(), scratch.begin() + rank, scratch.begin() + m, less);
    const Item pivot = scratch[rank];
    size_t count = 0;
    for (const auto &x : pool) {
        scratch[count] = x;
        count += less(x, pivot);
    }
    require(count == k, "Exact threshold does not select the required number of rows");
}

class Engine {
    remote_handle64 handle_;
    Router router_;
    Payload data_;
    Rows queries_, truth_;
    std::unique_ptr<Rows> centroid_truth_;
    Policy policy_;
    uint32_t batch_;
    bool dsp_, pipeline_, trace_, verify_, trace_diag_, clip_offset_, direct_, prefetch_;
    uint32_t qbegin_, size_, warm_;
    std::vector<Item> selected_;
    std::vector<Metadata> results_;
    std::vector<uint32_t> cluster_by_id_;
    std::ofstream trace_f_, audit_f_, event_f_;
    uint64_t next_event_ = 0;
    bool events_on_ = false, audit_on_ = false;
    Stats stats_;
    std::unique_ptr<Slot> slots_[2];

    void start_slot(Slot &slot, uint32_t start, uint32_t end) {
        slot.states.clear();
        slot.states.reserve(end - start);
        double begin = now();
        slot.route_start = begin;
        for (uint32_t id = start; id < end; ++id) {
            double routing_start = now();
            auto route = router_.search(queries_.row<float>(id), policy_.route_count, policy_.ef);
            double cv = coefficient_of_variation(route.top, policy_.r);
            auto index = policy_.bin(cv);
            const auto &b = policy_.bins[index];
            State s{};
            s.qid = id;
            s.intervals = uint32_t(index);
            s.cv = cv;
            s.target = b.initial;
            s.step = b.step;
            s.maximum = b.maximum;
            s.ids.fill(invalid);
            s.routed = std::move(route.top);
            s.begin_ms = begin;
            slot.states.push_back(std::move(s));
            stats_.code_reads += route.adc * router_.m;
            if (router_.m == 0)
                stats_.flat_center_reads += route.adc * router_.dim * 4ull;
            stats_.adj_bytes += route.adjacency_bytes;
            stats_.route_ms += now() - routing_start;
        }
        slot.route_end = now();
    }

    void prepare(Slot &slot) {
        if (verify_)
            require(slot.pending(), "No pending query");
        auto start = now();
        slot.prep_start = start;
        slot.pack_ms = slot.quant_ms = slot.wait_start = slot.wait_end = 0;
        slot.stride = 0;
        slot.probes = 0;
        slot.dim = data_.dim;
        slot.lanes.clear();
        for (size_t i = 0; i < slot.states.size(); ++i) {
            auto &s = slot.states[i];
            if (s.done)
                continue;
            slot.lanes.push_back(i);
            if (direct_)
                continue;
            slot.probes = std::max(slot.probes, s.target - s.probed);
            uint32_t n = 0;
            for (uint32_t t = s.probed; t < s.target; ++t)
                n += data_.count(s.routed[t].second);
            slot.stride = std::max(slot.stride, n);
        }
        if (direct_) {
            slot.prep_end = now();
            stats_.prep_ms += slot.prep_end - start;
            return;
        }
        slot.stride = std::max(1u, slot.stride);
        auto lanes = slot.lanes.size();
        slot.q = slot.q_store.resize<uint8_t>(lanes * slot.probes * slot.dim);
        if (clip_offset_)
            slot.clipped_offsets.resize(lanes * slot.probes);
        for (size_t j = 0; j < lanes; ++j) {
            auto &s = slot.states[slot.lanes[j]];
            auto *q = queries_.row<float>(s.qid);
            auto *qdest = slot.q + j * slot.probes * slot.dim;

            for (uint32_t t = s.probed; t < s.target; ++t) {
                auto c = s.routed[t].second, n = data_.count(c);
                if (!n)
                    continue;
                double phase = events_on_ ? now() : 0;
                auto *z = qdest + (t - s.probed) * slot.dim;
                auto *mins = data_.min(c);
                auto *inv = data_.inverse_step.data() + size_t(c) * slot.dim;
                float penalty = 0;
                auto *scales = data_.step(c);
                penalty = quantize_query(q, mins, scales, inv, z, slot.dim, clip_offset_);
                if (verify_) {
                    float ref = 0;
                    for (uint32_t d = 0; d < slot.dim; ++d) {
                        float a = (q[d] - mins[d]) * inv[d];
                        require(z[d] == uint8_t(std::max(0.f, std::min(255.f, a)) + .5f), "Query mismatch");
                        if (clip_offset_)
                            ref += std::max(0.f,
                                            std::max(mins[d] - q[d], q[d] - (mins[d] + 255.f * scales[d])));
                    }
                    require(ref == penalty, "Clip penalty mismatch");
                }
                if (clip_offset_)
                    slot.clipped_offsets[j * slot.probes + t - s.probed] = penalty;
                if (events_on_) {
                    auto t1 = now();
                    slot.quant_ms += t1 - phase;
                    phase = t1;
                }
            }
        }
        slot.prep_end = now();
        stats_.prep_ms += slot.prep_end - start;
    }

    Call compute(Slot &slot) const {
        Call out;
        out.begin = now();
        out.end = out.begin;
        return out;
    }

    uint32_t hits(const Ids &ids, const uint32_t *gt) const {
        uint32_t hit = 0;
        for (auto id : ids)
            if (id != invalid)
                hit += (std::find(gt, gt + topk, id) != gt + topk);
        return hit;
    }

    Ids rerank(State &s, double &select_ms, double &fine_ms, double &topk_ms) {
        double phase = events_on_ ? now() : 0;
        const auto *q = queries_.row<float>(s.qid);

        size_t k = std::min(s.scores.size(), std::max<size_t>(topk, (s.scores.size() + 4) / 5));
        auto less = [&](const Item &a, const Item &b) {
            return a.score != b.score ? a.score < b.score : data_.ids[a.row] < data_.ids[b.row];
        };
        select_in_scan_order(s.scores, selected_, k, less);
        if (verify_) {
            auto ref = s.scores;
            std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), less);
            std::vector<Item> picked(selected_.begin(), selected_.begin() + k);
            std::sort(picked.begin(), picked.end(), less);
            for (size_t j = 0; j < k; ++j)
                require(picked[j].row == ref[j].row, "Selection mismatch");
        }
        if (trace_diag_ || audit_on_) {
            const auto *gt = truth_.row<uint32_t>(s.qid);
            s.routed_hits = 0;
            s.coarse_hits = 0;
            s.coarse_truth_mask = 0;
            for (uint32_t i = 0; i < topk; ++i)
                if (gt[i] < data_.n) {
                    uint32_t cid = cluster_by_id_[gt[i]];
                    s.routed_hits += std::any_of(s.routed.begin(), s.routed.begin() + s.target,
                                                 [&](const auto &a) { return a.second == cid; });
                }
            for (size_t i = 0; i < k; ++i) {
                const auto *found = std::find(gt, gt + topk, data_.ids[selected_[i].row]);
                if (found != gt + topk) {
                    ++s.coarse_hits;
                    s.coarse_truth_mask |= 1u << (found - gt);
                }
            }
        }
        if (events_on_) {
            auto t = now();
            select_ms += t - phase;
            phase = t;
        }
        for (size_t i = 0; i < k; ++i) {
            if (i + 8 < k) {
                auto *p = data_.code(selected_[i + 8].row);
                __builtin_prefetch(p, 0, 3);
                if (data_.dim > 64)
                    __builtin_prefetch(p + 64, 0, 3);
                if (data_.dim > 128)
                    __builtin_prefetch(p + 128, 0, 3);
            }
            auto &x = selected_[i];
            x.score = fine_l2(q, data_.code(x.row), data_.min(x.cluster), data_.step(x.cluster), data_.dim);
        }
        s.reranked += k;
        stats_.reranked += k;
        if (events_on_) {
            auto t = now();
            fine_ms += t - phase;
            phase = t;
        }
        auto count = std::min<size_t>(k, topk);
        std::partial_sort(selected_.begin(), selected_.begin() + count, selected_.begin() + k, less);
        Ids result;
        result.fill(invalid);
        for (size_t i = 0; i < count; ++i)
            result[i] = data_.ids[selected_[i].row];
        if (events_on_)
            topk_ms += now() - phase;
        return result;
    }

    void post(Slot &slot, const Call &response) {
        if (response.code)
            throw std::runtime_error("DSP RPC failed: " + std::to_string(response.code));
        auto start = now();
        double score_ms = 0, select_ms = 0, fine_ms = 0, topk_ms = 0;
        if (dsp_) {
            stats_.rpc_ms += response.ms;
            stats_.hvx_ms += response.profile[0] / 1000.;
            stats_.dsp_rounds++;
            stats_.dsp_workers += response.profile[1];
            stats_.dsp_lanes += response.profile[2];
            stats_.dsp_vectors += response.profile[3];
        }
        uint64_t new_items = 0;
        for (size_t i = 0; i < slot.lanes.size(); ++i) {
            auto &s = slot.states[slot.lanes[i]];
            double phase = events_on_ ? now() : 0;
            if (!direct_) {
                size_t total = s.scores.size();
                for (uint32_t t = s.probed; t < s.target; ++t)
                    total += data_.count(s.routed[t].second);
                if (total > s.scores.capacity())
                    s.scores.reserve(std::max(total, 2 * s.scores.capacity()));
            }
            for (uint32_t t = s.probed; t < s.target; ++t) {
                auto c = s.routed[t].second;
                auto n = data_.count(c);
                auto row = data_.offsets[c];
                if (direct_) {
                    const auto *q = queries_.row<float>(s.qid);
                    auto less = [&](const Item &a, const Item &b) {
                        return a.score != b.score ? a.score < b.score : data_.ids[a.row] < data_.ids[b.row];
                    };
                    for (uint32_t j = 0; j < n; ++j) {
                        Item item{row + j, c,
                                  fine_l2(q, data_.code(row + j), data_.min(c), data_.step(c), data_.dim)};
                        if (s.scores.size() < topk) {
                            s.scores.push_back(item);
                            std::push_heap(s.scores.begin(), s.scores.end(), less);
                        } else if (less(item, s.scores.front())) {
                            std::pop_heap(s.scores.begin(), s.scores.end(), less);
                            s.scores.back() = item;
                            std::push_heap(s.scores.begin(), s.scores.end(), less);
                        }
                    }
                    s.reranked += n;
                    stats_.reranked += n;
                    new_items += n;
                    s.scanned += n;
                    continue;
                }
                auto *q = slot.q + (i * slot.probes + t - s.probed) * slot.dim;
                if (!n)
                    continue;
                const float *step = data_.step(c);
                float penalty = clip_offset_ ? slot.clipped_offsets[i * slot.probes + t - s.probed] : 0.f;
                auto start_idx = s.scores.size();
                auto code = data_.code(row);
                switch (slot.dim) {
                case 128:
                    score_rows<128>(q, code, step, row, c, n, penalty, s.scores);
                    break;
                case 300:
                    score_rows<300>(q, code, step, row, c, n, penalty, s.scores);
                    break;
                case 420:
                    score_rows<420>(q, code, step, row, c, n, penalty, s.scores);
                    break;
                case 960:
                    score_rows<960>(q, code, step, row, c, n, penalty, s.scores);
                    break;
                default:
                    for (uint32_t j = 0; j < n; ++j)
                        s.scores.push_back(
                            {row + j, c, weighted_neon(q, data_.code(row + j), step, slot.dim) + penalty});
                }
                if (verify_)
                    for (uint32_t j = 0; j < n; ++j) {
                        float ref = weighted_neon(q, data_.code(row + j), step, slot.dim) + penalty;
                        const auto &item = s.scores[start_idx + j];
                        require(item.row == row + j && item.cluster == c && item.score == ref,
                                "Fused score mismatch");
                    }
                new_items += n;
                s.scanned += n;
            }
            if (events_on_)
                score_ms += now() - phase;
            Ids ranked;
            if (direct_) {
                auto items = s.scores;
                std::sort_heap(items.begin(), items.end(), [&](const Item &a, const Item &b) {
                    return a.score != b.score ? a.score < b.score : data_.ids[a.row] < data_.ids[b.row];
                });
                ranked.fill(invalid);
                for (size_t k = 0; k < items.size(); ++k)
                    ranked[k] = data_.ids[items[k].row];
            } else
                ranked = rerank(s, select_ms, fine_ms, topk_ms);
            const auto *truth = truth_.row<uint32_t>(s.qid);
            uint32_t overlap = 0;
            for (auto id : ranked)
                if (id != invalid)
                    overlap += std::find(s.ids.begin(), s.ids.end(), id) != s.ids.end();
            s.stable = s.rounds > 0 && double(overlap) / topk >= policy_.eta ? s.stable + 1 : 0;
            s.rounds++;
            s.ids = ranked;
            s.probed = s.target;
            if (trace_f_.is_open()) {
                trace_f_ << s.qid << ',' << s.cv << ',' << s.probed << ',' << s.scanned << ','
                         << hits(s.ids, truth) << ',' << (s.ids[0] == truth[0]);
                for (auto id : s.ids)
                    trace_f_ << ',' << id;
                if (trace_diag_)
                    trace_f_ << ',' << s.routed_hits << ',' << s.coarse_hits;
                trace_f_ << '\n';
            }
            if (s.probed == s.maximum || (!trace_ && s.stable >= policy_.consecutive)) {
                s.done = true;
                s.stop = s.probed == s.maximum ? "max" : "stable";
                s.latency_ms = now() - s.begin_ms;
                if (audit_on_)
                    for (uint32_t i = 0; i < topk; ++i) {
                        uint32_t label = truth[i];
                        require(label < data_.n, "Audit truth ID out of range");
                        uint32_t c = cluster_by_id_[label];
                        auto it = std::find_if(s.routed.begin(), s.routed.end(),
                                               [&](const auto &p) { return p.second == c; });
                        uint32_t rank = it == s.routed.end() ? 0 : uint32_t(it - s.routed.begin()) + 1;
                        bool found = std::find(s.ids.begin(), s.ids.end(), label) != s.ids.end();
                        const char *stage = found ? "returned"
                                                  : (!rank || rank > s.probed)
                                                        ? "cluster_not_probed"
                                                        : !(s.coarse_truth_mask & (1u << i))
                                                              ? "coarse_rejected"
                                                              : "rerank_rejected";
                        audit_f_ << s.qid << ',' << i + 1 << ',' << label << ',' << c << ',' << rank << ','
                                 << s.probed << ',' << stage << '\n';
                    }
                if (!trace_) {
                    Metadata m{s.qid,
                               s.intervals,
                               s.probed,
                               s.rounds,
                               s.cv,
                               s.latency_ms,
                               s.scanned,
                               s.reranked,
                               hits(s.ids, truth),
                               uint32_t(s.ids[0] == truth[0]),
                               s.stop,
                               s.ids};
                    if (centroid_truth_) {
                        const auto *gt = centroid_truth_->row<uint32_t>(s.qid);
                        for (uint32_t j = 0; j < s.probed; ++j) {
                            bool hit = std::find(gt, gt + topk, s.routed[j].second) != gt + topk;
                            m.centroid_hits += j < topk && hit;
                            m.centroid_coverage += hit;
                        }
                    }
                    results_.push_back(m);
                }
            } else {
                s.target = std::min(s.maximum, s.target + s.step);
            }
        }
        stats_.scanned += new_items;
        if (dsp_)
            require(response.profile[3] == new_items, "DSP candidate count differs from host");
        double end = now();
        stats_.cpu_post_ms += end - start;
        if (events_on_)
            event_f_ << slot.sequence << ',' << slot.states.front().qid << ',' << slot.lanes.size() << ','
                     << new_items << ',' << slot.route_start << ',' << slot.route_end << ','
                     << slot.prep_start << ',' << slot.prep_end << ',' << slot.pack_ms << ','
                     << slot.quant_ms << ',' << slot.submit << ',' << response.begin << ',' << response.end
                     << ',' << (dsp_ ? response.profile[0] / 1000. : 0.) << ',' << slot.wait_start << ','
                     << slot.wait_end << ',' << start << ',' << end << ',' << score_ms << ',' << select_ms
                     << ',' << fine_ms << ',' << topk_ms << '\n';
    }

    void search(uint32_t begin, uint32_t count) {
        const uint32_t end = begin + count;
        uint32_t next = begin;
        const int limit = pipeline_ ? 2 : 1;
        int active = -1;
        std::future<Call> pending;
        while (next < end || active >= 0 || slots_[0]->pending() || (pipeline_ && slots_[1]->pending())) {
            int avail = -1;
            for (int i = 0; i < limit; ++i)
                if (i != active && slots_[i]->pending()) {
                    avail = i;
                    break;
                }
            if (avail < 0 && next < end)
                for (int i = 0; i < limit; ++i)
                    if (i != active) {
                        auto high = std::min(next + batch_, end);
                        start_slot(*slots_[i], next, high);
                        next = high;
                        avail = i;
                        break;
                    }
            if (avail >= 0)
                prepare(*slots_[avail]);
            int completed = active;
            Call old;
            if (completed >= 0) {
                auto start = now();
                old = pending.get();
                auto end_wait = now();
                slots_[completed]->wait_start = start;
                slots_[completed]->wait_end = end_wait;
                stats_.wait_ms += end_wait - start;
                active = -1;
            }
            if (avail >= 0) {
                slots_[avail]->sequence = ++next_event_;
                slots_[avail]->submit = now();
                if (pipeline_) {
                    pending =
                        std::async(std::launch::async, [this, avail] { return compute(*slots_[avail]); });
                    active = avail;
                } else {
                    post(*slots_[avail], compute(*slots_[avail]));
                }
            }
            if (completed >= 0)
                post(*slots_[completed], old);
        }
    }

    void detail(const std::string &path) const {
        if (path.empty())
            return;
        std::ofstream f(path);
        require(bool(f), "Cannot write query details");
        f << "qid,cv,bin,probes,rounds,stop,scanned,reranked,hits10,hit1,response_ms";
        for (uint32_t i = 0; i < topk; ++i)
            f << ",id" << i;
        if (centroid_truth_)
            f << ",centroid_hits10,centroid_top10_in_probes";
        f << '\n' << std::setprecision(10);
        for (auto &x : results_) {
            f << x.qid << ',' << x.cv << ',' << x.bin << ',' << x.clusters << ',' << x.rounds << ','
              << x.stop << ',' << x.scanned << ',' << x.reranked << ',' << x.hits << ',' << x.r1 << ','
              << x.response_ms;
            for (auto id : x.ids)
                f << ',' << id;
            if (centroid_truth_)
                f << ',' << x.centroid_hits << ',' << x.centroid_coverage;
            f << '\n';
        }
    }

  public:
    explicit Engine(remote_handle64 h)
        : handle_(h), router_(env("CALC_PAPER_ROUTE")), data_(env("CALC_PAPER_SQ")),
          queries_(env("CALC_EXP_QUERY_FILE")), truth_(env("CALC_EXP_GT_FILE")) {
        require(queries_.dim == data_.dim && router_.dim == data_.dim && router_.n == data_.clusters &&
                    truth_.dim >= topk,
                "Mismatched query/ground truth/index dimensions");
        auto center_gt = env("CALC_PAPER_CENTROID_TRUTH");
        if (!center_gt.empty()) {
            centroid_truth_ = std::make_unique<Rows>(center_gt);
            require(centroid_truth_->dim == topk && centroid_truth_->n == queries_.n,
                    "Centroid truth must be top-10 for every query");
        }
        auto mode = env("CALC_PAPER_MODE", "double");
        require(mode == "double" || mode == "serial" || mode == "cpu", "Unknown paper mode");
        dsp_ = mode != "cpu";
        pipeline_ = mode == "double";
#if 1
        require(!dsp_, "Android DSP is not available on the host");
#endif
        verify_ = uint_env("CALC_PAPER_VERIFY_ABSDIFF", 0) != 0;
        prefetch_ = uint_env("CALC_PAPER_PREFETCH", 1) != 0;
        direct_ = uint_env("CALC_PAPER_DIRECT", 0) != 0;
        require(!direct_ || (!dsp_ && !verify_),
                "Direct SQ8 L2 needs CPU mode without absdiff verification");
        auto tracepath = env("CALC_PAPER_TRACE");
        trace_ = !tracepath.empty();
        trace_diag_ = trace_ && uint_env("CALC_PAPER_TRACE_DIAG", 0) != 0;

        clip_offset_ = uint_env("CALC_PAPER_CLIP_OFFSET", 0) != 0;
        auto audit_path = env("CALC_PAPER_AUDIT_NEIGHBORS");
        audit_on_ = !audit_path.empty();
        require(!direct_ || (!audit_on_ && !trace_diag_),
                "Weighted stage audit requires the weighted path");
        if (trace_diag_ || audit_on_) {
            cluster_by_id_.resize(data_.n);
            for (uint32_t cid = 0; cid < data_.clusters; ++cid)
                for (uint32_t index = data_.offsets[cid]; index < data_.offsets[cid + 1]; ++index)
                    cluster_by_id_[data_.ids[index]] = cid;
        }
        if (trace_) {
            uint32_t step = uint_env("CALC_PAPER_TRACE_STEP", 0);
            uint32_t max = uint_env("CALC_PAPER_TRACE_MAX", 0);
            require(step > 0 && max >= step && max % step == 0, "Trace needs positive divisible budgets");
            policy_.ef = uint_env("CALC_PAPER_EF", max);
            policy_.route_count = std::max(policy_.r, max);
            policy_.bins.push_back({1e30, step, step, max});
            trace_f_.open(tracepath);
            require(bool(trace_f_), "Cannot write trace");
            trace_f_ << "qid,cv,probes,scanned,hits10,hit1";
            for (uint32_t i = 0; i < topk; ++i)
                trace_f_ << ",id" << i;
            if (trace_diag_)
                trace_f_ << ",routed_hits,coarse_hits";
            trace_f_ << '\n' << std::setprecision(10);
        } else {
            policy_.read(env("CALC_PAPER_CV"));
        }
        const uint32_t total = std::min(queries_.n, truth_.n);
        qbegin_ = uint_env("CALC_EXP_QUERY_OFFSET", 0);
        require(qbegin_ < total, "Query offset is out of range");
        size_ = uint_env("CALC_EXP_QUERY_LIMIT", total - qbegin_);
        warm_ = uint_env("CALC_EXP_WARMUP_QUERIES", 0);
        batch_ = uint_env("CALC_EXP_BATCH_SIZE", 4);
        require(size_ > 0 && size_ <= total - qbegin_ && warm_ <= qbegin_ && batch_ > 0 && batch_ <= 32 &&
                    (!trace_ || warm_ == 0),
                "Bad query or batch settings");
        slots_[0] = std::make_unique<Slot>(dsp_);
        if (pipeline_)
            slots_[1] = std::make_unique<Slot>(dsp_);
    }

    void run() {
        if (warm_) {
            search(0, warm_);
            results_.clear();
            require(!slots_[0]->pending() && (!pipeline_ || !slots_[1]->pending()), "Warmup still pending");
        }
        stats_ = {};
        next_event_ = 0;
        if (audit_on_) {
            audit_f_.open(env("CALC_PAPER_AUDIT_NEIGHBORS"));
            require(bool(audit_f_), "Cannot write neighbor audit");
            audit_f_ << "qid,truth_rank,truth_id,cluster,route_rank,probes,stage\n";
        }
        auto eventpath = env("CALC_PAPER_BATCH_EVENTS");
        events_on_ = !eventpath.empty();
        if (events_on_) {
            event_f_.open(eventpath);
            require(bool(event_f_), "Cannot write batch events");
            event_f_
                << "batch_id,first_qid,active_queries,vectors,route_start,route_end,prep_start,prep_end,"
                   "read_pack_ms,quant_ms,submit,rpc_start,rpc_end,dsp_worker_ms,wait_start,wait_end,"
                   "post_start,post_end,weighted_ms,selection_ms,l2_ms,topk_ms\n"
                << std::fixed << std::setprecision(6);
        }
        std::ofstream reset("/proc/self/clear_refs");
        reset << "5\n";
        reset.close();
        int reset_ok = reset.good();
        int64_t before = proc("/proc/self/io", "read_bytes:");
        double t = now();
        search(qbegin_, size_);
        double end = now();
        double wall = end - t;
        if (events_on_ || uint_env("CALC_PAPER_ENERGY_WINDOW", 0))
            std::cout << std::fixed << std::setprecision(6) << "MOBILEVEC_QUERY_WINDOW," << t << ',' << end
                      << ',' << size_ << '\n';
        auto after = proc("/proc/self/io", "read_bytes:");
        auto rss = reset_ok ? proc("/proc/self/status", "VmHWM:") : -1;
        if (trace_)
            return;
        require(results_.size() == size_, "Incomplete evaluation");
        std::sort(results_.begin(), results_.end(), [](auto &a, auto &b) { return a.qid < b.qid; });
        detail(env("CALC_PAPER_DETAILS"));
        uint64_t total_hits = 0, total1 = 0, nprobes = 0, nrounds = 0, stable = 0, centroid_hits = 0,
                 centroid_coverage = 0;
        double all_ms = 0;
        std::vector<double> latencies;
        for (const auto &x : results_) {
            total_hits += x.hits;
            total1 += x.r1;
            nprobes += x.clusters;
            nrounds += x.rounds;
            all_ms += x.response_ms;
            centroid_hits += x.centroid_hits;
            centroid_coverage += x.centroid_coverage;
            stable += std::strcmp(x.stop, "stable") == 0;
            latencies.push_back(x.response_ms);
        }
        std::sort(latencies.begin(), latencies.end());
        auto pct = [&](double p) { return latencies[size_t(std::ceil(p * latencies.size())) - 1]; };
        std::cout << std::fixed << std::setprecision(8) << "MOBILEVEC_PAPER,"
                  << "mode=" << (pipeline_ ? "double" : dsp_ ? "serial" : "cpu") << ",queries=" << size_
                  << ",offset=" << qbegin_ << ",warmup=" << warm_ << ",batch=" << batch_
                  << ",dim=" << data_.dim << ",r1=" << double(total1) / size_
                  << ",r10=" << double(total_hits) / (size_ * topk)
                  << ",mean_response_ms=" << all_ms / size_ << ",p50_response_ms=" << pct(.50)
                  << ",p95_response_ms=" << pct(.95) << ",p99_response_ms=" << pct(.99)
                  << ",wall_ms=" << wall << ",amortized_ms=" << wall / size_
                  << ",qps=" << size_ * 1000. / wall
                  << ",index_bytes=" << router_.map.size + data_.map.size + policy_.bytes
                  << ",route_bytes=" << router_.map.size << ",payload_bytes=" << data_.map.size
                  << ",cv_bytes=" << policy_.bytes << ",rss_kib=" << rss << ",rss_reset=" << reset_ok
                  << ",physical_read_bytes=" << (before >= 0 && after >= before ? after - before : -1)
                  << ",route_pq_code_bytes_per_q=" << double(stats_.code_reads) / size_
                  << ",route_float32_bytes_per_q=" << double(stats_.flat_center_reads) / size_
                  << ",route_book_bytes_per_q=" << (router_.m ? router_.dim * 1024ull : 0)
                  << ",route_graph_bytes_per_q=" << double(stats_.adj_bytes) / size_
                  << ",scan_sq_bytes_per_q=" << double(stats_.scanned * data_.dim) / size_
                  << ",rerank_sq_bytes_per_q=" << double(stats_.reranked * data_.dim) / size_
                  << ",avg_probes=" << double(nprobes) / size_ << ",avg_rounds=" << double(nrounds) / size_
                  << ",stable_queries=" << stable << ",routed_candidates=" << policy_.route_count
                  << ",ef_search=" << policy_.ef << ",route_ms=" << stats_.route_ms
                  << ",prep_ms=" << stats_.prep_ms << ",rpc_ms=" << stats_.rpc_ms
                  << ",hvx_ms=" << stats_.hvx_ms << ",cpu_post_ms=" << stats_.cpu_post_ms
                  << ",dsp_wait_ms=" << stats_.wait_ms << ",dsp_batches=" << stats_.dsp_rounds
                  << ",dsp_queries=" << stats_.dsp_lanes << ",dsp_candidates=" << stats_.dsp_vectors
                  << ",clip_offset=" << clip_offset_ << ",direct_l2=" << direct_
                  << ",prefetch=" << (dsp_ && prefetch_) << ",dsp_avg_workers="
                  << (stats_.dsp_rounds ? double(stats_.dsp_workers) / stats_.dsp_rounds : 0);
        if (centroid_truth_)
            std::cout << ",centroid_r10=" << double(centroid_hits) / (size_ * topk)
                      << ",centroid_top10_coverage=" << double(centroid_coverage) / (size_ * topk);
        std::cout << '\n';
    }
};
}

extern "C" int mobilevec_paper_run(remote_handle64 handle) {
    try {
        mobilevec::Engine engine(handle);
        engine.run();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "MOBILEVEC_ERROR " << e.what() << '\n';
        return 1;
    }
}

#if 1
int main() {
    return mobilevec_paper_run(0);
}
#endif
