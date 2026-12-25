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
    uint64_t reuse = 0, refined = 0, considered = 0, verified = 0;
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

class Engine {
    remote_handle64 handle_;

    std::vector<uint8_t> hi_, lo_, cq_;
    std::vector<float> multiplier_, err_, clip_, scratch_;
    std::vector<Item> middle_;

    std::vector<float> highs_, binwork_, guard_;
    static inline uint32_t binidx(float x) {
        uint32_t u;
        std::memcpy(&u, &x, 4);
        return (u >> 19) & 4095;
    }
    float kth(const std::vector<float> &values, const uint32_t *counts, size_t k) {
        uint32_t b = 0;
        while (k > counts[b])
            k -= counts[b++];
        binwork_.resize(values.size());
        size_t j = 0;
        for (auto x : values) {
            binwork_[j] = x;
            j += binidx(x) == b;
        }
        require(j == counts[b], "Bad histogram count");
        std::nth_element(binwork_.begin(), binwork_.begin() + k - 1, binwork_.begin() + j);
        return binwork_[k - 1];
    }
    struct Memo {
        uint32_t key = 0;
        float l2 = 0;
    };
    std::vector<Memo> memo_;
    void init_bounds() {
        const auto D = data_.dim;
        const size_t n = size_t(data_.clusters) * D;
        require(D <= 1024 && batch_ == 1 && !pipeline_ && !direct_ && clip_offset_,
                "Fixed test protocol only");
        hi_.resize(n);
        lo_.resize(n);
        cq_.resize(n);
        multiplier_.resize(data_.clusters);
        err_.resize(data_.clusters);
        clip_.resize(data_.clusters);
        memo_.resize(data_.n);
        guard_.resize(data_.clusters);
        for (uint32_t c = 0; c < data_.clusters; c++) {
            const auto *step = data_.step(c);
            float scale = *std::max_element(step, step + D) / 65535.f;
            require(scale > 1e-32f && scale < 1e19f, "Unsupported SQ8 scales");
            multiplier_[c] = scale;
            double quant = 0, sum = 0;
            for (uint32_t j = 0; j < D; j++) {
                unsigned x = std::min(65535u, unsigned(double(step[j]) / double(scale) + 0.5));
                hi_[size_t(c) * D + j] = uint8_t(x >> 8);
                lo_[size_t(c) * D + j] = uint8_t(x);
                quant += std::abs(double(step[j]) - double(scale) * x);
                sum += double(step[j]);
            }

            err_[c] = float(255. * (quant + 0.000032 * sum) + 1e-25);
        }
    }
    static inline float udot_distance(const uint8_t *q, const uint8_t *v, const uint8_t *hi,
                                      const uint8_t *lo, uint32_t d, float scale) {
        uint32x4_t upper{}, lower{};
        uint32_t j = 0;
        for (; j + 16 <= d; j += 16) {
            auto diff = vabdq_u8(vld1q_u8(q + j), vld1q_u8(v + j));
            upper = vdotq_u32(upper, diff, vld1q_u8(hi + j));
            lower = vdotq_u32(lower, diff, vld1q_u8(lo + j));
        }
        uint32_t a = vaddvq_u32(upper), b = vaddvq_u32(lower);
        if (j < d) {
            uint8x16_t qtail{}, vtail{}, htail{}, ltail{};

            uint32_t rem = d - j;
            if (rem >= 8) {
                qtail = vcombine_u8(vld1_u8(q + j), vdup_n_u8(0));
                vtail = vcombine_u8(vld1_u8(v + j), vdup_n_u8(0));
                htail = vcombine_u8(vld1_u8(hi + j), vdup_n_u8(0));
                ltail = vcombine_u8(vld1_u8(lo + j), vdup_n_u8(0));
                auto diff = vabdq_u8(qtail, vtail);
                a += vaddvq_u32(vdotq_u32(vdupq_n_u32(0), diff, htail));
                b += vaddvq_u32(vdotq_u32(vdupq_n_u32(0), diff, ltail));
                j += 8;
            }
            for (; j < d; j++) {
                auto diff = std::abs(int(q[j]) - int(v[j]));
                a += hi[j] * diff;
                b += lo[j] * diff;
            }
        }
        return (float(a) * 256.f + float(b)) * scale;
    }
    float exact(const Item &x) const {
        return weighted_neon(cq_.data() + size_t(x.cluster) * data_.dim, data_.code(x.row),
                             data_.step(x.cluster), data_.dim) +
               clip_[x.cluster];
    }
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

        if (clip_offset_)
            slot.clipped_offsets.resize(lanes * slot.probes);
        for (size_t j = 0; j < lanes; ++j) {
            auto &s = slot.states[slot.lanes[j]];
            auto *q = queries_.row<float>(s.qid);

            for (uint32_t t = s.probed; t < s.target; ++t) {
                auto c = s.routed[t].second, n = data_.count(c);
                if (!n)
                    continue;
                double phase = events_on_ ? now() : 0;
                auto *z = cq_.data() + size_t(c) * slot.dim;
                auto *mins = data_.min(c);
                auto *inv = data_.inverse_step.data() + size_t(c) * slot.dim;
                float penalty = 0;
                auto *scales = data_.step(c);
                for (uint32_t d = 0; d < slot.dim; ++d) {
                    float a = (q[d] - mins[d]) * inv[d];
                    z[d] = uint8_t(std::max(0.f, std::min(255.f, a)) + .5f);
                    if (clip_offset_)
                        penalty +=
                            std::max(0.f, std::max(mins[d] - q[d], q[d] - (mins[d] + 255.f * scales[d])));
                }
                clip_[c] = penalty;
                guard_[c] = 1.01f * (err_[c] + 0.000032f * penalty);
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

        size_t N = s.scores.size();
        const size_t k = std::min(N, std::max<size_t>(topk, (N + 4) / 5));
        auto less = [&](const Item &x, const Item &y) {
            return x.score != y.score ? x.score < y.score : data_.ids[x.row] < data_.ids[y.row];
        };

        scratch_.resize(N);
        highs_.resize(N);
        uint32_t left[4096] = {}, right[4096] = {};
        for (size_t j = 0; j < N; ++j) {
            const auto &x = s.scores[j];
            const float gap = guard_[x.cluster];
            const float lo = std::max(0.f, x.score - gap), hi = x.score + gap;
            scratch_[j] = lo;
            highs_[j] = hi;
            left[binidx(lo)]++;
            right[binidx(hi)]++;
        }
        const float low = kth(scratch_, left, k), high = kth(highs_, right, k);
        require(high >= low, "Invalid kth bounds");
        selected_.clear();
        middle_.clear();
        selected_.reserve(k);
        for (size_t j = 0; j < N; ++j) {
            if (highs_[j] < low)
                selected_.push_back(s.scores[j]);
            else if (scratch_[j] <= high) {
                Item x = s.scores[j];
                x.score = exact(x);
                middle_.push_back(x);
            }
        }
        stats_.considered += N;
        stats_.refined += middle_.size();
        require(selected_.size() <= k && k <= selected_.size() + middle_.size(),
                "Invalid shortlist boundary");
        auto take = k - selected_.size();
        if (take && take < middle_.size())
            std::nth_element(middle_.begin(), middle_.begin() + take, middle_.end(), less);
        selected_.insert(selected_.end(), middle_.begin(), middle_.begin() + take);
        if (verify_) {
            std::vector<Item> full = s.scores;
            for (auto &x : full) {
                float y = exact(x);
                require(std::abs(y - x.score) <= guard_[x.cluster], "FP32 residual exceeds guard");
                x.score = y;
            }
            if (k < N)
                std::nth_element(full.begin(), full.begin() + k, full.end(), less);
            std::vector<uint32_t> actual(k), ref(k);
            for (size_t j = 0; j < k; ++j) {
                actual[j] = selected_[j].row;
                ref[j] = full[j].row;
            }
            std::sort(actual.begin(), actual.end());
            std::sort(ref.begin(), ref.end());
            require(actual == ref, "Shortlist differs from FP32 weights");
            stats_.verified += N;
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
        const bool caching = (s.rounds > 0 || s.target < s.maximum);
        uint64_t hits = 0;
        for (size_t i = 0; i < k; ++i) {
            auto &x = selected_[i];
            if (i + 6 < k)
                __builtin_prefetch(data_.code(selected_[i + 6].row), 0, 1);
            if (caching && memo_[x.row].key == s.qid + 1) {
                ++hits;
                x.score = memo_[x.row].l2;
            } else {
                x.score =
                    fine_l2(q, data_.code(x.row), data_.min(x.cluster), data_.step(x.cluster), data_.dim);
                if (caching)
                    memo_[x.row] = {s.qid + 1, x.score};
            }
        }
        s.reranked += k;
        stats_.reranked += k - hits;
        stats_.reuse += hits;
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
            if (s.scores.capacity() < s.scores.size() + slot.stride)
                s.scores.reserve(std::max<size_t>(s.scores.size() + slot.stride, s.scores.size() * 2));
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
                auto *q = cq_.data() + size_t(c) * slot.dim;
                if (s.scores.capacity() < s.scores.size() + n) {
                    auto desired = std::max(s.scores.size() + n, 2 * s.scores.capacity());
                    s.scores.reserve(desired);
                }
                const auto *hi = hi_.data() + size_t(c) * slot.dim;
                const auto *lo = lo_.data() + size_t(c) * slot.dim;
                const float penalty = clip_[c], mult = multiplier_[c];
                for (uint32_t j = 0; j < n; ++j) {
                    float score = udot_distance(q, data_.code(row + j), hi, lo, slot.dim, mult) + penalty;
                    s.scores.push_back({row + j, c, score});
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
        init_bounds();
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
                  << ",clip_offset=" << clip_offset_ << ",l2_reused=" << stats_.reuse
                  << ",l2_executed=" << stats_.reranked << ",guard_scanned=" << stats_.considered
                  << ",guard_recomputed=" << stats_.refined << ",guard_verified=" << stats_.verified
                  << ",resident_params_bytes="
                  << (hi_.size() + lo_.size() + 2 * multiplier_.size() * sizeof(float))
                  << ",direct_l2=" << direct_ << ",prefetch=" << (dsp_ && prefetch_) << ",dsp_avg_workers="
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
