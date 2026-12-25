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
#if defined(__ANDROID__)
#include "calculator.h"
#include "rpcmem.h"
#else
using remote_handle64 = uint64_t;
#endif

#include "shard_layout.hpp"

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
    uint64_t dsp_shards = 0, dsp_all_workers_used_batches = 0, dsp_max_shards_per_worker = 0;
    uint64_t dsp_sum_worker_us = 0, dsp_critical_worker_us = 0;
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
#if defined(__ANDROID__)
        if (shared_)
            rpcmem_free(data_);
        else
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
#if defined(__ANDROID__)
            if (shared_)
                data_ = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size);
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
    ShardLayout layout;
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

class Engine {
    remote_handle64 handle_;
    Router router_;
    Payload data_;
    Rows queries_, truth_;
    std::unique_ptr<Rows> centroid_truth_;
    Policy policy_;
    uint32_t batch_, max_shards_ = 1;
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
        require(slot.lanes.size() == 1, "Shards require a single active query");
        const uint32_t unpadded = slot.stride;
        slot.layout = ShardLayout::make(unpadded, max_shards_);
        slot.stride = slot.layout.width * slot.layout.rows;
        auto lanes = slot.lanes.size();
        slot.q = slot.q_store.resize<uint8_t>(size_t(slot.layout.rows) * slot.probes * slot.dim);
        slot.v = slot.v_store.resize<uint8_t>(lanes * slot.stride * slot.dim);
        slot.diff = slot.diff_store.resize<uint8_t>(lanes * slot.stride * slot.dim);
        slot.sizes = slot.sizes_store.resize<int32_t>(size_t(slot.layout.rows) * slot.probes);
        std::fill(slot.sizes, slot.sizes + size_t(slot.layout.rows) * slot.probes, 0);
        if (clip_offset_)
            slot.clipped_offsets.resize(lanes * slot.probes);
        for (size_t j = 0; j < lanes; ++j) {
            auto &s = slot.states[slot.lanes[j]];
            auto *q = queries_.row<float>(s.qid);
            auto *qdest = slot.q + j * slot.probes * slot.dim;
            auto *dest = slot.v + j * slot.stride * slot.dim;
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
                for (uint32_t d = 0; d < slot.dim; ++d) {
                    float a = (q[d] - mins[d]) * inv[d];
                    z[d] = uint8_t(std::max(0.f, std::min(255.f, a)) + .5f);
                    if (clip_offset_)
                        penalty +=
                            std::max(0.f, std::max(mins[d] - q[d], q[d] - (mins[d] + 255.f * scales[d])));
                }
                if (clip_offset_)
                    slot.clipped_offsets[j * slot.probes + t - s.probed] = penalty;
                if (events_on_) {
                    auto t1 = now();
                    slot.quant_ms += t1 - phase;
                    phase = t1;
                }
                size_t bytes = size_t(n) * slot.dim;
                std::memcpy(dest, data_.code(data_.offsets[c]), bytes);
                dest += bytes;
                slot.layout.add(t - s.probed, n, slot.probes, slot.dim, slot.q, slot.sizes);
                if (events_on_)
                    slot.pack_ms += now() - phase;
            }
        }
        require(slot.layout.used == unpadded, "DSP shard size mismatch");
        slot.prep_end = now();
        stats_.prep_ms += slot.prep_end - start;
    }

    Call compute(Slot &slot) const {
        Call out;
        out.begin = now();
        if (direct_) {
            out.end = out.begin;
            return out;
        }
#if defined(__ANDROID__)
        if (dsp_) {
            int32_t n = slot.layout.rows, s = slot.probes, v = slot.layout.width, d = slot.dim;

            out.code = calculator_compute_distances_all_queries_hvx_profiled(
                handle_, d, reinterpret_cast<int8_t *>(slot.q), n * s * d,
                reinterpret_cast<int8_t *>(slot.v), n * v * d, reinterpret_cast<int8_t *>(slot.diff),
                n * v * d, slot.sizes, n * s, reinterpret_cast<uint64 *>(out.profile.data()),
                out.profile.size(), n, s, v, 2 + int(prefetch_));
        } else
#endif
            for (size_t i = 0; i < slot.lanes.size(); ++i) {
                auto *v = slot.v + i * slot.stride * slot.dim;
                auto *diff = slot.diff + i * slot.stride * slot.dim;
                for (uint32_t a = 0; a < slot.probes; ++a) {
                    auto *q = slot.q + (i * slot.probes + a) * slot.dim;
                    int32_t n = slot.sizes[i * slot.probes + a];
                    for (int32_t k = 0; k < n; ++k, v += slot.dim, diff += slot.dim) {
                        for (uint32_t t = 0; t < slot.dim; ++t)
                            diff[t] = uint8_t(std::abs(int(q[t]) - int(v[t])));
                    }
                }
            }
        out.end = now();
        out.ms = out.end - out.begin;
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

        selected_ = s.scores;
        size_t k = std::min(selected_.size(), std::max<size_t>(topk, (selected_.size() + 4) / 5));
        auto less = [&](const Item &a, const Item &b) {
            return a.score != b.score ? a.score < b.score : data_.ids[a.row] < data_.ids[b.row];
        };
        if (k < selected_.size())
            std::nth_element(selected_.begin(), selected_.begin() + k, selected_.end(), less);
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
            require(response.profile[2] == slot.layout.rows, "DSP shard count differs from host");

            stats_.dsp_lanes += slot.lanes.size();
            stats_.dsp_vectors += response.profile[3];
            stats_.dsp_shards += response.profile[2];
            stats_.dsp_all_workers_used_batches += response.profile[5] > 0;
            stats_.dsp_max_shards_per_worker =
                std::max(stats_.dsp_max_shards_per_worker, response.profile[6]);
            stats_.dsp_sum_worker_us += response.profile[10];
            stats_.dsp_critical_worker_us += response.profile[9];
        }
        uint64_t new_items = 0;
        for (size_t i = 0; i < slot.lanes.size(); ++i) {
            auto &s = slot.states[slot.lanes[i]];
            double phase = events_on_ ? now() : 0;
            auto *diff = direct_ ? nullptr : slot.diff + i * slot.stride * slot.dim;
            auto *v = direct_ ? nullptr : slot.v + i * slot.stride * slot.dim;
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
                if (s.scores.capacity() < s.scores.size() + n) {
                    auto desired = std::max(s.scores.size() + n, 2 * s.scores.capacity());
                    s.scores.reserve(desired);
                }
                const float *step = data_.step(c);
                float penalty = clip_offset_ ? slot.clipped_offsets[i * slot.probes + t - s.probed] : 0.f;
                for (uint32_t j = 0; j < n; ++j, diff += slot.dim, v += slot.dim) {
                    if (verify_)
                        for (uint32_t d = 0; d < slot.dim; ++d)
                            require(diff[d] == uint8_t(std::abs(int(q[d]) - int(v[d]))),
                                    "HVX unsigned absdiff mismatch");
                    s.scores.push_back({row + j, c, weighted(diff, step, slot.dim) + penalty});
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
#if !defined(__ANDROID__)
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
        batch_ = uint_env("CALC_EXP_BATCH_SIZE", 1);
        require(batch_ == 1 && dsp_, "Single-query DSP variant expects B=1 and serial or double");
        max_shards_ = uint_env("CALC_PAPER_DSP_SHARDS", 4);
        require(max_shards_ >= 1 && max_shards_ <= 4, "DSP shard count out of range");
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
                  << ",dsp_max_shards=" << max_shards_ << ",dsp_shards=" << stats_.dsp_shards
                  << ",dsp_all_workers_used_batches=" << stats_.dsp_all_workers_used_batches
                  << ",dsp_max_shards_per_worker=" << stats_.dsp_max_shards_per_worker
                  << ",dsp_sum_worker_us=" << stats_.dsp_sum_worker_us
                  << ",dsp_critical_worker_us=" << stats_.dsp_critical_worker_us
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

#if !defined(__ANDROID__)
int main() {
    return mobilevec_paper_run(0);
}
#endif
