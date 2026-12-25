#include "mobilevec_paper_index.hpp"
#include "mobilevec_paper_kernels.hpp"
#include "hnswlib.h"
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <shared_mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

using mobilevec::Mapping;
using mobilevec::require;
using mobilevec::Router;
using Clock = std::chrono::steady_clock;
using U = uint32_t;
using V = std::vector<U>;
using F = std::vector<float>;
using K = std::array<U, 10>;
constexpr U missing = UINT32_MAX;
constexpr U step = 8, cells = 16, cap = step * cells, batch = 512;
constexpr float stat_threshold = .018f, route_threshold = .075f;
constexpr double target = .98;

double stamp() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
float l2(const float *a, const float *b, U d) {
    U j = 0;
    float sum = 0;
#if defined(__aarch64__)
    float32x4_t acc[4]{};
    for (; j + 16 <= d; j += 16)
        for (U i = 0; i < 4; ++i) {
            auto v = vsubq_f32(vld1q_f32(a + j + 4 * i), vld1q_f32(b + j + 4 * i));
            acc[i] = vfmaq_f32(acc[i], v, v);
        }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
#endif
#if !defined(__aarch64__)
#pragma omp simd reduction(+ : sum)
#endif
    for (U i = j; i < d; ++i) {
        float z = a[i] - b[i];
        sum += z * z;
    }
    return sum;
}
struct Data {
    struct Round {
        double ratio;
        V erased, added;
        std::vector<K> truth;
    };
    U d, n, nstart, levels, m, ncal, neval;
    F values, qs;
    std::vector<K> original_truth;
    std::vector<Round> rounds;
    const float *row(U id) const { return values.data() + size_t(id) * d; }
    const float *query(U id) const { return qs.data() + size_t(id) * d; }
    Data(const char *raw, const char *query_path, const char *plan) {
        std::ifstream f(plan, std::ios::binary);
        auto rd = [&](auto *x, size_t count) {
            require(bool(f.read(reinterpret_cast<char *>(x), count * sizeof(*x))),
                    "Truncated operation stream");
        };
        U h[10];
        rd(h, 10);
        require(h[0] == 0x3637564d, "Invalid operation stream");
        d = h[1];
        n = h[2];
        nstart = h[3];
        levels = h[4];
        m = h[5];
        ncal = h[6];
        neval = h[7];
        U rows = h[8];
        require(nstart < n && levels >= 7 && levels <= 11 && d % m == 0 && ncal >= 16 && neval > 0,
                "Invalid update dimensions");
        Mapping a(raw);
        const U *header = reinterpret_cast<const U *>(a.bytes);
        bool bbin = a.size == 8 + 4ull * rows * d;
        if (bbin)
            require(header[0] == rows && header[1] == d && a.size == 8 + 4ull * rows * d,
                    "Bad bbin source");
        else
            require(*header == d && a.size == 4ull * rows * (d + 1), "Bad fvecs source");
        V ids(n), query_ids(ncal + neval);
        rd(ids.data(), n);
        rd(query_ids.data(), query_ids.size());
        F shift(d);
        rd(shift.data(), d);
        values.resize(size_t(n) * d);
        for (U i = 0; i < n; ++i) {
            require(ids[i] < rows, "Source ID out of range");
            auto ptr = bbin ? header + 2 + size_t(ids[i]) * d : header + 1 + size_t(ids[i]) * (d + 1);
            if (!bbin)
                require(ptr[-1] == d, "Invalid vector row");
            std::memcpy(values.data() + size_t(i) * d, ptr, d * sizeof(float));
            if (i >= nstart)
                for (U j = 0; j < d; ++j)
                    values[size_t(i) * d + j] += shift[j];
        }
        mobilevec::Rows queries(query_path);
        require(queries.dim == d, "Query dimension mismatch");
        qs.resize(size_t(ncal + neval) * d);
        for (U i = 0; i < ncal + neval; ++i) {
            require(query_ids[i] < queries.n, "Query ID out of range");
            std::copy_n(queries.row<float>(query_ids[i]), d, qs.data() + size_t(i) * d);
        }
        original_truth.resize(ncal + neval);
        for (auto &x : original_truth)
            rd(x.data(), 10);
        U nr;
        rd(&nr, 1);
        require(nr > 0 && nr <= 20, "Bad update round count");
        rounds.resize(nr);
        for (auto &r : rounds) {
            U x[3];
            rd(x, 3);
            r.ratio = x[0] / 10000.;
            r.erased.resize(x[1]);
            r.added.resize(x[2]);
            r.truth.resize(ncal + neval);
            rd(r.erased.data(), r.erased.size());
            rd(r.added.data(), r.added.size());
            for (auto &t : r.truth)
                rd(t.data(), 10);
        }
        require(f.peek() == std::char_traits<char>::eof(), "Unexpected operation suffix");
    }
};

struct PQSpace final : hnswlib::SpaceInterface<float> {
    U d, m, sub;
    F codebook;
    explicit PQSpace(U dim, U parts) : d(dim), m(parts), sub(dim / parts) {}
    size_t record_size() const {
        return (std::max<size_t>(sizeof(const float *) + 1, m + 1) + 7) & ~size_t(7);
    }
    size_t get_data_size() override { return record_size(); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return dist; }
    void *get_dist_func_param() override { return this; }
    const float *word(U s, U k) const { return codebook.data() + size_t(s * 256 + k) * sub; }
    static float dist(const void *aa, const void *bb, const void *ctx) {
        auto *p = static_cast<const PQSpace *>(ctx);
        auto *a = static_cast<const uint8_t *>(aa);
        auto *b = static_cast<const uint8_t *>(bb);
        float out = 0;
        if (b[0])
            std::swap(a, b);
        if (a[0]) {
            const float *lut;
            std::memcpy(&lut, a + 1, sizeof(lut));
            for (U s = 0; s < p->m; ++s)
                out += lut[s * 256 + b[s + 1]];
        } else {
            for (U s = 0; s < p->m; ++s)
                out += l2(p->word(s, a[s + 1]), p->word(s, b[s + 1]), p->sub);
        }
        return out;
    }
    void train(const std::vector<F> &centers) {
        const U n = centers.size();
        require(n >= 128, "PQ requires at least 128 centers");
        codebook.resize(size_t(256) * d);
        for (U s = 0; s < m; ++s) {
            float *b = codebook.data() + size_t(s) * 256 * sub;
            for (U j = 0; j < 256; ++j)
                std::copy_n(centers[j % n].data() + s * sub, sub, b + size_t(j) * sub);

            for (U epoch = 0; epoch < 2 && n > 256; ++epoch) {
                F sum(size_t(256) * sub);
                std::array<U, 256> count{};
                for (const auto &c : centers) {
                    U j = nearest(c.data() + s * sub, s);
                    ++count[j];
                    for (U t = 0; t < sub; ++t)
                        sum[size_t(j) * sub + t] += c[s * sub + t];
                }
                for (U j = 0; j < 256; ++j)
                    if (count[j])
                        for (U t = 0; t < sub; ++t)
                            b[size_t(j) * sub + t] = sum[size_t(j) * sub + t] / count[j];
            }
        }
    }
    U nearest(const float *p, U s) const {
        U best = 0;
        float v = INFINITY;
        for (U k = 0; k < 256; ++k) {
            auto q = l2(p, word(s, k), sub);
            if (q < v) {
                v = q;
                best = k;
            }
        }
        return best;
    }
    std::vector<uint8_t> code(const float *p) {
        std::vector<uint8_t> b(get_data_size());
        for (U s = 0; s < m; ++s)
            b[s + 1] = nearest(p + s * sub, s);
        return b;
    }
    F lut(const float *q) const {
        F a(m * 256);
        for (U s = 0; s < m; ++s)
            for (U j = 0; j < 256; ++j)
                a[s * 256 + j] = l2(q + s * sub, word(s, j), sub);
        return a;
    }
};
using HGraph = hnswlib::HierarchicalNSW<float>;
struct Graph {
    PQSpace pq;
    std::unique_ptr<HGraph> h;
    explicit Graph(U d, U m, U initial, const std::vector<F> &centers) : pq(d, m) {
        pq.train(centers);
        h = std::make_unique<HGraph>(&pq, initial * 4, 16, 120, 20261202, true);
        for (U c = 0; c < centers.size(); ++c)
            put(c, centers[c], false);
        h->setEf(std::max(160u, initial / 2 + 32));
    }
    Graph(const Graph &original, const std::string &checkpoint) : pq(original.pq) {
        h = std::make_unique<HGraph>(&pq, checkpoint, false, original.h->getMaxElements(), true);
        h->setEf(original.h->ef_);
        h->level_generator_ = original.h->level_generator_;
        h->update_probability_generator_ = original.h->update_probability_generator_;
    }
    void put(U cid, const F &center, bool reuse) {
        auto buf = pq.code(center.data());
        h->addPoint(buf.data(), cid, reuse);
    }
    void erase(U cid) { h->markDelete(cid); }
    std::vector<Router::Pair> route(const float *query, U n) const {
        auto lut = pq.lut(query);
        const float *p = lut.data();
        auto buf = std::vector<uint8_t>(pq.record_size(), 0);
        buf[0] = 1;
        std::memcpy(buf.data() + 1, &p, sizeof(p));
        auto points = h->searchKnn(buf.data(), n);
        require(points.size() == n, "Not enough centroids returned by HNSW");
        std::vector<Router::Pair> result(n);
        for (U i = n; i--;) {
            result[i] = {points.top().first, U(points.top().second)};
            points.pop();
        }
        return result;
    }
};

struct File {
    int fd;
    uint64_t bytes = 0;
    explicit File(const std::string &path, bool append = false, bool sparse = false) {
        fd = open(path.c_str(), O_CREAT | O_CLOEXEC | O_WRONLY | (append ? O_APPEND : sparse ? 0 : O_TRUNC),
                  0644);
        require(fd >= 0, "Could not open durable file");
    }
    void seek(uint64_t pos) {
        require(lseek(fd, pos, SEEK_SET) == static_cast<off_t>(pos), "Could not address cluster slot");
    }
    File(const File &) = delete;
    ~File() { close(fd); }
    void out(const void *ptr, size_t n) {
        auto *p = static_cast<const uint8_t *>(ptr);
        while (n) {
            auto w = write(fd, p, n);
            if (w < 0 && errno == EINTR)
                continue;
            require(w > 0, "Could not write index data");
            n -= w;
            p += w;
            bytes += w;
        }
    }
    void sync() { require(fdatasync(fd) == 0, "Could not synchronize data file"); }
    template <typename T> void put(const T &t) { out(&t, sizeof(t)); }
    template <typename T> void vec(const std::vector<T> &x) { out(x.data(), x.size() * sizeof(T)); }
};

struct Block {
    V ids;
    F mins, scale, inv, mean;
    std::vector<uint8_t> codes;
    const uint8_t *code(U row, U d) const { return codes.data() + size_t(row) * d; }
};
struct Measure {
    struct Cluster {
        U cid, before, after, sibling;
        float drift;
        const char *reason;
    };
    uint64_t payload = 0, routing = 0, wal = 0;
    double visible = 0, durable = 0, route = 0, encode = 0, graph = 0, io = 0;
    double concurrent_p95 = 0;
    U concurrent_queries = 0;
    int concurrency_core = -1;
    std::set<U> affected, payload_actions, route_actions, topology_actions;
    std::vector<Cluster> changes;
};
struct Choice {
    U start = cap, jump = step, end = cap;
};
struct Policy {
    std::array<double, 3> boundaries{};
    std::array<Choice, 4> b{};
    U fixed = cap;
    double ms = 0, calibration_recall = 0, fixed_recall = 0;
    Choice at(double cv) const {
        return b[std::upper_bound(boundaries.begin(), boundaries.end(), cv) - boundaries.begin()];
    }
};
struct Row {
    K ids;
    uint64_t scans;
    U probes;
};
struct Eval {
    double r1 = 0, r10 = 0, scans = 0, p95 = 0;
};
struct Detail {
    std::ofstream f;
    explicit Detail(const std::string &file) : f(file) {
        require(bool(f), "Could not write per-query data");
        f << "round,policy,qidx,scanned,probes,latency_ms,hit1,hits10";
        for (U i = 0; i < 10; ++i)
            f << ",id" << i;
        f << '\n' << std::setprecision(9);
    }
};
U hit(const K &ids, const K &truth) {
    U h = 0;
    for (auto id : ids)
        h += std::find(truth.begin(), truth.end(), id) != truth.end();
    return h;
}
template <class Fn>
Eval evaluate(const Data &d, const std::vector<K> &gt, U round, const char *name, Detail &detail,
              Fn query) {
    Eval e;
    std::vector<double> latency;
    for (U i = d.ncal; i < d.ncal + d.neval; ++i) {
        double t = stamp();
        Row r = query(d.query(i));
        latency.push_back(stamp() - t);
        bool r1 = r.ids[0] == gt[i][0];
        U r10 = hit(r.ids, gt[i]);
        e.r1 += r1;
        e.r10 += r10;
        e.scans += r.scans;
        detail.f << round << ',' << name << ',' << i << ',' << r.scans << ',' << r.probes << ','
                 << latency.back() << ',' << r1 << ',' << r10;
        for (auto v : r.ids)
            detail.f << ',' << v;
        detail.f << '\n';
    }
    std::sort(latency.begin(), latency.end());
    e.p95 = latency[size_t(std::ceil(.95 * latency.size())) - 1];
    e.r1 /= d.neval;
    e.r10 /= 10 * d.neval;
    e.scans /= d.neval;
    return e;
}

class Index {
    const Data &d;
    const U origin;
    const U bmin, bmax;
    const std::string dir;
    const bool quality_only;
    std::shared_ptr<Graph> graph;
    std::vector<std::shared_ptr<const Block>> blocks;
    std::vector<V> delta;
    V idcluster;
    std::vector<uint8_t> live;
    std::vector<uint8_t> slot_version;
    struct View {
        std::shared_ptr<const Graph> graph;
        std::vector<std::shared_ptr<const Block>> blocks;
        std::vector<V> delta;
        std::vector<uint8_t> live;
    };
    std::shared_ptr<const View> visible_view;
    uint64_t generation = 0;

    F mean_of(const V &ids) const {
        F result(d.d);
        for (auto id : ids)
            for (U i = 0; i < d.d; ++i)
                result[i] += d.row(id)[i];
        if (!ids.empty())
            for (auto &v : result)
                v /= ids.size();
        return result;
    }
    void split(V &ids, U seed) const {
        require(ids.size() >= 2, "Cannot split a singleton");
        const U dim = d.d;
        auto center = mean_of(ids);
        auto a = *std::max_element(ids.begin(), ids.end(), [&](U a, U b) {
            return l2(d.row(a), center.data(), dim) < l2(d.row(b), center.data(), dim);
        });
        auto b = *std::max_element(ids.begin(), ids.end(), [&](U a1, U b1) {
            return l2(d.row(a1), d.row(a), dim) < l2(d.row(b1), d.row(a), dim);
        });
        F ca(d.row(a), d.row(a) + dim), cb(d.row(b), d.row(b) + dim);
        std::vector<std::pair<float, U>> proj(ids.size());
        auto mid = ids.size() / 2;
        for (U rep = 0; rep < 2; ++rep) {
            for (size_t i = 0; i < ids.size(); ++i) {
                U id = ids[i];
                proj[i] = {l2(d.row(id), ca.data(), dim) - l2(d.row(id), cb.data(), dim), id};
            }
            std::nth_element(proj.begin(), proj.begin() + mid, proj.end());
            for (size_t i = 0; i < ids.size(); ++i)
                ids[i] = proj[i].second;
            if (rep == 0) {
                ca = mean_of(V(ids.begin(), ids.begin() + mid));
                cb = mean_of(V(ids.begin() + mid, ids.end()));
            }
        }

        if (ids.size() < 2 * bmax) {
            std::sort(ids.begin(), ids.begin() + mid);
            std::sort(ids.begin() + mid, ids.end());
        }
        (void)seed;
    }
    void partitions(V ids, U depth, std::vector<V> &s) const {
        if (!depth) {
            s.push_back(std::move(ids));
            return;
        }
        split(ids, depth);
        auto mid = ids.begin() + ids.size() / 2;
        V rest(mid, ids.end());
        ids.erase(mid, ids.end());
        partitions(std::move(ids), depth - 1, s);
        partitions(std::move(rest), depth - 1, s);
    }
    std::shared_ptr<const Block> encode(V ids, U c) {
        auto x = std::make_shared<Block>();
        x->ids = std::move(ids);
        x->mean = mean_of(x->ids);
        x->mins = F(d.d, INFINITY);
        x->scale = F(d.d, -INFINITY);
        x->inv.resize(d.d);
        for (auto id : x->ids) {
            idcluster[id] = c;
            auto q = d.row(id);
            for (U j = 0; j < d.d; ++j) {
                x->mins[j] = std::min(x->mins[j], q[j]);
                x->scale[j] = std::max(x->scale[j], q[j]);
            }
        }
        if (x->ids.empty())
            std::fill(x->mins.begin(), x->mins.end(), 0);
        for (U j = 0; j < d.d; ++j) {
            float a = (x->scale[j] - x->mins[j]) / 255;
            x->scale[j] = a > 0 ? a : 1;
            x->inv[j] = 1.f / x->scale[j];
        }
        x->codes.resize(x->ids.size() * d.d);
        for (size_t i = 0; i < x->ids.size(); ++i) {
            auto q = d.row(x->ids[i]);
            auto *dest = x->codes.data() + i * d.d;
            for (U j = 0; j < d.d; ++j)
                dest[j] = uint8_t(std::clamp((q[j] - x->mins[j]) * x->inv[j], 0.f, 255.f) + .5f);
        }
        return x;
    }
    void rebuild(Measure &t) {
        double time = stamp();
        V ids;
        for (U id = 0; id < d.n; ++id)
            if (live[id])
                ids.push_back(id);
        std::vector<V> groups;
        partitions(std::move(ids), d.levels, groups);
        blocks.clear();
        blocks.resize(groups.size());
        delta.clear();
        delta.resize(groups.size());
        std::vector<F> centers;
        for (U c = 0; c < groups.size(); ++c) {
            blocks[c] = encode(std::move(groups[c]), c);
            centers.push_back(blocks[c]->mean);
        }
        t.encode += stamp() - time;
        time = stamp();
        graph = std::make_shared<Graph>(d.d, d.m, origin, centers);
        t.graph += stamp() - time;
    }
    V members(U c) const {
        V ids;
        if (blocks[c])
            for (auto id : blocks[c]->ids)
                if (live[id])
                    ids.push_back(id);
        for (auto id : delta[c])
            if (live[id])
                ids.push_back(id);
        return ids;
    }
    uint64_t persist_graph() {
        std::string tmp = dir + "/router.tmp", final = dir + "/router.bin";
        graph->h->saveIndex(tmp);
        uint64_t bytes = std::filesystem::file_size(tmp);
        int fd = open(tmp.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0 && fsync(fd) == 0, "Could not sync routing graph");
        close(fd);
        require(rename(tmp.c_str(), final.c_str()) == 0, "Could not publish graph");
        File pq(dir + "/pq.tmp");
        pq.vec(graph->pq.codebook);
        pq.sync();
        require(rename((dir + "/pq.tmp").c_str(), (dir + "/pq.bin").c_str()) == 0, "Could not publish PQ");
        fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        require(fd >= 0 && fsync(fd) == 0, "Could not sync directory");
        close(fd);
        return bytes + pq.bytes;
    }
    uint64_t store(const std::set<U> &changed, bool replace) {
        File f(dir + (replace ? "/base.tmp" : "/clusters.pages"), false, !replace);
        ++generation;
        if (replace) {
            f.put(generation);
            f.put(U(changed.size()));
        }
        for (U c : changed) {
            if (!replace) {
                if (slot_version.size() <= c)
                    slot_version.resize(c + 1);
                slot_version[c] ^= 1;

                const uint64_t stride =
                    ((32 + 12ull * d.d + uint64_t(d.n) * (d.d + 4) + 4095) / 4096) * 4096;
                f.seek((2ull * c + slot_version[c]) * stride);
                f.put(generation);
            }
            f.put(c);
            const auto &b = blocks[c];
            f.put(b ? U(b->ids.size()) : missing);
            if (b) {
                f.vec(b->mins);
                f.vec(b->scale);
                f.vec(b->mean);
                f.vec(b->ids);
                f.vec(b->codes);
            }
        }
        f.sync();
        if (replace) {
            require(rename((dir + "/base.tmp").c_str(), (dir + "/base.bin").c_str()) == 0,
                    "Could not publish base snapshot");
            int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            require(fd >= 0 && fsync(fd) == 0, "Could not sync snapshot directory");
            close(fd);
        } else {
            File commit(dir + "/clusters.log", true);
            commit.put(generation);
            commit.put(U(changed.size()));
            for (U c : changed) {
                commit.put(c);
                commit.put(slot_version[c]);
            }
            commit.sync();
            return f.bytes + commit.bytes;
        }
        return f.bytes;
    }
    void consolidate(const std::set<U> &affected, bool local, Measure &t) {
        auto was = stamp();
        std::set<U> changed, consumed;
        bool graph_changed = false;
        bool forked = false;
        auto before_change = [&]() {
            if (!forked && !quality_only) {
                graph = std::make_shared<Graph>(*graph, dir + "/router.bin");
                forked = true;
            }
        };
        for (U c : affected) {
            if (consumed.count(c) || !blocks[c])
                continue;
            V ids = members(c);
            U before = blocks[c]->ids.size(), after = ids.size(), sibling = missing;
            const char *why = "payload";
            auto next = mean_of(ids);
            const auto &prev = blocks[c]->mean;
            F zeros(d.d);
            float drift = std::sqrt(l2(prev.data(), next.data(), d.d) /
                                    std::max(1e-12f, l2(prev.data(), zeros.data(), d.d)));
            if (local && (ids.size() < bmin || ids.size() > bmax || drift >= route_threshold)) {
                t.topology_actions.insert(c);
                if (ids.size() < bmin) {
                    why = "under_capacity";
                    U neighbor = missing;
                    float best = INFINITY;
                    for (U j = 0; j < blocks.size(); ++j) {
                        if (j == c || !blocks[j])
                            continue;

                        V alt = members(j);
                        if (alt.size() + ids.size() > bmax)
                            continue;
                        float range = l2(next.data(), blocks[j]->mean.data(), d.d);
                        if (range < best) {
                            best = range;
                            neighbor = j;
                        }
                    }
                    if (neighbor != missing) {
                        sibling = neighbor;
                        auto alt = members(neighbor);
                        ids.insert(ids.end(), alt.begin(), alt.end());
                        blocks[neighbor].reset();
                        delta[neighbor].clear();
                        consumed.insert(neighbor);
                        if (affected.count(neighbor)) {
                            t.payload_actions.erase(neighbor);
                            t.route_actions.erase(neighbor);
                            t.topology_actions.insert(neighbor);
                        }
                        changed.insert(neighbor);
                        auto event =
                            std::find_if(t.changes.begin(), t.changes.end(),
                                         [&](const auto &change) { return change.cid == neighbor; });
                        if (event == t.changes.end())
                            t.changes.push_back({neighbor, U(alt.size()), 0, c, 0, "merged_neighbor"});
                        else {
                            event->after = 0;
                            event->sibling = c;
                            event->reason = "merged_neighbor";
                        }
                        auto x = stamp();
                        before_change();
                        graph->erase(neighbor);
                        t.graph += stamp() - x;
                    } else {
                        why = "under_capacity_no_merge";
                        t.topology_actions.erase(c);
                        t.route_actions.insert(c);
                    }
                } else {
                    why = ids.size() > bmax ? "over_capacity" : "large_drift";
                    split(ids, c);
                    auto mid = ids.begin() + ids.size() / 2;
                    V other(mid, ids.end());
                    ids.erase(mid, ids.end());
                    U newc = blocks.size();
                    sibling = newc;
                    blocks.push_back(nullptr);
                    delta.emplace_back();
                    blocks[newc] = encode(std::move(other), newc);
                    changed.insert(newc);
                    auto x = stamp();
                    before_change();
                    graph->put(newc, blocks[newc]->mean, true);
                    t.graph += stamp() - x;
                }
                graph_changed = true;
            } else if (local && drift >= stat_threshold) {
                why = "moderate_drift";
                t.route_actions.insert(c);
                graph_changed = true;
            } else {
                t.payload_actions.insert(c);
            }
            blocks[c] = encode(std::move(ids), c);
            if (local)
                t.changes.push_back({c, before, after, sibling, drift, why});
            if (local && (t.topology_actions.count(c) || t.route_actions.count(c))) {
                auto x = stamp();
                before_change();
                graph->put(c, blocks[c]->mean, false);
                t.graph += stamp() - x;
            }
            delta[c].clear();
            changed.insert(c);
        }
        t.encode += stamp() - was - t.graph;
        was = stamp();
        if (!quality_only) {
            t.payload += store(changed, false);
            if (graph_changed)
                t.routing += persist_graph();
        }
        t.io += stamp() - was;
    }
    void apply(const std::vector<std::pair<U, bool>> &ops, size_t lo, size_t hi, Measure &t,
               std::set<U> &touched, bool assign) {
        auto before = stamp();
        for (size_t i = lo; i < hi; ++i) {
            const auto [id, add] = ops[i];
            require(id < d.n && bool(live[id]) != add, "Invalid logical operation or duplicate live ID");
            if (add && assign) {
                U c = graph->route(d.row(id), 1)[0].second;
                idcluster[id] = c;
                delta[c].push_back(id);
            }
            live[id] = add;
            if (idcluster[id] != missing)
                touched.insert(idcluster[id]);
        }
        t.route += stamp() - before;
    }
    void journal(const std::vector<std::pair<U, bool>> &ops, Measure &t) {
        auto wall = stamp();
        File f(dir + "/foreground.log", true);
        f.put(U(ops.size()));
        for (auto [id, add] : ops) {
            f.put(id);
            f.put(U(add));
            f.put(idcluster[id]);
            if (add)
                f.out(d.row(id), d.d * sizeof(float));
        }
        f.sync();
        t.io += stamp() - wall;
        t.wal += f.bytes;
    }
    struct Scored {
        float v;
        U cid, row, id;
    };
    struct Search {
        std::vector<Router::Pair> route;
        std::vector<Scored> base, exact, scratch;
        U count = 0;
        uint64_t seen = 0;
    };
    static bool less(const Scored &a, const Scored &b) { return a.v != b.v ? a.v < b.v : a.id < b.id; }
    Row scan(const View &view, const float *q, Search &s, U want) const {
        auto add_scores = [&](U c) {
            const auto &b = *view.blocks[c];
            std::vector<uint8_t> z(d.d), diff(d.d);
            float shift = 0;
            for (U j = 0; j < d.d; ++j) {
                z[j] = uint8_t(std::clamp((q[j] - b.mins[j]) * b.inv[j], 0.f, 255.f) + .5f);
                shift += std::max(0.f, std::max(b.mins[j] - q[j], q[j] - (b.mins[j] + 255.f * b.scale[j])));
            }
            for (U i = 0; i < b.ids.size(); ++i)
                if (view.live[b.ids[i]]) {
                    auto p = b.code(i, d.d);
                    U j = 0;
#if defined(__aarch64__)
                    for (; j + 16 <= d.d; j += 16)
                        vst1q_u8(diff.data() + j, vabdq_u8(vld1q_u8(z.data() + j), vld1q_u8(p + j)));
#endif
                    for (; j < d.d; ++j)
                        diff[j] = std::abs(int(z[j]) - p[j]);
                    s.base.push_back(
                        {mobilevec::weighted(diff.data(), b.scale.data(), d.d) + shift, c, i, b.ids[i]});
                    ++s.seen;
                }
            for (auto id : view.delta[c])
                if (view.live[id]) {
                    s.exact.push_back({l2(q, d.row(id), d.d), c, 0, id});
                    ++s.seen;
                }
        };
        for (; s.count < want; ++s.count)
            add_scores(s.route[s.count].second);
        s.scratch = s.base;
        size_t n = std::min(s.scratch.size(), std::max<size_t>(10, (s.scratch.size() + 4) / 5));
        if (n < s.scratch.size())
            std::nth_element(s.scratch.begin(), s.scratch.begin() + n, s.scratch.end(), less);
        s.scratch.resize(n);
        for (auto &x : s.scratch) {
            const auto &b = *view.blocks[x.cid];
            x.v = mobilevec::fine_l2(q, b.code(x.row, d.d), b.mins.data(), b.scale.data(), d.d);
        }
        s.scratch.insert(s.scratch.end(), s.exact.begin(), s.exact.end());
        auto nk = std::min<size_t>(10, s.scratch.size());
        std::partial_sort(s.scratch.begin(), s.scratch.begin() + nk, s.scratch.end(), less);
        Row r{{}, s.seen, want};
        r.ids.fill(missing);
        for (size_t i = 0; i < nk; ++i)
            r.ids[i] = s.scratch[i].id;
        return r;
    }
    void publish() {
        std::shared_ptr<const View> view = std::make_shared<View>(View{graph, blocks, delta, live});
        std::atomic_store(&visible_view, std::move(view));
    }

  public:
    Index(const Data &source, const std::string &dir)
        : d(source), origin(1u << d.levels), bmin(std::max(16u, d.nstart / origin * 45 / 100)),
          bmax(d.nstart / origin * 175 / 100), dir(dir),
          quality_only(std::getenv("MV76_QUALITY_ONLY") != nullptr), idcluster(d.n, missing), live(d.n, 0) {
        std::fill_n(live.begin(), d.nstart, 1);
        std::filesystem::create_directories(dir);
        Measure start;
        rebuild(start);
        std::set<U> all;
        for (U c = 0; c < blocks.size(); ++c)
            all.insert(c);
        if (!quality_only) {
            store(all, true);
            File(dir + "/foreground.log").sync();
            File(dir + "/clusters.log").sync();
            File(dir + "/clusters.pages").sync();
            persist_graph();
        }
        publish();
    }
    Measure advance(const Data::Round &r, const std::string &policy) {
        Measure t;
        std::vector<std::pair<U, bool>> ops;
        for (auto v : r.erased)
            ops.emplace_back(v, false);
        for (auto v : r.added)
            ops.emplace_back(v, true);

        double begin = stamp();
        if (policy == "full_rebuild") {
            apply(ops, 0, ops.size(), t, t.affected, false);
            rebuild(t);
            std::set<U> all;
            for (U c = 0; c < blocks.size(); ++c)
                all.insert(c);
            t.affected = all;
            publish();
            t.visible = stamp() - begin;
            auto x = stamp();
            if (!quality_only) {
                t.payload = store(all, true);
                t.routing = persist_graph();
            }
            t.io += stamp() - x;
        } else if (policy == "immediate") {
            for (size_t i = 0; i < ops.size(); i += batch) {
                std::set<U> touched;
                apply(ops, i, std::min(i + batch, ops.size()), t, touched, true);
                t.affected.insert(touched.begin(), touched.end());
                consolidate(touched, false, t);
                publish();
            }
            t.visible = stamp() - begin;
        } else {
            apply(ops, 0, ops.size(), t, t.affected, true);
            publish();
            t.visible = stamp() - begin;
            if (!quality_only)
                journal(ops, t);
            if (policy == "batch_payload" || policy == "full_local") {
                consolidate(t.affected, policy == "full_local", t);
                publish();
            } else
                require(policy == "buffer_only", "Unknown maintenance policy");
        }
        t.durable = stamp() - begin;
        return t;
    }
    Row query(const float *q, const Policy &p, bool fixed) const {
        const auto view = std::atomic_load(&visible_view);
        Search s;
        U count = p.fixed;
        if (!fixed)
            for (auto z : p.b)
                count = std::max(count, z.end);
        s.route = view->graph->route(q, std::max(16u, count));
        if (fixed)
            return scan(*view, q, s, p.fixed);
        auto choice = p.at(mobilevec::coefficient_of_variation(s.route, 16));
        K prev;
        prev.fill(missing);
        U consecutive = 0;
        for (U k = choice.start;; k = std::min(choice.end, k + choice.jump)) {
            auto r = scan(*view, q, s, k);
            consecutive = hit(r.ids, prev) >= 9 ? consecutive + 1 : 0;
            if (k == choice.end || consecutive == 2)
                return r;
            prev = r.ids;
        }
    }
    Policy train(const std::vector<K> &truth) const {
        auto begin = stamp();
        const auto view = std::atomic_load(&visible_view);
        const U spacing = d.levels >= 10 ? 32 : step;
        const U largest = cells * spacing;
        std::vector<double> cv;
        std::vector<std::array<Row, cells>> trials(d.ncal);
        for (U i = 0; i < d.ncal; ++i) {
            Search s;
            auto q = d.query(i);
            s.route = view->graph->route(q, largest);
            cv.push_back(mobilevec::coefficient_of_variation(s.route, 16));
            for (U j = 0; j < cells; ++j)
                trials[i][j] = scan(*view, q, s, spacing * (j + 1));
        }
        auto sorted = cv;
        std::sort(sorted.begin(), sorted.end());
        Policy p;
        p.fixed = largest;
        for (U j = 0; j < 3; ++j) {
            double k = (j + 1) * .25 * (sorted.size() - 1);
            p.boundaries[j] = sorted[size_t(k)] +
                              (sorted[size_t(std::ceil(k))] - sorted[size_t(k)]) * (k - std::floor(k));
        }
        for (U j = 0; j < cells; ++j) {
            U score = 0;
            for (U i = 0; i < d.ncal; ++i)
                score += hit(trials[i][j].ids, truth[i]);
            double recall = score / (10. * d.ncal);
            if (recall > p.fixed_recall) {
                p.fixed_recall = recall;
                p.fixed = spacing * (j + 1);
            }
            if (recall >= target)
                break;
        }
        struct Candidate {
            Choice z;
            U hits;
            uint64_t size;
        };
        std::array<std::vector<Candidate>, 4> choices;
        std::array<U, 4> group_n{};
        std::vector<U> group;
        std::vector<std::array<U, cells>> hits(d.ncal);
        for (U i = 0; i < d.ncal; ++i) {
            U b = std::upper_bound(p.boundaries.begin(), p.boundaries.end(), cv[i]) - p.boundaries.begin();
            group.push_back(b);
            ++group_n[b];
            for (U j = 0; j < cells; ++j)
                hits[i][j] = hit(trials[i][j].ids, truth[i]);
        }
        for (U lo = 0; lo < cells; ++lo)
            for (U hi = lo; hi < cells; ++hi)
                for (U s = 1; s <= (lo == hi ? 1 : 4); ++s) {
                    std::array<Candidate, 4> c;
                    c.fill({{spacing * (lo + 1), spacing * s, spacing * (hi + 1)}, 0, 0});
                    for (U i = 0; i < d.ncal; ++i) {
                        U a = lo, stability = 0;
                        while (a < hi) {
                            U b = std::min(hi, a + s);
                            stability = hit(trials[i][b].ids, trials[i][a].ids) >= 9 ? stability + 1 : 0;
                            a = b;
                            if (stability == 2)
                                break;
                        }
                        c[group[i]].hits += hits[i][a];
                        c[group[i]].size += trials[i][a].scans;
                    }
                    for (U i = 0; i < 4; ++i)
                        choices[i].push_back(c[i]);
                }
        struct State {
            U hits = 0;
            uint64_t scanned = 0;
            bool ok = false;
            std::array<Choice, 4> zs{};
        };
        State best;
        for (bool at_target : {true, false}) {
            auto better = [&](const State &a, const State &b) {
                if (!a.ok)
                    return false;
                if (!b.ok)
                    return true;
                if (!at_target && a.hits != b.hits)
                    return a.hits > b.hits;
                return a.scanned < b.scanned;
            };
            std::vector<State> prev(choices[0].size());
            for (U b = 0; b < 4; ++b) {
                std::vector<State> next(prev.size());
                for (size_t i = 0; i < next.size(); ++i) {
                    const auto &x = choices[b][i];
                    if (at_target && x.hits < 10. * group_n[b] * target)
                        continue;
                    State z{};
                    if (b == 0)
                        z.ok = true;
                    else
                        for (size_t j = 0; j < prev.size(); ++j) {
                            const auto &y = choices[b - 1][j].z;
                            if (y.start >= x.z.start && y.end >= x.z.end && better(prev[j], z))
                                z = prev[j];
                        }
                    if (z.ok) {
                        z.zs[b] = x.z;
                        z.hits += x.hits;
                        z.scanned += x.size;
                        next[i] = z;
                    }
                }
                prev = std::move(next);
            }
            for (const auto &a : prev)
                if (better(a, best))
                    best = a;
            if (best.ok)
                break;
        }
        require(best.ok, "Calibration did not select a monotone policy");
        p.b = best.zs;
        p.calibration_recall = best.hits / (10. * d.ncal);
        p.ms = stamp() - begin;
        return p;
    }
    U count() const { return std::accumulate(live.begin(), live.end(), 0u); }
    bool contains(U id) const { return id < d.n && live[id]; }
    U affected_bmin() const { return bmin; }
    U affected_bmax() const { return bmax; }
};

struct FullSpace final : hnswlib::SpaceInterface<float> {
    U d;
    explicit FullSpace(U dim) : d(dim) {}
    size_t get_data_size() override { return d * sizeof(float); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return distance; }
    void *get_dist_func_param() override { return &d; }
    static float distance(const void *a, const void *b, const void *c) {
        return l2(static_cast<const float *>(a), static_cast<const float *>(b), *static_cast<const U *>(c));
    }
};
struct NativeHnsw {
    const Data &d;
    FullSpace space;
    std::unique_ptr<HGraph> h;
    std::string dir;
    std::vector<uint8_t> live;
    U ef = 64;
    double cal_ms = 0, initial_cal_r10 = 0;
    mutable std::shared_mutex access;
    NativeHnsw(const Data &data, const std::string &dir) : d(data), space(d.d), dir(dir), live(d.n, 0) {
        std::filesystem::create_directories(dir);
        std::fill_n(live.begin(), d.nstart, 1);
        const char *shared = std::getenv("MV76_HNSW_INITIAL");
        if (shared && std::filesystem::is_regular_file(shared)) {
            h = std::make_unique<HGraph>(&space, std::string(shared), false, d.n, true);
            require(h->cur_element_count == d.nstart, "Cached initial hnswlib live count differs");
        } else {
            h = std::make_unique<HGraph>(&space, d.n, 16, 120, 20261202, true);
            for (U i = 0; i < d.nstart; ++i)
                h->addPoint(d.row(i), i);
            if (shared)
                save(shared);
        }
        h->level_generator_.seed(20261203);
        h->update_probability_generator_.seed(20261204);
        auto start = stamp();
        for (U w : {16u, 32u, 64u, 96u, 128u, 192u, 256u}) {
            h->setEf(w);
            U sum = 0;
            for (U i = 0; i < d.ncal; ++i)
                sum += hit(query(d.query(i)).ids, d.original_truth[i]);
            auto r = sum / (10. * d.ncal);
            if (r > initial_cal_r10) {
                initial_cal_r10 = r;
                ef = w;
            }
            if (r >= target)
                break;
        }
        h->setEf(ef);
        cal_ms = stamp() - start;
    }
    uint64_t save(const std::string &final) {
        const auto tmp = final + ".tmp";
        h->saveIndex(tmp);
        uint64_t bytes = std::filesystem::file_size(tmp);
        auto expected = h->indexFileSize();
        require(bytes == expected, "Short hnswlib index snapshot");
        int fd = open(tmp.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0 && fdatasync(fd) == 0, "Cannot synchronize hnswlib snapshot");
        close(fd);
        require(rename(tmp.c_str(), final.c_str()) == 0, "Cannot publish hnswlib snapshot");
        fd = open(std::filesystem::path(final).parent_path().c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
        require(fd >= 0 && fsync(fd) == 0, "Cannot synchronize hnswlib directory");
        close(fd);
        return bytes;
    }
    Row query(const float *q) const {
        std::shared_lock<std::shared_mutex> lock(access);
        auto best = h->searchKnn(q, 10);
        require(best.size() == 10, "hnswlib right-size check");
        Row r{{}, 0, 0};
        for (U i = 10; i--;) {
            r.ids[i] = best.top().second;
            require(r.ids[i] < d.n && live[r.ids[i]], "hnswlib emitted an erased label");
            best.pop();
        }
        return r;
    }
    Measure advance(const Data::Round &r) {
        auto now = stamp();
        std::unique_lock<std::shared_mutex> lock(access);
        Measure t;
        for (U i : r.erased) {
            require(i < d.n && live[i], "hnswlib duplicate erase");
            h->markDelete(i);
            live[i] = 0;
        }
        for (U i : r.added) {
            require(i < d.n && !live[i], "hnswlib duplicate insert");
            h->addPoint(d.row(i), i, true);
            live[i] = 1;
        }
        t.visible = stamp() - now;
        auto stage = stamp();
        t.routing = save(dir + "/hnsw.bin");
        t.io = stamp() - stage;
        t.durable = stamp() - now;
        return t;
    }
    U count() const { return std::accumulate(live.begin(), live.end(), 0u); }
};

template <class Advance, class Read>
Measure with_concurrent_reader(const Data &d, Advance advance, Read read) {
    std::atomic<bool> ready{false}, finished{false};
    std::vector<double> intervals;
    std::exception_ptr failure;
    int core = -1;
    std::thread reader([&]() {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(5, &mask);
        if (!sched_setaffinity(0, sizeof(mask), &mask))
            core = 5;
        else
            core = sched_getcpu();
        try {
            for (U i = 0; !finished.load(std::memory_order_acquire); ++i) {
                const auto *q = d.query(d.ncal + i % d.neval);
                double start = stamp();
                if (i == 0)
                    ready.store(true, std::memory_order_release);
                read(q);
                intervals.push_back(stamp() - start);
            }
        } catch (...) {
            failure = std::current_exception();
            ready.store(true, std::memory_order_release);
        }
    });
    while (!ready.load(std::memory_order_acquire))
        std::this_thread::yield();
    Measure t;
    try {
        t = advance();
    } catch (...) {
        finished.store(true, std::memory_order_release);
        reader.join();
        throw;
    }
    finished.store(true, std::memory_order_release);
    reader.join();
    if (failure)
        std::rethrow_exception(failure);
    std::sort(intervals.begin(), intervals.end());
    t.concurrent_queries = intervals.size();
    t.concurrency_core = core;
    if (t.concurrent_queries)
        t.concurrent_p95 = intervals[size_t(std::ceil(.95 * intervals.size())) - 1];
    return t;
}

void emit_policy(U round, const char *name, const Policy &p) {
    std::cout << "MV76_POLICY," << round << ',' << name << ',' << p.ms << ',' << p.calibration_recall << ','
              << p.fixed_recall << ',' << p.fixed;
    for (auto c : p.boundaries)
        std::cout << ',' << c;
    for (auto c : p.b)
        std::cout << ',' << c.start << ',' << c.jump << ',' << c.end;
    std::cout << '\n';
}
Policy initial_policy(const Index &index, const Data &d) {
    const char *cache = std::getenv("MV76_CV_INITIAL");
    if (cache && std::filesystem::is_regular_file(cache)) {
        std::ifstream in(cache);
        Policy p;
        require(bool(in >> p.fixed >> p.ms >> p.calibration_recall >> p.fixed_recall),
                "Bad cached CV header");
        for (auto &b : p.boundaries)
            require(bool(in >> b), "Bad cached CV boundary");
        for (auto &b : p.b)
            require(bool(in >> b.start >> b.jump >> b.end), "Bad cached CV budgets");
        std::cout << "MV76_INITIAL_SOURCE,cache\n";
        return p;
    }
    auto p = index.train(d.original_truth);
    if (cache) {
        std::string tmp = std::string(cache) + ".tmp";
        {
            std::ofstream out(tmp);
            out << std::setprecision(17) << p.fixed << ' ' << p.ms << ' ' << p.calibration_recall << ' '
                << p.fixed_recall;
            for (auto v : p.boundaries)
                out << ' ' << v;
            for (auto v : p.b)
                out << ' ' << v.start << ' ' << v.jump << ' ' << v.end;
            require(bool(out), "Could not cache initial CV");
        }
        require(rename(tmp.c_str(), cache) == 0, "Could not publish initial CV cache");
    }
    std::cout << "MV76_INITIAL_SOURCE,measured\n";
    return p;
}
void emit(U round, const char *name, const Eval &e, double cal, U fixed) {
    std::cout << "MV76_QUERY," << round << ',' << name << ',' << e.r1 << ',' << e.r10;
    if (std::string(name) != "hnswlib")
        std::cout << ',' << e.scans;
    else
        std::cout << ',';
    std::cout << ',' << e.p95 << ',' << cal << ',' << fixed << '\n';
}
void emit_update(U i, const Data::Round &r, const Measure &t, U live, bool hnsw) {
    std::cout << "MV76_UPDATE," << i << ',' << r.ratio << ',' << r.erased.size() << ',' << r.added.size()
              << ',' << live << ',' << t.visible << ',' << t.durable << ',' << t.payload << ',' << t.routing
              << ',' << t.wal << ',';
    if (!hnsw)
        std::cout << t.affected.size();
    std::cout << ',' << t.payload_actions.size() << ',' << t.route_actions.size() << ','
              << t.topology_actions.size() << ',' << t.route << ',' << t.encode << ',' << t.graph << ','
              << t.io << ',' << t.concurrent_queries << ',';
    if (t.concurrent_queries)
        std::cout << t.concurrent_p95;
    std::cout << ',' << t.concurrency_core << std::endl;
    for (const auto &c : t.changes) {
        const char *action = t.topology_actions.count(c.cid) || std::string(c.reason) == "merged_neighbor"
                                 ? "topology"
                                 : t.route_actions.count(c.cid) ? "routing_repair" : "payload_only";
        std::cout << "MV76_CLUSTER," << i << ',' << c.cid << ',' << c.before << ',' << c.after << ','
                  << c.drift << ',' << action << ',' << c.reason << ',';
        if (c.sibling != missing)
            std::cout << c.sibling;
        std::cout << '\n';
    }
}

int main(int argc, char **argv) {
    try {
        require(argc == 8, "Usage: section76 RAW QUERIES PLAN SCRATCH DETAILS STRATEGY PROTOCOL");
        std::string dir = argv[4], mode = argv[6], suite = argv[7];
        auto start = stamp();
        Data d(argv[1], argv[2], argv[3]);
        Detail detail(argv[5]);
        std::cout << std::setprecision(10) << "MV76_DATA," << d.d << ',' << d.nstart << ',' << d.n << ','
                  << d.ncal << ',' << d.neval << ',' << d.levels << ',' << d.m << ',' << stamp() - start
                  << std::endl;
        U expect = d.nstart;
        if (mode == "hnswlib") {
            NativeHnsw index(d, dir);
            for (U j = 0; j < d.rounds.size(); ++j) {
                const auto &r = d.rounds[j];
                auto t = with_concurrent_reader(
                    d, [&]() { return index.advance(r); }, [&](auto q) { index.query(q); });
                expect += r.added.size();
                expect -= r.erased.size();
                require(expect == index.count(), "hnswlib live-count mismatch");
                emit_update(j + 1, r, t, index.count(), true);
                emit(j + 1, "hnswlib",
                     evaluate(d, r.truth, j + 1, "hnswlib", detail, [&](auto q) { return index.query(q); }),
                     j == 0 ? index.cal_ms : 0, index.ef);
            }
        } else {
            Index index(d, dir);
            std::cout << "MV76_THRESHOLDS," << stat_threshold << ',' << route_threshold << ','
                      << index.affected_bmin() << ',' << index.affected_bmax() << ',' << batch << std::endl;
            auto frozen = initial_policy(index, d);
            emit_policy(0, "initial", frozen);
            const auto checked = [&](auto q, const Policy &p, bool fixed) {
                auto r = index.query(q, p, fixed);
                for (auto v : r.ids)
                    require(v == missing || index.contains(v), "MobileVec emitted an erased label");
                return r;
            };
            for (U j = 0; j < d.rounds.size(); ++j) {
                const auto &r = d.rounds[j];
                auto t = suite == "longitudinal" ? with_concurrent_reader(
                                                       d, [&]() { return index.advance(r, mode); },
                                                       [&](auto q) { index.query(q, frozen, false); })
                                                 : index.advance(r, mode);
                expect += r.added.size();
                expect -= r.erased.size();
                require(expect == index.count(), "MobileVec live-count mismatch");
                if (mode == "full_local")
                    require(t.affected.size() == t.payload_actions.size() + t.route_actions.size() +
                                                     t.topology_actions.size(),
                            "Maintenance classification mismatch");
                emit_update(j + 1, r, t, index.count(), false);
                if (suite == "insert_ratios") {
                    emit(j + 1, "fixed_initial",
                         evaluate(d, r.truth, j + 1, "fixed_initial", detail,
                                  [&](auto q) { return checked(q, frozen, true); }),
                         0, frozen.fixed);
                } else {
                    emit(j + 1, "frozen",
                         evaluate(d, r.truth, j + 1, "frozen", detail,
                                  [&](auto q) { return checked(q, frozen, false); }),
                         0, 0);
                    if (suite == "longitudinal" && mode == "full_local") {
                        const auto fitted = index.train(r.truth);
                        emit_policy(j + 1, "recalibrated", fitted);
                        emit(j + 1, "recalibrated",
                             evaluate(d, r.truth, j + 1, "recalibrated", detail,
                                      [&](auto q) { return checked(q, fitted, false); }),
                             fitted.ms, 0);
                        emit(j + 1, "fixed_initial",
                             evaluate(d, r.truth, j + 1, "fixed_initial", detail,
                                      [&](auto q) { return checked(q, frozen, true); }),
                             0, frozen.fixed);
                        if (fitted.fixed != frozen.fixed)
                            emit(j + 1, "fixed_recalibrated_grid",
                                 evaluate(d, r.truth, j + 1, "fixed_recalibrated_grid", detail,
                                          [&](auto q) { return checked(q, fitted, true); }),
                                 fitted.ms, fitted.fixed);
                    }
                }
            }
        }
        std::cout << "MV76_DONE\n";
    } catch (const std::exception &e) {
        std::cerr << "MV76_ERROR: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
