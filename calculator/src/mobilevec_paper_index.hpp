#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mobilevec {
inline void require(bool ok, const char *error) {
    if (!ok)
        throw std::runtime_error(error);
}

struct Mapping {
    const uint8_t *bytes = nullptr;
    size_t size = 0;
    explicit Mapping(const std::string &path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("Cannot open " + path);
        struct stat s {};
        bool ok = fstat(fd, &s) == 0 && s.st_size > 0;
        void *map = ok ? mmap(nullptr, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        close(fd);
        if (map == MAP_FAILED)
            throw std::runtime_error("Cannot mmap " + path);
        bytes = static_cast<const uint8_t *>(map);
        size = s.st_size;
    }
    ~Mapping() {
        if (bytes)
            munmap(const_cast<uint8_t *>(bytes), size);
    }
    Mapping(const Mapping &) = delete;
};

struct Reader {
    const Mapping &map;
    size_t pos = 0;
    template <typename T> const T *take(size_t n) {
        require(pos <= map.size && n <= (map.size - pos) / sizeof(T), "Truncated index");
        require(pos % alignof(T) == 0, "Misaligned index field");
        auto *ptr = reinterpret_cast<const T *>(map.bytes + pos);
        pos += sizeof(T) * n;
        return ptr;
    }
};

struct Rows {
    Mapping map;
    uint32_t dim, n;
    explicit Rows(const std::string &path) : map(path) {
        Reader r{map};
        dim = *r.take<uint32_t>(1);
        constexpr uint32_t max_dim = 65536;
        require(dim > 0 && dim <= max_dim && map.size % (4ull * (dim + 1)) == 0, "Invalid vec file");
        n = map.size / (4ull * (dim + 1));
        for (uint32_t i = 0; i < n; ++i)
            require(header(i) == dim, "Inconsistent vec file");
    }
    uint32_t header(uint32_t i) const {
        return reinterpret_cast<const uint32_t *>(map.bytes)[size_t(i) * (dim + 1)];
    }
    template <typename T> const T *row(uint32_t i) const {
        return reinterpret_cast<const T *>(map.bytes) + size_t(i) * (dim + 1) + 1;
    }
};

struct Payload {
    Mapping map;
    uint32_t dim, n, clusters;
    const uint32_t *offsets, *ids;
    const float *params;
    const uint8_t *codes;
    std::vector<float> inverse_step;
    explicit Payload(const std::string &path) : map(path) {
        Reader r{map};
        auto *header = r.take<uint32_t>(8);
        require(header[0] == 0x3153514d, "Not an MVSQ file");
        dim = header[1];
        n = header[2];
        clusters = header[3];
        require(dim > 0 && n > 0 && clusters > 0, "Bad MVSQ dimensions");
        offsets = r.take<uint32_t>(size_t(clusters) + 1);
        ids = r.take<uint32_t>(n);
        params = r.take<float>(2ull * dim * clusters);
        r.take<uint8_t>((128 - r.pos % 128) % 128);
        codes = r.take<uint8_t>(size_t(n) * dim);
        require(r.pos == map.size && offsets[0] == 0 && offsets[clusters] == n &&
                    std::is_sorted(offsets, offsets + clusters + 1),
                "Invalid MVSQ boundaries");
        require(std::all_of(ids, ids + n, [&](uint32_t id) { return id < n; }), "Invalid MVSQ IDs");
        inverse_step.resize(size_t(clusters) * dim);
        for (uint32_t c = 0; c < clusters; ++c)
            for (uint32_t j = 0; j < dim; ++j) {
                float s = step(c)[j];
                require(s > 0.f && std::isfinite(s) && std::isfinite(min(c)[j]), "Bad SQ parameters");
                inverse_step[size_t(c) * dim + j] = 1.f / s;
            }
    }
    const float *min(uint32_t c) const { return params + 2ull * c * dim; }
    const float *step(uint32_t c) const { return min(c) + dim; }
    const uint8_t *code(uint32_t row) const { return codes + size_t(row) * dim; }
    uint32_t count(uint32_t c) const { return offsets[c + 1] - offsets[c]; }
};

struct Router {
    using Pair = std::pair<float, uint32_t>;
    struct Layer {
        const uint32_t *offsets, *neighbors;
    };
    Mapping map;
    uint32_t dim, m, n, entry, degree0, degree;
    const float *book = nullptr;
    const float *float_centers = nullptr;
    const float *query = nullptr;
    const uint8_t *codes = nullptr;
    std::vector<Layer> layers;
    std::vector<float> lut;
    std::vector<uint32_t> seen;
    uint32_t generation = 0;
    explicit Router(const std::string &path) : map(path) {
        Reader r{map};
        const auto *h = r.take<uint32_t>(8);
        require(h[0] == 0x3152514d, "Not an MVROUTE file");
        dim = h[1];
        m = h[2];
        n = h[3];
        entry = h[5];
        degree0 = h[6];
        degree = h[7];
        require(dim > 0 && (m == 0 || (dim % m == 0 && m % 4 == 0 && (size_t(n) * m) % 4 == 0)) &&
                    entry < n && h[4] > 0 && h[4] <= 32,
                "Invalid PQ graph header");
        if (m) {
            book = r.take<float>(256ull * dim);
            codes = r.take<uint8_t>(size_t(m) * n);
        } else {
            float_centers = r.take<float>(size_t(n) * dim);
        }
        for (uint32_t i = 0; i < h[4]; ++i) {
            auto *offsets = r.take<uint32_t>(size_t(n) + 1);
            require(offsets[0] == 0 && std::is_sorted(offsets, offsets + n + 1), "Invalid layer offsets");
            auto *neighbors = r.take<uint32_t>(offsets[n]);
            require(std::all_of(neighbors, neighbors + offsets[n], [&](uint32_t id) { return id < n; }),
                    "Invalid neighbor");
            for (uint32_t u = 0; u < n; ++u)
                require(offsets[u + 1] - offsets[u] <= (i ? degree : degree0), "Invalid degree");
            layers.push_back({offsets, neighbors});
        }
        require(r.pos == map.size, "Unexpected graph suffix");
        lut.resize(size_t(m) * 256);
        seen.resize(n);
    }
    void lookup(const float *q) {
        query = q;
        if (m == 0)
            return;
        const uint32_t d = dim / m;
        for (uint32_t s = 0; s < m; ++s) {
            const float *p = q + s * d;
            for (uint32_t c = 0; c < 256; ++c) {
                const float *center = book + (size_t(s) * 256 + c) * d;
                float dist = 0;
                for (uint32_t t = 0; t < d; ++t) {
                    float a = p[t] - center[t];
                    dist += a * a;
                }
                lut[s * 256 + c] = dist;
            }
        }
    }
    float distance(uint32_t id) const {
        if (m == 0) {
            const float *c = float_centers + size_t(id) * dim;
            uint32_t i = 0;
            float d2 = 0;
#if defined(__aarch64__)
            float32x4_t sum{};
            for (; i + 4 <= dim; i += 4) {
                auto d = vsubq_f32(vld1q_f32(query + i), vld1q_f32(c + i));
                sum = vfmaq_f32(sum, d, d);
            }
            d2 = vaddvq_f32(sum);
#endif
            for (; i < dim; ++i) {
                float delta = query[i] - c[i];
                d2 += delta * delta;
            }
            return d2;
        }
        const auto *z = codes + size_t(id) * m;
        const auto *p = lut.data();
        float acc[4]{};
        for (uint32_t s = 0; s < m; s += 4, p += 1024) {
            acc[0] += p[z[s]];
            acc[1] += p[256 + z[s + 1]];
            acc[2] += p[512 + z[s + 2]];
            acc[3] += p[768 + z[s + 3]];
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    struct Output {
        std::vector<Pair> top;
        uint64_t adc = 0, adjacency_bytes = 0;
    };
    Output search(const float *q, uint32_t count, uint32_t ef) {
        require(count > 0 && count <= ef && ef <= n, "Invalid router count/ef");
        lookup(q);
        Output out;
        out.adc = 1;
        uint32_t current = entry;
        auto shortest = Pair{distance(current), current};
        for (size_t i = layers.size(); i-- > 1;) {
            const auto &l = layers[i];
            for (;;) {
                uint32_t u = current;
                out.adjacency_bytes += 8 + 4ull * (l.offsets[u + 1] - l.offsets[u]);
                for (uint32_t j = l.offsets[u]; j < l.offsets[u + 1]; ++j) {
                    uint32_t v = l.neighbors[j];
                    Pair a{distance(v), v};
                    ++out.adc;
                    if (a < shortest)
                        shortest = a;
                }
                current = shortest.second;
                if (current == u)
                    break;
            }
        }
        if (++generation == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            ++generation;
        }
        seen[current] = generation;
        std::priority_queue<Pair> best;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pending;
        best.push(shortest);
        pending.push(shortest);
        const auto &l = layers[0];
        while (!pending.empty()) {
            auto v = pending.top();
            pending.pop();
            if (best.size() >= ef && v > best.top())
                break;
            uint32_t u = v.second;
            out.adjacency_bytes += 8 + 4ull * (l.offsets[u + 1] - l.offsets[u]);
            for (uint32_t j = l.offsets[u]; j < l.offsets[u + 1]; ++j) {
                uint32_t x = l.neighbors[j];
                if (seen[x] == generation)
                    continue;
                seen[x] = generation;
                Pair a{distance(x), x};
                ++out.adc;
                if (best.size() < ef || a < best.top()) {
                    pending.push(a);
                    best.push(a);
                    if (best.size() > ef)
                        best.pop();
                }
            }
        }
        require(best.size() >= count, "PQ-HNSW did not return the requested candidates");
        while (best.size() > count)
            best.pop();
        out.top.resize(count);
        for (size_t i = count; i-- > 0;) {
            out.top[i] = best.top();
            best.pop();
        }
        return out;
    }
};

struct Budget {
    double upper;
    uint32_t initial, step, maximum;
};
struct Policy {
    uint32_t r = 16, consecutive = 2, ef = 0, route_count = 0;
    double eta = .9;
    size_t bytes = 0;
    std::vector<Budget> bins;
    size_t bin(double cv) const {
        for (size_t i = 0; i < bins.size(); ++i)
            if (cv < bins[i].upper)
                return i;
        return bins.size() - 1;
    }
    void read(const std::string &path) {
        std::ifstream f(path);
        std::string magic;
        uint32_t h;
        require(bool(f >> magic >> r >> consecutive >> eta >> ef >> h) && magic == "MV_CV1" && h > 0 &&
                    h <= 128 && r > 1 && consecutive > 0 && eta > 0 && eta <= 1,
                "Invalid CV table header");
        for (uint32_t i = 0; i < h; ++i) {
            Budget b{};
            require(bool(f >> b.upper >> b.initial >> b.step >> b.maximum) && b.initial > 0 && b.step > 0 &&
                        b.maximum >= b.initial,
                    "Invalid CV budget");
            if (i) {
                const auto &prev = bins.back();
                require(b.upper > prev.upper && b.initial <= prev.initial && b.maximum <= prev.maximum,
                        "Non-monotone CV table");
            }
            route_count = std::max(route_count, b.maximum);
            bins.push_back(b);
        }
        std::string excess;
        require(!(f >> excess) && bins.back().upper >= 1e6, "CV table must cover all CVs");
        route_count = std::max(route_count, r);
        require(ef >= route_count, "CV table expects more centroids than efSearch");
        bytes = Mapping(path).size;
    }
};

inline double coefficient_of_variation(const std::vector<Router::Pair> &dist, uint32_t n) {
    double mean = 0, squared = 0;
    for (uint32_t i = 0; i < n; ++i)
        mean += dist[i].first;
    mean /= n;
    for (uint32_t i = 0; i < n; ++i) {
        double d = dist[i].first - mean;
        squared += d * d;
    }
    return std::sqrt(squared / n) / (mean + 1e-12);
}
}
