#include "shard_layout.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
static uint64_t cases = 0, total = 0;
void trial(std::vector<uint32_t> counts, unsigned dim, unsigned max_rows) {
    const unsigned probes = counts.size(), n = std::accumulate(counts.begin(), counts.end(), 0u);
    ShardLayout lay = ShardLayout::make(n, max_rows);
    assert(lay.rows >= 1 && lay.rows <= max_rows);
    assert(lay.width * lay.rows >= n && lay.width * lay.rows - n <= max_rows);
    std::vector<int32_t> sizes(lay.rows * probes, 0);
    std::vector<uint8_t> q(lay.rows * probes * dim, 0), full(probes * dim, 0);
    std::vector<int32_t> original;
    for (unsigned c = 0; c < probes; ++c) {
        if (!counts[c])
            continue;
        for (unsigned j = 0; j < dim; ++j)
            full[c * dim + j] = q[c * dim + j] = (c * 193 + j * 13) % 256;
        lay.add(c, counts[c], probes, dim, q.data(), sizes.data());
        original.insert(original.end(), counts[c], c);
    }
    assert(lay.used == n && std::equal(full.begin(), full.end(), q.begin()));

    unsigned visited = 0;
    for (unsigned row = 0; row < lay.rows; ++row) {
        unsigned local = 0;
        for (unsigned c = 0; c < probes; ++c) {
            unsigned idx = row * probes + c;
            if (!sizes[idx])
                continue;
            assert(!std::memcmp(q.data() + dim * idx, full.data() + dim * c, dim));
            for (int j = 0; j < sizes[idx]; ++j) {
                assert(local < lay.width && visited < n);
                assert(visited == row * lay.width + local && original[visited] == int(c));
                ++visited;
                if (++local >= lay.width)
                    break;
            }
            if (local >= lay.width)
                break;
        }
        assert(local == lay.width || row + 1 == lay.rows);
    }
    assert(n == visited);
    ++cases;
    total += n;
}
int main() {
    std::mt19937 gen(1729);
    for (unsigned d : {128u, 300u, 420u, 960u}) {
        for (unsigned m = 1; m <= 4; ++m) {
            for (unsigned n = 0; n <= 25; ++n) {
                trial({0, n, 0}, d, m);
                trial({1, 0, n, 0, 1, 0, 5, 0}, d, m);
            }
            trial({0, 100001, 0, 233333, 1, 140444, 0}, d, m);
            for (unsigned j = 0; j < 70; ++j) {
                std::vector<uint32_t> x(j == 0 ? 1800 : gen() % 100 + 1);
                for (auto &c : x)
                    c = (gen() % 2 ? gen() % 400 : 0);
                trial(x, d, m);
            }
        }
    }
    std::cout << "PASS " << cases << " layouts, " << total << " vector positions\n";
}
