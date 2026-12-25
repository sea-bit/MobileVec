#pragma once
#include <cstdint>
#include <cstring>
#include <algorithm>

struct ShardLayout {
    uint32_t rows = 1, width = 1, used = 0;
    static ShardLayout make(uint32_t count, uint32_t max_rows) {
        const uint32_t actual = std::max(1u, count);
        const uint32_t width = (actual - 1) / max_rows + 1;
        return {(actual - 1) / width + 1, width, 0};
    }
    void add(uint32_t cluster, uint32_t count, uint32_t probes, uint32_t dim, uint8_t *q, int32_t *sizes) {

        while (count) {
            const uint32_t row = used / width;
            const uint32_t span = std::min(count, width - used % width);
            const size_t index = size_t(row) * probes + cluster;
            sizes[index] = int32_t(span);
            if (row)
                std::memcpy(q + index * dim, q + size_t(cluster) * dim, dim);
            used += span;
            count -= span;
        }
    }
};
