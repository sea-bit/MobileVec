#include "hnswlib/hnswlib.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    hnswlib::L2Space space(128);
    hnswlib::HierarchicalNSW<float> graph(&space, argv[1]);
    std::vector<int32_t> ids(graph.cur_element_count);
    for (uint32_t i = 0; i < ids.size(); ++i)
        ids[i] = graph.getExternalLabel(i);
    std::ofstream out(argv[2], std::ios::binary);
    auto i32 = [&](int32_t x) { out.write(reinterpret_cast<const char *>(&x), 4); };
    i32(0x57414e4e);
    i32(ids.size());
    i32(graph.maxlevel_ + 1);
    i32(ids.at(graph.enterpoint_node_));
    i32(graph.M_);
    i32(graph.ef_construction_);
    uint64_t edges = 0;
    for (int layer = 0; layer <= graph.maxlevel_; ++layer) {
        int32_t count = 0;
        for (auto level : graph.element_levels_)
            if (level >= layer)
                ++count;
        i32(count);
        for (uint32_t i = 0; i < ids.size(); ++i) {
            if (graph.element_levels_[i] < layer)
                continue;
            auto *link = graph.get_linklist_at_level(i, layer);
            auto *neighbor = reinterpret_cast<hnswlib::tableint *>(link + 1);
            int32_t degree = graph.getListCount(link);
            i32(ids[i]);
            i32(degree);
            edges += degree;
            for (int j = 0; j < degree; ++j) {
                auto k = neighbor[j];
                i32(ids.at(k));
                auto distance = std::sqrt(graph.fstdistfunc_(
                    graph.getDataByInternalId(i), graph.getDataByInternalId(k), graph.dist_func_param_));
                out.write(reinterpret_cast<const char *>(&distance), 4);
            }
        }
    }
    std::cerr << "nodes=" << ids.size() << " edges=" << edges << " bytes=" << out.tellp() << "\n";
    return out ? 0 : 1;
}
