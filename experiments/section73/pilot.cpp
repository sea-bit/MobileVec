#define main payload_cli
#include "../../calculator/src/section73_payload.cpp"
#undef main
#include <omp.h>

int main(int argc, char **argv) {
    if (argc < 9) {
        std::cerr << "Usage: section73_pilot QUERY TRUTH ROUTE COUNT FLOAT GLOBAL CLUSTER PROBES...\n";
        return 1;
    }
    Rows queries(argv[1]), gt(argv[2]);
    int n = std::stoi(argv[4]);
    Package fp(argv[5]), global(argv[6]), cluster(argv[7]);
    if (queries.dim != D || gt.dim < 10 || n < 1 || static_cast<uint32_t>(n) > std::min(queries.n, gt.n) ||
        n > (D == 128 ? 2000 : 200))
        return 1;
    Router index(argv[3]);
    if (index.dim != D || fp.clusters != index.n || global.clusters != index.n ||
        cluster.clusters != index.n)
        return 1;
    std::cout << "probes,calibration_queries,scan,FP32,Global_SQ8,Cluster_SQ8\n";
    for (int pos = 8; pos < argc; ++pos) {
        int p = std::stoi(argv[pos]);
        if (p < 1 || static_cast<uint32_t>(p) > index.n)
            return 1;
        long long scanned = 0;
        int hits[3]{};
#pragma omp parallel reduction(+ : hits[:3], scanned)
        {
            Router router(argv[3]);
            Search one(fp), two(global), three(cluster);
            std::vector<uint32_t> ids(p);
#pragma omp for schedule(dynamic, 1)
            for (int ix = 0; ix < n; ++ix) {
                auto q = queries.row<float>(ix);
                auto truth = gt.row<uint32_t>(ix);
                auto res = router.search(q, p, p);
                for (int j = 0; j < p; j++)
                    ids[j] = res.top[j].second;
                int h = 0;
                for (auto runner : {&one, &two, &three}) {
                    auto x = runner->run(q, ids.data(), p);
                    if (h == 0)
                        scanned += x.scan;
                    for (auto i : x.ids)
                        hits[h] += (std::find(truth, truth + 10, i) != truth + 10);
                    h++;
                }
            }
        }
        std::cout << p << ',' << n << ',' << double(scanned) / n;
        for (auto v : hits)
            std::cout << ',' << double(v) / (n * 10);
        std::cout << std::endl;
    }
}
