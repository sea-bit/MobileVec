#include "sweep_utils.h"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    const std::vector<int> parsed = parse_nprobe_list("1, 10,20, 50");
    const std::vector<int> expected = {1, 10, 20, 50};
    if (parsed != expected) {
        std::cerr << "parse_nprobe_list failed\n";
        return 1;
    }

    const std::vector<int> gt = {7, 8, 9, 10};
    const std::vector<int> pred = {7, 11, 9, 12};
    const float r1 = recall_at_k(gt, pred, 1);
    const float r4 = recall_at_k(gt, pred, 4);
    if (std::fabs(r1 - 1.0f) > 1e-6f || std::fabs(r4 - 0.5f) > 1e-6f) {
        std::cerr << "recall_at_k failed\n";
        return 1;
    }

    const double qps = qps_from_latency_ms(2.0);
    if (std::fabs(qps - 500.0) > 1e-9) {
        std::cerr << "qps_from_latency_ms failed\n";
        return 1;
    }

    CommonSweepOptions options;
    const char *argv_values[] = {
        "prog",
        "--dataset",
        "gist",
        "--base",
        "data/gist/gist_base.fvecs",
        "--query",
        "data/gist/gist_query.fvecs",
        "--groundtruth",
        "data/gist/gist_groundtruth.ivecs",
    };
    int argc = static_cast<int>(sizeof(argv_values) / sizeof(argv_values[0]));
    char **argv = const_cast<char **>(argv_values);
    for (int i = 1; i < argc; ++i) {
        if (!parse_common_option(i, argc, argv, options)) {
            std::cerr << "parse_common_option rejected a valid option\n";
            return 1;
        }
    }
    if (options.dataset != "gist" || options.base_file != "data/gist/gist_base.fvecs" ||
        options.query_file != "data/gist/gist_query.fvecs" ||
        options.gt_file != "data/gist/gist_groundtruth.ivecs") {
        std::cerr << "parse_common_option failed to set dataset paths\n";
        return 1;
    }

    return 0;
}
