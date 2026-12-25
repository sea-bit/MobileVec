#ifndef BASELINE_SWEEP_UTILS_H_
#define BASELINE_SWEEP_UTILS_H_

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

inline std::vector<int> parse_nprobe_list(const std::string &text) {
    std::vector<int> values;
    std::size_t start = 0;

    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::size_t end = comma == std::string::npos ? text.size() : comma;
        std::string token = text.substr(start, end - start);

        const std::size_t first = token.find_first_not_of(" \t\r\n");
        if (first != std::string::npos) {
            const std::size_t last = token.find_last_not_of(" \t\r\n");
            token = token.substr(first, last - first + 1);
            const int value = std::stoi(token);
            if (value <= 0) {
                throw std::invalid_argument("nprobe values must be positive");
            }
            values.push_back(value);
        }

        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }

    if (values.empty()) {
        throw std::invalid_argument("nprobe list is empty");
    }
    return values;
}

template <typename Id>
inline float recall_at_k(const std::vector<int> &gt, const std::vector<Id> &pred, int k) {
    if (k <= 0) {
        return 0.0f;
    }

    const int gt_take = std::min(k, static_cast<int>(gt.size()));
    std::unordered_set<long long> gt_set;
    gt_set.reserve(static_cast<std::size_t>(gt_take) * 2 + 1);
    for (int i = 0; i < gt_take; ++i) {
        gt_set.insert(static_cast<long long>(gt[static_cast<std::size_t>(i)]));
    }

    int hits = 0;
    const int pred_take = std::min(k, static_cast<int>(pred.size()));
    for (int i = 0; i < pred_take; ++i) {
        if (gt_set.count(static_cast<long long>(pred[static_cast<std::size_t>(i)])) != 0) {
            ++hits;
        }
    }
    return hits / static_cast<float>(k);
}

inline double qps_from_latency_ms(double avg_latency_ms) {
    return avg_latency_ms > 0.0 ? 1000.0 / avg_latency_ms : 0.0;
}

struct CommonSweepOptions {
    std::string dataset = "sift";
    std::string base_file = "data/sift/sift_base.fvecs";
    std::string query_file = "data/sift/sift_query.fvecs";
    std::string gt_file = "data/sift/sift_groundtruth.ivecs";
    std::string nprobe_csv = "1,2,5,10,20,30,50,80,100";
    std::string top_candidates_csv;
    int nlist = 1000;
    int top_candidates = 100;
    int topk = 10;
    std::size_t max_queries = 0;
    double target_recall10 = 0.0;
    bool stop_after_target = false;
};

inline void print_common_usage(const char *binary) {
    std::cerr << "Usage: " << binary << " [options]\n"
              << "  --dataset NAME           default: sift\n"
              << "  --base PATH              default: data/sift/sift_base.fvecs\n"
              << "  --query PATH             default: data/sift/sift_query.fvecs\n"
              << "  --groundtruth PATH       default: data/sift/sift_groundtruth.ivecs\n"
              << "  --nlist N                default: 1000\n"
              << "  --nprobe-list CSV        default: 1,2,5,10,20,30,50,80,100\n"
              << "  --top-candidates N       default: 100 (IVF-Flat/IVF-PQ)\n"
              << "  --top-candidates-list CSV  IVFPQ only; overrides --top-candidates\n"
              << "  --topk N                 default: 10\n"
              << "  --max-queries N          default: all queries\n"
              << "  --target-recall10 X      stop target, e.g. 0.99\n"
              << "  --stop-after-target      stop after Recall@10 reaches target\n";
}

inline bool parse_common_option(int &i, int argc, char **argv, CommonSweepOptions &options) {
    const std::string arg = argv[i];
    auto need_value = [&](const char *name) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument(std::string("missing value for ") + name);
        }
        ++i;
        return argv[i];
    };

    if (arg == "--base") {
        options.base_file = need_value("--base");
        return true;
    }
    if (arg == "--dataset") {
        options.dataset = need_value("--dataset");
        return true;
    }
    if (arg == "--query") {
        options.query_file = need_value("--query");
        return true;
    }
    if (arg == "--groundtruth") {
        options.gt_file = need_value("--groundtruth");
        return true;
    }
    if (arg == "--nlist") {
        options.nlist = std::stoi(need_value("--nlist"));
        return true;
    }
    if (arg == "--nprobe-list") {
        options.nprobe_csv = need_value("--nprobe-list");
        return true;
    }
    if (arg == "--top-candidates") {
        options.top_candidates = std::stoi(need_value("--top-candidates"));
        return true;
    }
    if (arg == "--top-candidates-list") {
        options.top_candidates_csv = need_value("--top-candidates-list");
        return true;
    }
    if (arg == "--topk") {
        options.topk = std::stoi(need_value("--topk"));
        return true;
    }
    if (arg == "--max-queries") {
        options.max_queries = static_cast<std::size_t>(std::stoull(need_value("--max-queries")));
        return true;
    }
    if (arg == "--target-recall10") {
        options.target_recall10 = std::stod(need_value("--target-recall10"));
        return true;
    }
    if (arg == "--stop-after-target") {
        options.stop_after_target = true;
        return true;
    }
    return false;
}

inline void validate_common_options(const CommonSweepOptions &options) {
    if (options.nlist <= 0) {
        throw std::invalid_argument("nlist must be positive");
    }
    if (options.top_candidates <= 0) {
        throw std::invalid_argument("top_candidates must be positive");
    }
    if (options.topk <= 0) {
        throw std::invalid_argument("topk must be positive");
    }
}

inline void print_csv_header() {
    std::cout << "method,dataset,nbase,nquery,dim,nlist,nprobe,top_candidates,topk,"
              << "train_s,add_s,recall_at_1,recall_at_10,avg_latency_ms,"
              << "min_latency_ms,max_latency_ms,approx_avg_ms,rerank_avg_ms,qps\n";
}

#endif
