#define main ivfpq_original_main
#include "ivfpq.cpp"
#undef main

#include "sweep_utils.h"

int main(int argc, char **argv) {
    try {
        CommonSweepOptions options;
        int M = 16;
        int nbits = 8;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_common_usage(argv[0]);
                std::cerr << "  --M N                    default: 16\n"
                          << "  --nbits N                default: 8\n";
                return 0;
            }
            if (arg == "--M") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for --M");
                }
                M = std::stoi(argv[++i]);
                continue;
            }
            if (arg == "--nbits") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for --nbits");
                }
                nbits = std::stoi(argv[++i]);
                continue;
            }
            if (!parse_common_option(i, argc, argv, options)) {
                throw std::invalid_argument("unknown option: " + arg);
            }
        }
        validate_common_options(options);
        const std::vector<int> nprobes = parse_nprobe_list(options.nprobe_csv);
        const std::vector<int> top_candidates_list = options.top_candidates_csv.empty()
                                                         ? std::vector<int>{options.top_candidates}
                                                         : parse_nprobe_list(options.top_candidates_csv);

        const auto database = read_fvecs_flat(options.base_file);
        const auto queries = read_fvecs_flat(options.query_file);
        const auto groundtruth = read_ivecs(options.gt_file);

        if (queries.d != database.d) {
            throw std::runtime_error("query dimension mismatch");
        }
        if (groundtruth.size() < queries.n) {
            throw std::runtime_error("groundtruth size is smaller than query size");
        }

        const std::size_t nq =
            options.max_queries == 0 ? queries.n : std::min(options.max_queries, queries.n);
        IVFPQIndex index(database.d, options.nlist, M, nbits);

        const auto train_start = high_resolution_clock::now();
        index.train(database);
        const auto train_end = high_resolution_clock::now();
        const double train_s = duration_cast<milliseconds>(train_end - train_start).count() / 1000.0;

        const auto add_start = high_resolution_clock::now();
        index.add(database);
        const auto add_end = high_resolution_clock::now();
        const double add_s = duration_cast<milliseconds>(add_end - add_start).count() / 1000.0;

        print_csv_header();
        bool reached_target = false;
        for (int top_candidates : top_candidates_list) {
            for (int nprobe : nprobes) {
                std::vector<std::vector<int>> final_results(nq, std::vector<int>(options.topk, -1));
                double total_approx_time = 0.0;
                double total_rerank_time = 0.0;
                std::vector<double> per_query_time(nq, 0.0);

                for (std::size_t i = 0; i < nq; ++i) {
                    const float *query_ptr = queries.row(i);

                    const auto approx_start = high_resolution_clock::now();
                    const std::vector<std::pair<float, int>> candidates =
                        index.search_approx(query_ptr, top_candidates, nprobe);
                    const auto approx_end = high_resolution_clock::now();
                    const double approx_ms =
                        duration_cast<microseconds>(approx_end - approx_start).count() / 1000.0;

                    const auto rerank_start = high_resolution_clock::now();
                    std::vector<std::pair<float, int>> exact_dist;
                    exact_dist.reserve(candidates.size());
                    std::unordered_set<int> seen;
                    seen.reserve(candidates.size() * 2 + 1);
                    for (const auto &candidate : candidates) {
                        const int idx = candidate.second;
                        if (idx < 0 || idx >= static_cast<int>(database.n)) {
                            continue;
                        }
                        if (!seen.insert(idx).second) {
                            continue;
                        }
                        const float dist = l2_distance_ptr(
                            query_ptr, database.row(static_cast<std::size_t>(idx)), database.d);
                        exact_dist.emplace_back(dist, idx);
                    }

                    std::sort(exact_dist.begin(), exact_dist.end());
                    const int take = std::min(options.topk, static_cast<int>(exact_dist.size()));
                    for (int j = 0; j < take; ++j) {
                        final_results[i][static_cast<std::size_t>(j)] =
                            exact_dist[static_cast<std::size_t>(j)].second;
                    }

                    const auto rerank_end = high_resolution_clock::now();
                    const double rerank_ms =
                        duration_cast<microseconds>(rerank_end - rerank_start).count() / 1000.0;

                    total_approx_time += approx_ms;
                    total_rerank_time += rerank_ms;
                    per_query_time[i] = approx_ms + rerank_ms;
                }

                double recall1 = 0.0;
                double recall10 = 0.0;
                for (std::size_t i = 0; i < nq; ++i) {
                    recall1 += recall_at_k(groundtruth[i], final_results[i], 1);
                    recall10 += recall_at_k(groundtruth[i], final_results[i], 10);
                }
                const double recall1_avg = recall1 / static_cast<double>(nq);
                const double recall10_avg = recall10 / static_cast<double>(nq);

                const double avg_approx_ms = total_approx_time / static_cast<double>(nq);
                const double avg_rerank_ms = total_rerank_time / static_cast<double>(nq);
                const double avg_total_ms =
                    (total_approx_time + total_rerank_time) / static_cast<double>(nq);
                const double min_ms = *std::min_element(per_query_time.begin(), per_query_time.end());
                const double max_ms = *std::max_element(per_query_time.begin(), per_query_time.end());

                std::cout << "IVF-PQ," << options.dataset << "," << database.n << ',' << nq << ','
                          << database.d << ',' << options.nlist << ',' << nprobe << ',' << top_candidates
                          << ',' << options.topk << ',' << std::fixed << std::setprecision(6) << train_s
                          << ',' << add_s << ',' << recall1_avg << ',' << recall10_avg << ','
                          << avg_total_ms << ',' << min_ms << ',' << max_ms << ',' << avg_approx_ms << ','
                          << avg_rerank_ms << ',' << qps_from_latency_ms(avg_total_ms) << '\n';
                if (options.stop_after_target && options.target_recall10 > 0.0 &&
                    recall10_avg >= options.target_recall10) {
                    reached_target = true;
                    break;
                }
            }
            if (reached_target) {
                break;
            }
        }
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
