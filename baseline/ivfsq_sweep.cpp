#define main ivfsq_original_main
#include "ivfsq.cpp"
#undef main

#include "sweep_utils.h"

int main(int argc, char **argv) {
    try {
        CommonSweepOptions options;
        int kmeans_iters = 20;
        std::size_t max_train_points = 20000;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_common_usage(argv[0]);
                std::cerr << "  --kmeans-iters N         default: 20\n"
                          << "  --max-train-points N    default: 20000\n";
                return 0;
            }
            if (arg == "--kmeans-iters") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for --kmeans-iters");
                }
                kmeans_iters = std::stoi(argv[++i]);
                continue;
            }
            if (arg == "--max-train-points") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("missing value for --max-train-points");
                }
                max_train_points = static_cast<std::size_t>(std::stoull(argv[++i]));
                continue;
            }
            if (!parse_common_option(i, argc, argv, options)) {
                throw std::invalid_argument("unknown option: " + arg);
            }
        }
        validate_common_options(options);
        const std::vector<int> nprobes = parse_nprobe_list(options.nprobe_csv);

        FvecsData database = read_fvecs_flat(options.base_file);
        FvecsData queries = read_fvecs_flat(options.query_file);
        std::vector<std::vector<int>> groundtruth = read_ivecs(options.gt_file);

        if (queries.d != database.d) {
            throw std::runtime_error("query dimension mismatch");
        }
        if (groundtruth.size() < queries.n) {
            throw std::runtime_error("groundtruth size is smaller than query size");
        }

        const std::size_t nq =
            options.max_queries == 0 ? queries.n : std::min(options.max_queries, queries.n);
        IVFIndexFlat index(database.d, options.nlist);

        const auto train_start = high_resolution_clock::now();
        index.train(database.n, database.data.data(), kmeans_iters, max_train_points, false);
        const auto train_end = high_resolution_clock::now();
        const double train_s = duration_cast<milliseconds>(train_end - train_start).count() / 1000.0;

        const auto add_start = high_resolution_clock::now();
        index.add(database.n, database.data.data());
        const auto add_end = high_resolution_clock::now();
        const double add_s = duration_cast<milliseconds>(add_end - add_start).count() / 1000.0;

        print_csv_header();
        for (int nprobe : nprobes) {
            index.nprobe = nprobe;

            std::vector<std::vector<idx_t>> final_results(nq, std::vector<idx_t>(options.topk, -1));
            std::vector<float> distances(static_cast<std::size_t>(options.topk));
            std::vector<idx_t> labels(static_cast<std::size_t>(options.topk));
            double total_time = 0.0;
            std::vector<double> per_query_time(nq, 0.0);

            for (std::size_t i = 0; i < nq; ++i) {
                const float *query_ptr = queries.data.data() + i * database.d;
                const auto start = high_resolution_clock::now();
                index.search(1, query_ptr, options.topk, distances.data(), labels.data());
                const auto end = high_resolution_clock::now();

                const double elapsed_ms = duration_cast<microseconds>(end - start).count() / 1000.0;
                total_time += elapsed_ms;
                per_query_time[i] = elapsed_ms;

                for (int j = 0; j < options.topk; ++j) {
                    final_results[i][static_cast<std::size_t>(j)] = labels[static_cast<std::size_t>(j)];
                }
            }

            double recall1 = 0.0;
            double recall10 = 0.0;
            for (std::size_t i = 0; i < nq; ++i) {
                recall1 += recall_at_k(groundtruth[i], final_results[i], 1);
                recall10 += recall_at_k(groundtruth[i], final_results[i], 10);
            }
            const double recall1_avg = recall1 / static_cast<double>(nq);
            const double recall10_avg = recall10 / static_cast<double>(nq);

            const double avg_total_ms = total_time / static_cast<double>(nq);
            const double min_ms = *std::min_element(per_query_time.begin(), per_query_time.end());
            const double max_ms = *std::max_element(per_query_time.begin(), per_query_time.end());

            std::cout << "IVF-SQ," << options.dataset << "," << database.n << ',' << nq << ',' << database.d
                      << ',' << options.nlist << ',' << nprobe << ',' << options.top_candidates << ','
                      << options.topk << ',' << std::fixed << std::setprecision(6) << train_s << ','
                      << add_s << ',' << recall1_avg << ',' << recall10_avg << ',' << avg_total_ms << ','
                      << min_ms << ',' << max_ms << ',' << avg_total_ms << ',' << 0.0 << ','
                      << qps_from_latency_ms(avg_total_ms) << '\n';
            if (options.stop_after_target && options.target_recall10 > 0.0 &&
                recall10_avg >= options.target_recall10) {
                break;
            }
        }
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
