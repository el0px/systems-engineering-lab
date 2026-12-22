#pragma once

#include "benchmark_config.hpp"
#include "statistics.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <vector>
#include <optional>
#include <string>
#include <stdexcept>
#include <cmath>
#include <cstdint>

struct BenchmarkResult {
    std::uint64_t result;
    double total_ms;
    std::optional<double> kernel_ms;
};

template<typename Executor>
void run_benchmark(
    const std::string& device,
    const std::string& backend,
    const std::string& filename,
    Executor&& execute
) {
    namespace config = benchmark_config;

    const auto parent =
        std::filesystem::path(filename).parent_path();

    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    std::ofstream csv(filename);

    if (!csv) {
        throw std::runtime_error(
            "Cannot open benchmark CSV"
        );
    }

    csv << "device,backend,iterations,run,"
           "kernel_ms,total_ms,correct\n";

    csv << std::fixed << std::setprecision(9);
    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n=== DEVICE BENCHMARK ===\n";
    std::cout << "Device: " << device << '\n';
    std::cout << "Backend: " << backend << '\n';
    std::cout << "Warmup runs: "
              << config::WARMUP_RUNS << '\n';
    std::cout << "Measured runs: "
              << config::MEASURED_RUNS << '\n';

    for (auto n : config::WORKLOADS) {
        const auto expected = config::expected_sum(n);

        auto validate = [&](const BenchmarkResult& r) {
            if (r.result != expected) {
                throw std::runtime_error(
                    "Incorrect result at workload " +
                    std::to_string(n)
                );
            }

            if (!std::isfinite(r.total_ms) ||
                r.total_ms <= 0) {
                throw std::runtime_error(
                    "Invalid execution timing"
                );
            }

            if (r.kernel_ms &&
                (!std::isfinite(*r.kernel_ms) ||
                 *r.kernel_ms < 0)) {
                throw std::runtime_error(
                    "Invalid kernel timing"
                );
            }
        };

        // Warm up the execution backend.
        for (std::size_t i = 0;
             i < config::WARMUP_RUNS; ++i) {
            validate(execute(n));
        }

        std::vector<double> total_samples;
        std::vector<double> kernel_samples;

        total_samples.reserve(config::MEASURED_RUNS);
        kernel_samples.reserve(config::MEASURED_RUNS);

        // Collect measured executions.
        for (std::size_t run = 1;
             run <= config::MEASURED_RUNS; ++run) {

            BenchmarkResult r = execute(n);

            validate(r);

            total_samples.push_back(r.total_ms);

            if (r.kernel_ms) {
                kernel_samples.push_back(*r.kernel_ms);
            }

            csv << device << ','
                << backend << ','
                << n << ','
                << run << ',';

            if (r.kernel_ms) {
                csv << *r.kernel_ms;
            }

            csv << ','
                << r.total_ms
                << ",1\n";
        }

        auto stats = calculate_statistics(total_samples);

        double throughput =
            static_cast<double>(n) /
            (stats.median / 1000.0);

        std::cout << "\nIterations: " << n << '\n';
        std::cout << "Mean: " << stats.mean << " ms\n";
        std::cout << "Median: " << stats.median << " ms\n";
        std::cout << "P95: " << stats.p95 << " ms\n";
        std::cout << "Minimum: " << stats.minimum << " ms\n";
        std::cout << "Maximum: " << stats.maximum << " ms\n";
        std::cout << "Stddev: "
                  << stats.standard_deviation << " ms\n";

        if (!kernel_samples.empty()) {
            auto kernel_stats =
                calculate_statistics(kernel_samples);

            std::cout << "Kernel median: "
                      << kernel_stats.median
                      << " ms\n";
        }

        std::cout << "Throughput: "
                  << throughput / 1e9
                  << " billion iterations/sec\n";

        std::cout << "Correct: "
                  << config::MEASURED_RUNS
                  << "/" << config::MEASURED_RUNS
                  << '\n';

        csv.flush();

        if (!csv) {
            throw std::runtime_error(
                "Benchmark CSV write failed"
            );
        }
    }

    std::cout << "\nALL BENCHMARKS PASSED\n";
    std::cout << "Results saved to: "
              << filename << '\n';
}
