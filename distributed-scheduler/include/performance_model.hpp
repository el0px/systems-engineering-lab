#pragma once

#include "regression.hpp"
#include "statistics.hpp"
#include "parallel_executor.hpp"
#include "remote_executor.hpp"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string>

struct PerformanceSample {
    uint64_t iterations;
    double local_ms;
    double remote_ms;
    double remote_overhead_ms;
};

struct ClusterPerformanceModel {
    LinearModel local_model;
    LinearModel remote_model;
    SampleStatistics overhead;
    std::vector<PerformanceSample> samples;
};

inline ClusterPerformanceModel train_performance_model(
    ThreadPool& pool,
    int remote_fd,
    int measured_runs = 10,
    int warmup_runs = 2
) {
    if (measured_runs <= 0 || warmup_runs < 0) {
        throw std::invalid_argument(
            "Invalid calibration configuration"
        );
    }

    const std::vector<uint64_t> workloads{
        1000000ULL,
        10000000ULL,
        50000000ULL,
        100000000ULL,
        500000000ULL,
        1000000000ULL
    };

    std::vector<RegressionSample> local_training;
    std::vector<RegressionSample> remote_training;

    std::vector<double> overhead_samples;
    std::vector<PerformanceSample> all_samples;

    uint64_t task_id = 1;

    for (uint64_t iterations : workloads) {
        std::vector<double> local_times;
        std::vector<double> remote_times;
        std::vector<double> overhead_times;

        uint64_t expected =
            iterations * (iterations + 1) / 2;

        for (int i = -warmup_runs;
             i < measured_runs;
             ++i) {

            Task task{
                task_id++,
                TaskType::SUM_RANGE,
                1,
                iterations
            };

            TaskResult local =
                execute_parallel(pool, task);

            auto remote_start =
                std::chrono::steady_clock::now();

            TaskResult remote =
                execute_remote(remote_fd, task);

            auto remote_end =
                std::chrono::steady_clock::now();

            if (local.result != expected ||
                remote.result != expected) {
                throw std::runtime_error(
                    "Incorrect calibration result"
                );
            }

            double local_ms =
                local.execution_time_ns / 1e6;

            double remote_ms =
                remote.execution_time_ns / 1e6;

            double round_trip_ms =
                std::chrono::duration<
                    double, std::milli
                >(remote_end - remote_start).count();

            double overhead_ms = std::max(
                0.0,
                round_trip_ms - remote_ms
            );

            // Exclude warmup runs.

            if (i < 0) {
                continue;
            }

            local_times.push_back(local_ms);
            remote_times.push_back(remote_ms);
            overhead_times.push_back(overhead_ms);
            overhead_samples.push_back(overhead_ms);

            all_samples.push_back(
                PerformanceSample{
                    iterations,
                    local_ms,
                    remote_ms,
                    overhead_ms
                }
            );
        }

        auto local_stats =
            calculate_statistics(local_times);

        auto remote_stats =
            calculate_statistics(remote_times);

        auto overhead_stats =
            calculate_statistics(overhead_times);

        double millions = iterations / 1e6;

        local_training.push_back({
            millions,
            local_stats.median
        });

        remote_training.push_back({
            millions,
            remote_stats.median
        });

        std::cout << "\nWorkload: "
                  << millions << "M iterations\n";

        std::cout << "Local median: "
                  << local_stats.median << " ms\n";

        std::cout << "Remote median: "
                  << remote_stats.median << " ms\n";

        std::cout << "Overhead median: "
                  << overhead_stats.median << " ms\n";
    }

    return ClusterPerformanceModel{
        fit_linear_regression(local_training, true),
        fit_linear_regression(remote_training, true),
        calculate_statistics(overhead_samples),
        std::move(all_samples)
    };
}

inline void export_performance_samples(
    const ClusterPerformanceModel& model,
    const std::string& filename
) {
    std::ofstream file(filename);

    if (!file) {
        throw std::runtime_error(
            "Cannot open performance data file"
        );
    }

    file << std::fixed << std::setprecision(9);

    file << "iterations,local_ms,remote_ms,"
         << "remote_overhead_ms\n";

    for (const auto& sample : model.samples) {
        file << sample.iterations << ','
             << sample.local_ms << ','
             << sample.remote_ms << ','
             << sample.remote_overhead_ms << '\n';
    }

    if (!file) {
        throw std::runtime_error(
            "Failed to write performance data"
        );
    }
}
