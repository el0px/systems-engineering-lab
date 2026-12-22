#pragma once

#include "model_scheduler.hpp"
#include "statistics.hpp"

#include <cstdint>
#include <vector>
#include <optional>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>

struct SessionObservation {
    uint64_t iterations;

    ExecutionMode mode;

    double predicted_ms;
    double actual_ms;

    double inference_us;
    double learning_us;

    std::optional<double> baseline_ms;
};

class SessionStatistics {
private:
    uint64_t completed = 0;

    uint64_t local_only = 0;
    uint64_t remote_only = 0;
    uint64_t distributed = 0;

    uint64_t total_iterations = 0;

    double total_execution_ms = 0.0;
    double total_inference_us = 0.0;
    double total_learning_us = 0.0;

    double absolute_error_sum = 0.0;
    double squared_error_sum = 0.0;
    double percentage_error_sum = 0.0;

    double baseline_total_ms = 0.0;
    double benchmark_execution_ms = 0.0;

    uint64_t benchmark_count = 0;
    uint64_t benchmark_wins = 0;

    uint64_t checkpoint_count = 0;
    double checkpoint_total_ms = 0.0;

    std::vector<double> execution_samples;

public:
    void reserve(std::size_t count) {
        execution_samples.reserve(count);
    }

    void observe(
        const SessionObservation& observation
    ) {
        if (observation.iterations == 0 ||
            !std::isfinite(observation.actual_ms) ||
            !std::isfinite(observation.predicted_ms) ||
            observation.actual_ms <= 0.0 ||
            observation.predicted_ms <= 0.0 ||
            !std::isfinite(observation.inference_us) ||
            !std::isfinite(observation.learning_us) ||
            observation.inference_us < 0.0 ||
            observation.learning_us < 0.0) {

            throw std::invalid_argument(
                "Invalid session observation"
            );
        }

        if (observation.baseline_ms.has_value() &&
            (!std::isfinite(*observation.baseline_ms) ||
             *observation.baseline_ms <= 0.0)) {

            throw std::invalid_argument(
                "Invalid benchmark observation"
            );
        }

        execution_samples.push_back(
            observation.actual_ms
        );

        ++completed;

        total_iterations +=
            observation.iterations;

        total_execution_ms +=
            observation.actual_ms;

        total_inference_us +=
            observation.inference_us;

        total_learning_us +=
            observation.learning_us;

        switch (observation.mode) {
            case ExecutionMode::LOCAL_ONLY:
                ++local_only;
                break;

            case ExecutionMode::REMOTE_ONLY:
                ++remote_only;
                break;

            case ExecutionMode::DISTRIBUTED:
                ++distributed;
                break;
        }

        double error =
            observation.actual_ms -
            observation.predicted_ms;

        absolute_error_sum += std::abs(error);

        squared_error_sum += error * error;

        percentage_error_sum +=
            std::abs(error) /
            observation.actual_ms * 100.0;

        if (observation.baseline_ms.has_value()) {
            ++benchmark_count;

            baseline_total_ms +=
                *observation.baseline_ms;

            benchmark_execution_ms +=
                observation.actual_ms;

            if (observation.actual_ms <
                *observation.baseline_ms) {

                ++benchmark_wins;
            }
        }
    }

    void record_checkpoint(double elapsed_ms) {
        if (!std::isfinite(elapsed_ms) ||
            elapsed_ms < 0.0) {

            throw std::invalid_argument(
                "Invalid checkpoint duration"
            );
        }

        ++checkpoint_count;
        checkpoint_total_ms += elapsed_ms;
    }

    uint64_t count() const {
        return completed;
    }

    double mae() const {
        return completed == 0
            ? 0.0
            : absolute_error_sum / completed;
    }

    double rmse() const {
        return completed == 0
            ? 0.0
            : std::sqrt(
                squared_error_sum / completed
              );
    }

    double mape() const {
        return completed == 0
            ? 0.0
            : percentage_error_sum / completed;
    }

    double execution_throughput() const {
        if (total_execution_ms <= 0.0) {
            return 0.0;
        }

        // Iterations per second.
        return total_iterations /
               (total_execution_ms / 1000.0);
    }

    double aggregate_speedup() const {
        if (benchmark_execution_ms <= 0.0) {
            return 0.0;
        }

        return baseline_total_ms /
               benchmark_execution_ms;
    }

    void print(double session_wall_ms) const {
        if (completed == 0) {
            std::cout << "No completed workloads\n";
            return;
        }

        auto timing =
            calculate_statistics(execution_samples);

        std::cout << std::fixed
                  << std::setprecision(6);

        std::cout
            << "\n--- Session Summary ---\n";

        std::cout << "Completed workloads: "
                  << completed << '\n';

        std::cout << "Total iterations: "
                  << total_iterations << '\n';

        std::cout << "\n--- Scheduling ---\n";

        std::cout << "Local only: "
                  << local_only << '\n';

        std::cout << "Remote only: "
                  << remote_only << '\n';

        std::cout << "Distributed: "
                  << distributed << '\n';

        std::cout << "\n--- Execution ---\n";

        std::cout << "Total execution time: "
                  << total_execution_ms
                  << " ms\n";

        std::cout << "Mean workload time: "
                  << timing.mean
                  << " ms\n";

        std::cout << "Median workload time: "
                  << timing.median
                  << " ms\n";

        std::cout << "P95 workload time: "
                  << timing.p95
                  << " ms\n";

        std::cout << "Maximum workload time: "
                  << timing.maximum
                  << " ms\n";

        std::cout << "Execution throughput: "
                  << execution_throughput() / 1e9
                  << " billion iterations/s\n";

        std::cout << "\n--- Prediction Accuracy ---\n";

        std::cout << "MAE: "
                  << mae()
                  << " ms\n";

        std::cout << "RMSE: "
                  << rmse()
                  << " ms\n";

        std::cout << "MAPE: "
                  << mape()
                  << "%\n";

        std::cout << "\n--- Runtime Overhead ---\n";

        std::cout << "Average inference: "
                  << total_inference_us / completed
                  << " us\n";

        std::cout << "Average learning: "
                  << total_learning_us / completed
                  << " us\n";

        std::cout << "Checkpoints: "
                  << checkpoint_count
                  << '\n';

        std::cout << "Total checkpoint time: "
                  << checkpoint_total_ms
                  << " ms\n";

        std::cout << "Amortized checkpoint cost: "
                  << checkpoint_total_ms *
                     1000.0 / completed
                  << " us/workload\n";

        std::cout << "Session wall time: "
                  << session_wall_ms
                  << " ms\n";

        if (session_wall_ms > 0.0) {
            std::cout << "End-to-end throughput: "
                      << total_iterations /
                         (session_wall_ms / 1000.0) /
                         1e9
                      << " billion iterations/s\n";
        }

        if (benchmark_count > 0) {
            std::cout << "\n--- Benchmark ---\n";

            std::cout << "Benchmark samples: "
                      << benchmark_count
                      << '\n';

            std::cout << "Aggregate speedup: "
                      << aggregate_speedup()
                      << "x\n";

            std::cout << "Benchmark win rate: "
                      << 100.0 * benchmark_wins /
                         benchmark_count
                      << "%\n";
        }
    }
};
