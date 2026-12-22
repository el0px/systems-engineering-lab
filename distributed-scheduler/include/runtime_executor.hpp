#pragma once

#include "parallel_executor.hpp"
#include "remote_executor.hpp"
#include "model_scheduler.hpp"

#include <chrono>
#include <future>
#include <optional>
#include <cstdint>
#include <stdexcept>

struct TimedRemoteResult {
    TaskResult result;
    double round_trip_ms;
};

inline TimedRemoteResult execute_remote_timed(
    int fd,
    const Task& task
) {
    auto start =
        std::chrono::steady_clock::now();

    auto result = execute_remote(fd, task);

    auto end =
        std::chrono::steady_clock::now();

    return {
        result,
        std::chrono::duration<double, std::milli>(
            end - start
        ).count()
    };
}

struct ExecutionMetrics {
    uint64_t result = 0;

    std::optional<double> local_compute_ms;
    std::optional<double> remote_compute_ms;
    std::optional<double> remote_round_trip_ms;

    double total_ms = 0.0;
};

inline ExecutionMetrics execute_decision(
    ThreadPool& pool,
    int remote_fd,
    const ModelSchedulingDecision& decision,
    uint64_t& next_task_id
) {
    ExecutionMetrics metrics;

    uint64_t total_iterations =
        decision.local_iterations +
        decision.remote_iterations;

    if (total_iterations == 0 ||
        total_iterations > 1000000000ULL) {

        throw std::invalid_argument(
            "Invalid execution workload"
        );
    }

    auto start =
        std::chrono::steady_clock::now();

    switch (decision.mode) {

        case ExecutionMode::LOCAL_ONLY: {
            Task task{
                next_task_id++,
                TaskType::SUM_RANGE,
                1,
                total_iterations
            };

            auto result =
                execute_parallel(pool, task);

            metrics.result = result.result;

            metrics.local_compute_ms =
                result.execution_time_ns / 1e6;

            break;
        }

        case ExecutionMode::REMOTE_ONLY: {
            Task task{
                next_task_id++,
                TaskType::SUM_RANGE,
                1,
                total_iterations
            };

            auto result =
                execute_remote_timed(
                    remote_fd,
                    task
                );

            metrics.result =
                result.result.result;

            metrics.remote_compute_ms =
                result.result.execution_time_ns /
                1e6;

            metrics.remote_round_trip_ms =
                result.round_trip_ms;

            break;
        }

        case ExecutionMode::DISTRIBUTED: {
            if (decision.local_iterations == 0 ||
                decision.remote_iterations == 0) {

                throw std::invalid_argument(
                    "Invalid distributed partition"
                );
            }

            Task local_task{
                next_task_id++,
                TaskType::SUM_RANGE,
                1,
                decision.local_iterations
            };

            Task remote_task{
                next_task_id++,
                TaskType::SUM_RANGE,
                decision.local_iterations + 1,
                total_iterations
            };

            auto remote_future =
                std::async(
                    std::launch::async,
                    execute_remote_timed,
                    remote_fd,
                    remote_task
                );

            auto local_result =
                execute_parallel(
                    pool,
                    local_task
                );

            auto remote_result =
                remote_future.get();

            metrics.result =
                local_result.result +
                remote_result.result.result;

            metrics.local_compute_ms =
                local_result.execution_time_ns /
                1e6;

            metrics.remote_compute_ms =
                remote_result.result
                    .execution_time_ns / 1e6;

            metrics.remote_round_trip_ms =
                remote_result.round_trip_ms;

            break;
        }
    }

    auto end =
        std::chrono::steady_clock::now();

    metrics.total_ms =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();

    uint64_t expected =
        total_iterations *
        (total_iterations + 1) / 2;

    if (metrics.result != expected) {
        throw std::runtime_error(
            "Workload verification failed"
        );
    }

    return metrics;
}
