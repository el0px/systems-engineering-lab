#pragma once

#include "statistics.hpp"
#include "parallel_executor.hpp"
#include "remote_executor.hpp"
#include "network.hpp"

#include <chrono>
#include <vector>
#include <stdexcept>
#include <algorithm>

struct CalibrationResult {
    SampleStatistics local_throughput;
    SampleStatistics remote_throughput;
    SampleStatistics local_execution_ms;
    SampleStatistics remote_execution_ms;
    SampleStatistics remote_overhead_ms;
    SampleStatistics heartbeat_ms;
};

inline double measure_heartbeat(int fd) {
    auto start = std::chrono::steady_clock::now();

    if (!send_message(
        fd,
        MessageType::HEARTBEAT,
        {}
    )) {
        throw std::runtime_error(
            "Heartbeat send failed"
        );
    }

    Message response{};

    if (!recv_message(fd, response)) {
        throw std::runtime_error(
            "Heartbeat receive failed"
        );
    }

    if (response.type != MessageType::HEARTBEAT ||
        !response.payload.empty()) {
        throw std::runtime_error(
            "Invalid heartbeat response"
        );
    }

    auto end = std::chrono::steady_clock::now();

    return std::chrono::duration<
        double, std::milli
    >(end - start).count();
}

inline CalibrationResult calibrate_cluster(
    ThreadPool& pool,
    int remote_fd,
    uint64_t iterations = 1000000000ULL,
    int warmup_runs = 2,
    int measured_runs = 10
) {
    if (iterations == 0 ||
        iterations > 1000000000ULL ||
        warmup_runs < 0 ||
        measured_runs <= 0) {
        throw std::invalid_argument(
            "Invalid calibration parameters"
        );
    }

    Task task{
        1,
        TaskType::SUM_RANGE,
        1,
        iterations
    };

    uint64_t expected =
        iterations * (iterations + 1) / 2;

    std::vector<double> local_rates;
    std::vector<double> remote_rates;
    std::vector<double> local_times;
    std::vector<double> remote_times;
    std::vector<double> overhead_times;
    std::vector<double> heartbeat_times;

    // Warmup phase

    for (int i = 0; i < warmup_runs; ++i) {
        measure_heartbeat(remote_fd);

        auto local = execute_parallel(pool, task);
        auto remote = execute_remote(remote_fd, task);

        if (local.result != expected ||
            remote.result != expected) {
            throw std::runtime_error(
                "Warmup result incorrect"
            );
        }
    }

    // Measurement phase

    for (int i = 0; i < measured_runs; ++i) {
        task.id = static_cast<uint64_t>(i) + 1;

        double heartbeat =
            measure_heartbeat(remote_fd);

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
                "Calibration result incorrect"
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

        if (local_ms <= 0 || remote_ms <= 0) {
            throw std::runtime_error(
                "Invalid execution duration"
            );
        }

        double overhead_ms = std::max(
            0.0,
            round_trip_ms - remote_ms
        );

        local_rates.push_back(
            iterations / (local_ms / 1000.0)
        );

        remote_rates.push_back(
            iterations / (remote_ms / 1000.0)
        );

        local_times.push_back(local_ms);
        remote_times.push_back(remote_ms);
        overhead_times.push_back(overhead_ms);
        heartbeat_times.push_back(heartbeat);
    }

    return CalibrationResult{
        calculate_statistics(local_rates),
        calculate_statistics(remote_rates),
        calculate_statistics(local_times),
        calculate_statistics(remote_times),
        calculate_statistics(overhead_times),
        calculate_statistics(heartbeat_times)
    };
}
