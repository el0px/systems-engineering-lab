#pragma once

#include "adaptive_engine.hpp"
#include "runtime_executor.hpp"

#include <cstdint>
#include <chrono>
#include <stdexcept>
#include <algorithm>

struct ProbeResult {
    uint64_t iterations;

    double compute_ms;
    double round_trip_ms;
    double overhead_ms;
    double total_ms;

    bool remote_updated;
    bool latency_updated;
};

class RemoteProbe {
private:
    uint64_t interval;
    uint64_t last_remote_run = 0;
    uint64_t probe_count = 0;
    uint64_t total_iterations = 0;

    double total_probe_ms = 0.0;

public:
    explicit RemoteProbe(uint64_t probe_interval)
        : interval(probe_interval) {}

    void record_remote_execution(uint64_t run) {
        last_remote_run = run;
    }

    bool should_probe(uint64_t run) const {
        return interval > 0 &&
               run >= last_remote_run &&
               run - last_remote_run >= interval;
    }

    ProbeResult execute(
        int remote_fd,
        AdaptiveEngine& engine,
        uint64_t run,
        uint64_t& next_task_id
    ) {
        auto start =
            std::chrono::steady_clock::now();

        // Vary probe sizes to maintain
        // regression workload diversity.

        constexpr uint64_t sizes[] = {
            1000000ULL,
            10000000ULL,
            50000000ULL,
            100000000ULL
        };

        uint64_t iterations =
            sizes[probe_count % 4];

        Task task{
            next_task_id++,
            TaskType::SUM_RANGE,
            1,
            iterations
        };

        auto remote =
            execute_remote_timed(
                remote_fd,
                task
            );

        uint64_t expected =
            iterations *
            (iterations + 1) / 2;

        if (remote.result.result != expected) {
            throw std::runtime_error(
                "Remote probe verification failed"
            );
        }

        double compute_ms =
            remote.result.execution_time_ns / 1e6;

        double overhead_ms =
            std::max(
                0.0,
                remote.round_trip_ms - compute_ms
            );

        LearningObservation observation{
            0,
            iterations,
            std::nullopt,
            compute_ms,
            remote.round_trip_ms
        };

        auto update =
            engine.observe(observation);

        auto end =
            std::chrono::steady_clock::now();

        double total_ms =
            std::chrono::duration<
                double, std::milli
            >(end - start).count();

        ++probe_count;

        total_iterations += iterations;
        total_probe_ms += total_ms;

        last_remote_run = run;

        return ProbeResult{
            iterations,
            compute_ms,
            remote.round_trip_ms,
            overhead_ms,
            total_ms,
            update.remote_updated,
            update.latency_updated
        };
    }

    uint64_t count() const {
        return probe_count;
    }

    uint64_t iterations() const {
        return total_iterations;
    }

    double total_ms() const {
        return total_probe_ms;
    }

    double average_ms() const {
        return probe_count == 0
            ? 0.0
            : total_probe_ms / probe_count;
    }
};
