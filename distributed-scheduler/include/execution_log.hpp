#pragma once

#include "model_scheduler.hpp"
#include "model_metadata.hpp"
#include "model_cache.hpp"

#include <fstream>
#include <filesystem>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <optional>
#include <algorithm>

struct ExecutionObservation {
    uint64_t timestamp;
    uint64_t iterations;

    ModelSchedulingDecision decision;

    double local_compute_ms;
    double remote_compute_ms;
    double remote_round_trip_ms;

    double actual_total_ms;

    std::optional<double> baseline_ms;

    bool cache_hit;

    ModelMetadata metadata;

    LatencyPolicy policy;
};

inline void write_optional(
    std::ostream& out,
    const std::optional<double>& value
) {
    if (value.has_value()) {
        out << *value;
    }
}

inline void append_execution_log(
    const ExecutionObservation& observation,
    const std::string& filename =
        "benchmarks/execution_history_v2.csv"
) {
    std::filesystem::path path(filename);

    if (path.has_parent_path()) {
        std::filesystem::create_directories(
            path.parent_path()
        );
    }

    bool write_header =
        !std::filesystem::exists(path) ||
        std::filesystem::file_size(path) == 0;

    std::ofstream out(
        filename,
        std::ios::app
    );

    if (!out) {
        throw std::runtime_error(
            "Cannot open execution log"
        );
    }

    if (write_header) {
        out << "timestamp,configuration_hash,"
            << "task_type,local_threads,"
            << "remote_threads,iterations,"
            << "policy,mode,"
            << "local_iterations,remote_iterations,"
            << "predicted_local_ms,"
            << "predicted_remote_ms,"
            << "predicted_total_ms,"
            << "actual_total_ms,"
            << "prediction_error_ms,"
            << "local_compute_ms,"
            << "remote_compute_ms,"
            << "remote_round_trip_ms,"
            << "remote_overhead_ms,"
            << "local_error_ms,"
            << "remote_error_ms,"
            << "baseline_ms,actual_speedup,"
            << "cache_hit\n";
    }

    const auto& decision =
        observation.decision;

    const auto& metadata =
        observation.metadata;

    bool local_observed =
        decision.local_iterations > 0;

    bool remote_observed =
        decision.remote_iterations > 0;

    std::optional<double> local_compute;
    std::optional<double> remote_compute;
    std::optional<double> remote_round_trip;
    std::optional<double> remote_overhead;

    std::optional<double> local_error;
    std::optional<double> remote_error;

    std::optional<double> speedup;

    if (local_observed) {
        local_compute =
            observation.local_compute_ms;

        local_error =
            observation.local_compute_ms -
            decision.predicted_local_ms;
    }

    if (remote_observed) {
        remote_compute =
            observation.remote_compute_ms;

        remote_round_trip =
            observation.remote_round_trip_ms;

        remote_overhead = std::max(
            0.0,
            observation.remote_round_trip_ms -
            observation.remote_compute_ms
        );

        remote_error =
            observation.remote_round_trip_ms -
            decision.predicted_remote_ms;
    }

    if (observation.baseline_ms.has_value() &&
        observation.actual_total_ms > 0.0) {

        speedup =
            *observation.baseline_ms /
            observation.actual_total_ms;
    }

    out << std::fixed
        << std::setprecision(9);

    out << observation.timestamp << ','
        << std::hex
        << hash_configuration(
            configuration_key(metadata)
        )
        << std::dec << ','
        << metadata.task_type << ','
        << metadata.local_threads << ','
        << metadata.remote_threads << ','
        << observation.iterations << ','
        << (
            observation.policy ==
                LatencyPolicy::P95
            ? "P95"
            : "MEDIAN"
        ) << ','
        << execution_mode_name(decision.mode)
        << ','
        << decision.local_iterations << ','
        << decision.remote_iterations << ','
        << decision.predicted_local_ms << ','
        << decision.predicted_remote_ms << ','
        << decision.predicted_total_ms << ','
        << observation.actual_total_ms << ','
        << observation.actual_total_ms -
            decision.predicted_total_ms << ',';

    write_optional(out, local_compute);
    out << ',';

    write_optional(out, remote_compute);
    out << ',';

    write_optional(out, remote_round_trip);
    out << ',';

    write_optional(out, remote_overhead);
    out << ',';

    write_optional(out, local_error);
    out << ',';

    write_optional(out, remote_error);
    out << ',';

    write_optional(
        out,
        observation.baseline_ms
    );

    out << ',';

    write_optional(out, speedup);

    out << ','
        << observation.cache_hit
        << '\n';

    out.close();

    if (!out) {
        throw std::runtime_error(
            "Execution log write failed"
        );
    }
}
