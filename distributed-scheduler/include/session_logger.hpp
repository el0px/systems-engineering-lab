#pragma once

#include "runtime_executor.hpp"
#include "model_metadata.hpp"
#include "model_cache.hpp"

#include <fstream>
#include <filesystem>
#include <iomanip>
#include <optional>
#include <string>
#include <stdexcept>
#include <algorithm>

class SessionLogger {
private:
    std::ofstream out;

    uint64_t session_id;

    std::string configuration_hash;

    static void write_optional(
        std::ostream& stream,
        const std::optional<double>& value
    ) {
        if (value.has_value()) {
            stream << *value;
        }
    }

public:
    SessionLogger(
        const std::string& filename,
        uint64_t id,
        const ModelMetadata& metadata
    )
        : session_id(id) {

        std::ostringstream hash;

        hash << std::hex
             << hash_configuration(
                 configuration_key(metadata)
             );

        configuration_hash = hash.str();

        std::filesystem::path path(filename);

        if (path.has_parent_path()) {
            std::filesystem::create_directories(
                path.parent_path()
            );
        }

        bool write_header =
            !std::filesystem::exists(path) ||
            std::filesystem::file_size(path) == 0;

        out.open(filename, std::ios::app);

        if (!out) {
            throw std::runtime_error(
                "Cannot open session log"
            );
        }

        out << std::fixed
            << std::setprecision(9);

        if (write_header) {
            out <<
                "session_id,run,configuration_hash,"
                "scheduler,policy,iterations,mode,"
                "local_iterations,remote_iterations,"
                "predicted_local_ms,predicted_remote_ms,"
                "predicted_total_ms,actual_total_ms,"
                "prediction_error_ms,local_compute_ms,"
                "remote_compute_ms,remote_round_trip_ms,"
                "remote_overhead_ms,inference_us,"
                "learning_us,baseline_ms,speedup,"
                "local_observations,remote_observations,"
                "latency_observations\n";
        }
    }

    void append(
        uint64_t run,
        bool static_mode,
        LatencyPolicy policy,
        const ModelSchedulingDecision& decision,
        const ExecutionMetrics& metrics,
        double inference_us,
        double learning_us,
        const std::optional<double>& baseline_ms,
        uint64_t local_observations,
        uint64_t remote_observations,
        uint64_t latency_observations
    ) {
        std::optional<double> overhead;
        std::optional<double> speedup;

        if (metrics.remote_compute_ms &&
            metrics.remote_round_trip_ms) {

            overhead = std::max(
                0.0,
                *metrics.remote_round_trip_ms -
                *metrics.remote_compute_ms
            );
        }

        if (baseline_ms &&
            metrics.total_ms > 0.0) {

            speedup =
                *baseline_ms / metrics.total_ms;
        }

        const char* policy_name =
            static_mode
            ? (
                policy == LatencyPolicy::P95
                ? "EMPIRICAL_P95"
                : "MEDIAN"
              )
            : (
                policy == LatencyPolicy::P95
                ? "CONSERVATIVE"
                : "ADAPTIVE_MEAN"
              );

        out << session_id << ','
            << run << ','
            << configuration_hash << ','
            << (static_mode ? "STATIC" : "ADAPTIVE")
            << ','
            << policy_name << ','
            << decision.local_iterations +
               decision.remote_iterations << ','
            << execution_mode_name(decision.mode)
            << ','
            << decision.local_iterations << ','
            << decision.remote_iterations << ','
            << decision.predicted_local_ms << ','
            << decision.predicted_remote_ms << ','
            << decision.predicted_total_ms << ','
            << metrics.total_ms << ','
            << metrics.total_ms -
               decision.predicted_total_ms << ',';

        write_optional(
            out,
            metrics.local_compute_ms
        );

        out << ',';

        write_optional(
            out,
            metrics.remote_compute_ms
        );

        out << ',';

        write_optional(
            out,
            metrics.remote_round_trip_ms
        );

        out << ',';

        write_optional(out, overhead);

        out << ','
            << inference_us << ','
            << learning_us << ',';

        write_optional(out, baseline_ms);

        out << ',';

        write_optional(out, speedup);

        out << ','
            << local_observations << ','
            << remote_observations << ','
            << latency_observations << '\n';

        if (!out) {
            throw std::runtime_error(
                "Session log write failed"
            );
        }
    }

    void flush() {
        out.flush();

        if (!out) {
            throw std::runtime_error(
                "Session log flush failed"
            );
        }
    }
};
