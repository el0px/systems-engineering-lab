#pragma once

#include <cstdint>
#include <algorithm>
#include <cmath>
#include <stdexcept>

enum class SchedulingMode {
    LOCAL_ONLY,
    DISTRIBUTED
};

struct SchedulingDecision {
    SchedulingMode mode;

    uint64_t local_iterations;
    uint64_t remote_iterations;

    double predicted_local_ms;
    double predicted_remote_ms;
    double predicted_total_ms;
    double local_baseline_ms;

    double predicted_speedup;
};

inline SchedulingDecision schedule_latency_aware(
    uint64_t iterations,
    double local_rate,
    double remote_rate,
    double overhead_ms,
    double minimum_gain = 0.05
) {
    if (iterations == 0 ||
        !std::isfinite(local_rate) ||
        !std::isfinite(remote_rate) ||
        !std::isfinite(overhead_ms) ||
        !std::isfinite(minimum_gain) ||
        local_rate <= 0 ||
        remote_rate <= 0 ||
        overhead_ms < 0 ||
        minimum_gain < 0 ||
        minimum_gain >= 1) {
        throw std::invalid_argument(
            "Invalid scheduling parameters"
        );
    }

    double overhead_seconds =
        overhead_ms / 1000.0;

    double baseline_ms =
        iterations / local_rate * 1000.0;

    double remote_work =
        remote_rate *
        (iterations - local_rate * overhead_seconds)
        / (local_rate + remote_rate);

    remote_work = std::clamp(
        remote_work,
        0.0,
        static_cast<double>(iterations)
    );

    uint64_t remote_iterations =
        static_cast<uint64_t>(
            std::round(remote_work)
        );

    uint64_t local_iterations =
        iterations - remote_iterations;

    double local_ms =
        local_iterations / local_rate * 1000.0;

    double remote_ms =
        remote_iterations > 0
        ? remote_iterations / remote_rate * 1000.0
            + overhead_ms
        : 0.0;

    double predicted_ms =
        std::max(local_ms, remote_ms);

    double gain =
        (baseline_ms - predicted_ms) / baseline_ms;

    // Fall back to local execution if the
    // predicted improvement is too small.

    if (remote_iterations == 0 ||
        gain < minimum_gain) {
        return SchedulingDecision{
            SchedulingMode::LOCAL_ONLY,
            iterations,
            0,
            baseline_ms,
            0.0,
            baseline_ms,
            baseline_ms,
            1.0
        };
    }

    return SchedulingDecision{
        SchedulingMode::DISTRIBUTED,
        local_iterations,
        remote_iterations,
        local_ms,
        remote_ms,
        predicted_ms,
        baseline_ms,
        baseline_ms / predicted_ms
    };
}
