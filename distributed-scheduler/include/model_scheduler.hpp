#pragma once

#include "performance_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

enum class ExecutionMode {
    LOCAL_ONLY,
    REMOTE_ONLY,
    DISTRIBUTED
};

enum class LatencyPolicy {
    MEDIAN,
    P95
};

struct ModelSchedulingDecision {
    ExecutionMode mode;

    uint64_t local_iterations;
    uint64_t remote_iterations;

    double predicted_local_ms;
    double predicted_remote_ms;
    double predicted_total_ms;

    double baseline_ms;
    double predicted_speedup;
    double overhead_ms;
};

inline double predict_execution(
    const LinearModel& model,
    uint64_t iterations
) {
    if (iterations == 0) {
        return 0.0;
    }

    return model.predict(iterations / 1e6);
}

inline void validate_model(
    const LinearModel& model
) {
    if (!std::isfinite(model.slope) ||
        !std::isfinite(model.intercept) ||
        model.slope <= 0.0 ||
        model.intercept < 0.0) {

        throw std::invalid_argument(
            "Invalid performance model"
        );
    }
}

inline ModelSchedulingDecision schedule_with_model(
    uint64_t iterations,
    const ClusterPerformanceModel& model,
    LatencyPolicy policy = LatencyPolicy::MEDIAN,
    double minimum_gain = 0.05
) {
    if (iterations == 0 ||
        iterations > 1000000000ULL ||
        !std::isfinite(minimum_gain) ||
        minimum_gain < 0.0 ||
        minimum_gain >= 1.0) {

        throw std::invalid_argument(
            "Invalid scheduling parameters"
        );
    }

    validate_model(model.local_model);
    validate_model(model.remote_model);

    const auto& local = model.local_model;
    const auto& remote = model.remote_model;

    double overhead =
        policy == LatencyPolicy::P95
        ? model.overhead.p95
        : model.overhead.median;

    if (!std::isfinite(overhead) ||
        overhead < 0.0) {

        throw std::invalid_argument(
            "Invalid communication overhead"
        );
    }

    double baseline =
        predict_execution(local, iterations);

    ModelSchedulingDecision best{
        ExecutionMode::LOCAL_ONLY,
        iterations,
        0,
        baseline,
        0.0,
        baseline,
        baseline,
        1.0,
        overhead
    };

    // Evaluate a candidate workload allocation.

    auto evaluate = [&](uint64_t remote_iterations) {

        uint64_t local_iterations =
            iterations - remote_iterations;

        double local_ms = predict_execution(
            local,
            local_iterations
        );

        double remote_ms = predict_execution(
            remote,
            remote_iterations
        );

        if (remote_iterations > 0) {
            remote_ms += overhead;
        }

        double total_ms =
            std::max(local_ms, remote_ms);

        if (total_ms >= best.predicted_total_ms) {
            return;
        }

        ExecutionMode mode;

        if (remote_iterations == 0) {
            mode = ExecutionMode::LOCAL_ONLY;
        } else if (local_iterations == 0) {
            mode = ExecutionMode::REMOTE_ONLY;
        } else {
            mode = ExecutionMode::DISTRIBUTED;
        }

        best = ModelSchedulingDecision{
            mode,
            local_iterations,
            remote_iterations,
            local_ms,
            remote_ms,
            total_ms,
            baseline,
            baseline / total_ms,
            overhead
        };
    };

    // Candidate 1: Remote-only execution.

    evaluate(iterations);

    // Candidate 2: Balanced distributed execution.

    double millions = iterations / 1e6;

    double remote_millions = (
        local.slope * millions +
        local.intercept -
        remote.intercept -
        overhead
    ) / (
        local.slope + remote.slope
    );

    double candidate = std::clamp(
        remote_millions * 1e6,
        0.0,
        static_cast<double>(iterations)
    );

    // Evaluate neighboring integer allocations.

    evaluate(static_cast<uint64_t>(
        std::floor(candidate)
    ));

    evaluate(static_cast<uint64_t>(
        std::ceil(candidate)
    ));

    // Evaluate boundaries of distributed execution.

    if (iterations > 1) {
        evaluate(1);
        evaluate(iterations - 1);
    }

    // Reject insignificant improvements.

    double gain =
        (baseline - best.predicted_total_ms)
        / baseline;

    if (gain < minimum_gain) {
        return ModelSchedulingDecision{
            ExecutionMode::LOCAL_ONLY,
            iterations,
            0,
            baseline,
            0.0,
            baseline,
            baseline,
            1.0,
            overhead
        };
    }

    return best;
}

inline const char* execution_mode_name(
    ExecutionMode mode
) {
    switch (mode) {
        case ExecutionMode::LOCAL_ONLY:
            return "LOCAL_ONLY";

        case ExecutionMode::REMOTE_ONLY:
            return "REMOTE_ONLY";

        case ExecutionMode::DISTRIBUTED:
            return "DISTRIBUTED";
    }

    return "UNKNOWN";
}
