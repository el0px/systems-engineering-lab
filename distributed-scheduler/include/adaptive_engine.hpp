#pragma once

#include "online_model_store.hpp"
#include "model_scheduler.hpp"

#include <optional>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

struct LearningObservation {
    uint64_t local_iterations;
    uint64_t remote_iterations;

    std::optional<double> local_compute_ms;
    std::optional<double> remote_compute_ms;
    std::optional<double> remote_round_trip_ms;
};

struct AdaptiveUpdateResult {
    bool local_updated = false;
    bool remote_updated = false;
    bool latency_updated = false;
};

class AdaptiveEngine {
private:
    ClusterPerformanceModel static_model;

    OnlineLinearModel local;
    OnlineLinearModel remote;
    OnlineLatencyModel latency;

    static bool valid_time(double value) {
        return std::isfinite(value) &&
               value > 0.0;
    }

public:
    explicit AdaptiveEngine(
        const ClusterPerformanceModel& initial
    )
        : static_model(initial),
          local(initial.local_model),
          remote(initial.remote_model),
          latency(
              initial.overhead.mean,
              initial.overhead.standard_deviation
          ) {
    }

    AdaptiveEngine(
        const ClusterPerformanceModel& initial,
        const ClusterLearningState& restored
    )
        : static_model(initial),
          local(restored.local),
          remote(restored.remote),
          latency(restored.latency) {
    }

    ModelSchedulingDecision schedule_static(
        uint64_t iterations,
        LatencyPolicy policy =
            LatencyPolicy::MEDIAN,
        double minimum_gain = 0.05
    ) const {

        return schedule_with_model(
            iterations,
            static_model,
            policy,
            minimum_gain
        );
    }

    ModelSchedulingDecision schedule_adaptive(
        uint64_t iterations,
        LatencyPolicy policy =
            LatencyPolicy::MEDIAN,
        double minimum_gain = 0.05
    ) const {

        // Construct a lightweight scheduling view.
        // Do not copy historical training samples.

        ClusterPerformanceModel current{};

        current.local_model =
            static_model.local_model;

        current.remote_model =
            static_model.remote_model;

        local.apply_coefficients(
            current.local_model
        );

        remote.apply_coefficients(
            current.remote_model
        );

        current.overhead =
            static_model.overhead;

        // The legacy MEDIAN policy slot now
        // receives the adaptive mean.
        current.overhead.median =
            latency.mean();

        // This is a conservative estimate,
        // not an empirically measured p95.
        current.overhead.p95 =
            latency.conservative_estimate();

        return schedule_with_model(
            iterations,
            current,
            policy,
            minimum_gain
        );
    }

    AdaptiveUpdateResult observe(
        const LearningObservation& observation
    ) {
        AdaptiveUpdateResult result{};

        // Validate the entire observation
        // before changing any model.

        if (observation.local_iterations >
                1000000000ULL ||
            observation.remote_iterations >
                1000000000ULL ||
            observation.local_iterations +
                observation.remote_iterations >
                1000000000ULL ||
            observation.local_iterations +
                observation.remote_iterations == 0) {

            throw std::invalid_argument(
                "Invalid observation workload"
            );
        }

        bool local_executed =
            observation.local_iterations > 0;

        bool remote_executed =
            observation.remote_iterations > 0;

        if (local_executed !=
            observation.local_compute_ms.has_value()) {

            throw std::invalid_argument(
                "Inconsistent local observation"
            );
        }

        if (remote_executed !=
                observation.remote_compute_ms.has_value() ||
            remote_executed !=
                observation.remote_round_trip_ms.has_value()) {

            throw std::invalid_argument(
                "Inconsistent remote observation"
            );
        }

        if (local_executed &&
            !valid_time(
                *observation.local_compute_ms
            )) {

            throw std::invalid_argument(
                "Invalid local execution time"
            );
        }

        if (remote_executed &&
            (
                !valid_time(
                    *observation.remote_compute_ms
                ) ||
                !valid_time(
                    *observation.remote_round_trip_ms
                ) ||
                *observation.remote_round_trip_ms <
                    *observation.remote_compute_ms
            )) {

            throw std::invalid_argument(
                "Invalid remote execution time"
            );
        }

        // Work on candidate models so an exception
        // cannot leave a partially updated engine.

        auto next_local = local;
        auto next_remote = remote;
        auto next_latency = latency;

        if (local_executed) {
            auto update = next_local.update(
                observation.local_iterations,
                *observation.local_compute_ms
            );

            result.local_updated =
                update.accepted;
        }

        if (remote_executed) {
            auto update = next_remote.update(
                observation.remote_iterations,
                *observation.remote_compute_ms
            );

            result.remote_updated =
                update.accepted;

            double overhead =
                *observation.remote_round_trip_ms -
                *observation.remote_compute_ms;

            next_latency.update(overhead);

            result.latency_updated = true;
        }

        local = next_local;
        remote = next_remote;
        latency = next_latency;

        return result;
    }

    ClusterLearningState snapshot() const {
        return ClusterLearningState{
            local.snapshot(),
            remote.snapshot(),
            latency.snapshot()
        };
    }

    const OnlineLinearModel&
    local_model() const {
        return local;
    }

    const OnlineLinearModel&
    remote_model() const {
        return remote;
    }

    const OnlineLatencyModel&
    latency_model() const {
        return latency;
    }
};
