#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <algorithm>

struct OnlineLatencyState {
    double mean_ms;
    double variance_ms2;
    double alpha;

    uint64_t observations;
};

class OnlineLatencyModel {
private:
    OnlineLatencyState state{};

    static void validate_state(
        const OnlineLatencyState& s
    ) {
        if (!std::isfinite(s.mean_ms) ||
            !std::isfinite(s.variance_ms2) ||
            !std::isfinite(s.alpha) ||
            s.mean_ms < 0.0 ||
            s.variance_ms2 < 0.0 ||
            s.alpha <= 0.0 ||
            s.alpha > 1.0) {

            throw std::invalid_argument(
                "Invalid latency model state"
            );
        }
    }

public:
    explicit OnlineLatencyModel(
        double initial_mean_ms,
        double initial_stddev_ms,
        double alpha = 0.15
    )
        : state{
            initial_mean_ms,
            initial_stddev_ms *
                initial_stddev_ms,
            alpha,
            0
        } {

        if (!std::isfinite(initial_stddev_ms) ||
            initial_stddev_ms < 0.0) {

            throw std::invalid_argument(
                "Invalid initial deviation"
            );
        }

        validate_state(state);
    }

    explicit OnlineLatencyModel(
        const OnlineLatencyState& restored
    )
        : state(restored) {

        validate_state(state);
    }

    void update(double overhead_ms) {
        if (!std::isfinite(overhead_ms) ||
            overhead_ms < 0.0) {

            throw std::invalid_argument(
                "Invalid latency observation"
            );
        }

        double delta =
            overhead_ms - state.mean_ms;

        // Bound extreme residuals.
        // A minimum threshold permits adaptation
        // even when estimated variance is small.

        double threshold =
            std::max(
                5.0,
                3.0 * standard_deviation()
            );

        double bounded_delta =
            std::clamp(
                delta,
                -threshold,
                threshold
            );

        OnlineLatencyState candidate = state;

        candidate.mean_ms +=
            state.alpha * bounded_delta;

        candidate.variance_ms2 =
            (1.0 - state.alpha) *
            (
                state.variance_ms2 +
                state.alpha *
                bounded_delta *
                bounded_delta
            );

        ++candidate.observations;

        validate_state(candidate);

        state = candidate;
    }

    double mean() const {
        return state.mean_ms;
    }

    double variance() const {
        return state.variance_ms2;
    }

    double standard_deviation() const {
        return std::sqrt(
            state.variance_ms2
        );
    }

    double conservative_estimate(
        double multiplier = 1.645
    ) const {
        if (!std::isfinite(multiplier) ||
            multiplier < 0.0) {

            throw std::invalid_argument(
                "Invalid uncertainty multiplier"
            );
        }

        return std::max(
            0.0,
            mean() +
            multiplier *
            standard_deviation()
        );
    }

    uint64_t observation_count() const {
        return state.observations;
    }

    OnlineLatencyState snapshot() const {
        return state;
    }
};
