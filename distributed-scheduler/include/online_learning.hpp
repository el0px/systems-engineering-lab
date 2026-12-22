#pragma once

#include "regression.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

struct OnlineModelState {
    double intercept;
    double slope;

    double p00;
    double p01;
    double p11;

    double forgetting_factor;

    uint64_t observations;
};

struct LearningUpdate {
    double prediction_ms;
    double actual_ms;
    double residual_ms;

    double previous_slope;
    double updated_slope;

    double previous_intercept;
    double updated_intercept;

    bool accepted;
};

class OnlineLinearModel {
private:
    OnlineModelState state{};

    static void validate_state(
        const OnlineModelState& s
    ) {
        double determinant =
            s.p00 * s.p11 - s.p01 * s.p01;

        if (!std::isfinite(s.intercept) ||
            !std::isfinite(s.slope) ||
            !std::isfinite(s.p00) ||
            !std::isfinite(s.p01) ||
            !std::isfinite(s.p11) ||
            !std::isfinite(s.forgetting_factor) ||
            !std::isfinite(determinant) ||
            s.intercept < 0.0 ||
            s.slope <= 0.0 ||
            s.p00 <= 0.0 ||
            s.p11 <= 0.0 ||
            determinant <= 0.0 ||
            s.forgetting_factor <= 0.0 ||
            s.forgetting_factor > 1.0) {

            throw std::invalid_argument(
                "Invalid online model state"
            );
        }
    }

public:
    explicit OnlineLinearModel(
        const LinearModel& initial,
        double lambda = 0.99,
        double initial_uncertainty = 1.0
    )
        : state{
            initial.intercept,
            initial.slope * 1000.0,
            initial_uncertainty,
            0.0,
            initial_uncertainty,
            lambda,
            0
        } {

        validate_state(state);
    }

    explicit OnlineLinearModel(
        const OnlineModelState& restored
    )
        : state(restored) {

        validate_state(state);
    }

    double predict(uint64_t iterations) const {
        if (iterations == 0) {
            return 0.0;
        }

        double x = iterations / 1e9;

        return state.intercept +
               state.slope * x;
    }

    LearningUpdate update(
        uint64_t iterations,
        double actual_ms
    ) {
        if (iterations == 0 ||
            iterations > 1000000000ULL ||
            !std::isfinite(actual_ms) ||
            actual_ms <= 0.0) {

            throw std::invalid_argument(
                "Invalid learning observation"
            );
        }

        double x = iterations / 1e9;

        double prediction =
            state.intercept +
            state.slope * x;

        double residual =
            actual_ms - prediction;

        LearningUpdate result{
            prediction,
            actual_ms,
            residual,
            state.slope / 1000.0,
            state.slope / 1000.0,
            state.intercept,
            state.intercept,
            false
        };

        double px0 =
            state.p00 + state.p01 * x;

        double px1 =
            state.p01 + state.p11 * x;

        double denominator =
            state.forgetting_factor +
            px0 + x * px1;

        if (!std::isfinite(denominator) ||
            denominator <= 0.0) {
            return result;
        }

        double k0 = px0 / denominator;
        double k1 = px1 / denominator;

        OnlineModelState candidate = state;

        candidate.intercept += k0 * residual;
        candidate.slope += k1 * residual;

        candidate.p00 =
            (state.p00 - k0 * px0) /
            state.forgetting_factor;

        candidate.p01 =
            (state.p01 - k0 * px1) /
            state.forgetting_factor;

        candidate.p11 =
            (state.p11 - k1 * px1) /
            state.forgetting_factor;

        ++candidate.observations;

        try {
            validate_state(candidate);
        } catch (const std::invalid_argument&) {
            return result;
        }

        state = candidate;

        result.updated_slope =
            state.slope / 1000.0;

        result.updated_intercept =
            state.intercept;

        result.accepted = true;

        return result;
    }

    OnlineModelState snapshot() const {
        return state;
    }

    double get_slope() const {
        return state.slope / 1000.0;
    }

    double get_intercept() const {
        return state.intercept;
    }

    uint64_t observation_count() const {
        return state.observations;
    }

    double get_forgetting_factor() const {
        return state.forgetting_factor;
    }

    void apply_coefficients(
        LinearModel& model
    ) const {
        model.slope = get_slope();
        model.intercept = get_intercept();
    }
};
