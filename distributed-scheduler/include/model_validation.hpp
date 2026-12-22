#pragma once

#include "device_performance_model.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

struct PredictionObservation {
    std::uint64_t iterations;

    double actual_ms;
    double predicted_ms;
};

struct ValidationMetrics {
    double mae = 0.0;
    double rmse = 0.0;
    double mape = 0.0;
    double max_absolute_error = 0.0;
    double mean_bias = 0.0;

    size_t predictions = 0;
    size_t invalid_predictions = 0;
};

struct ModelValidationResult {
    ValidationMetrics linear;
    ValidationMetrics piecewise;

    PredictionModel selected_model;
};

inline ValidationMetrics calculate_validation_metrics(
    const std::vector<PredictionObservation>& observations,
    size_t invalid_predictions = 0
) {
    ValidationMetrics metrics{};

    metrics.predictions = observations.size();
    metrics.invalid_predictions = invalid_predictions;

    if (observations.empty()) {
        metrics.mae =
            std::numeric_limits<double>::infinity();

        metrics.rmse = metrics.mae;
        metrics.mape = metrics.mae;

        return metrics;
    }

    double absolute_sum = 0.0;
    double squared_sum = 0.0;
    double percentage_sum = 0.0;
    double bias_sum = 0.0;

    for (const auto& observation : observations) {
        if (!std::isfinite(observation.actual_ms) ||
            !std::isfinite(observation.predicted_ms) ||
            observation.actual_ms <= 0 ||
            observation.predicted_ms <= 0) {
            throw std::runtime_error(
                "Invalid validation observation"
            );
        }

        double error =
            observation.predicted_ms -
            observation.actual_ms;

        double absolute_error = std::abs(error);

        absolute_sum += absolute_error;
        squared_sum += error * error;

        percentage_sum +=
            absolute_error / observation.actual_ms;

        bias_sum += error;

        if (absolute_error >
            metrics.max_absolute_error) {
            metrics.max_absolute_error =
                absolute_error;
        }
    }

    double count =
        static_cast<double>(observations.size());

    metrics.mae = absolute_sum / count;

    metrics.rmse =
        std::sqrt(squared_sum / count);

    metrics.mape =
        percentage_sum / count * 100.0;

    metrics.mean_bias = bias_sum / count;

    return metrics;
}

inline ModelValidationResult validate_device_model(
    const DevicePerformanceModel& model
) {
    const auto& points = model.points();

    if (points.size() < 4) {
        throw std::runtime_error(
            "Insufficient cross-validation points"
        );
    }

    std::vector<PredictionObservation>
        linear_observations;

    std::vector<PredictionObservation>
        piecewise_observations;

    size_t linear_invalid = 0;
    size_t piecewise_invalid = 0;

    // Retain both endpoints.
    for (size_t held_out = 1;
         held_out + 1 < points.size();
         ++held_out) {

        std::vector<PerformancePoint> training;

        training.reserve(points.size() - 1);

        for (size_t i = 0;
             i < points.size();
             ++i) {

            if (i != held_out) {
                training.push_back(points[i]);
            }
        }

        DevicePerformanceModel fold(
            model.device(),
            model.backend(),
            training,
            model.metric()
        );

        const auto& target = points[held_out];

        try {
            double prediction =
                fold.predict_linear(
                    target.iterations
                );

            linear_observations.push_back({
                target.iterations,
                target.execution_ms,
                prediction
            });

        } catch (const std::runtime_error&) {
            ++linear_invalid;
        }

        try {
            double prediction =
                fold.predict_piecewise(
                    target.iterations
                );

            piecewise_observations.push_back({
                target.iterations,
                target.execution_ms,
                prediction
            });

        } catch (const std::runtime_error&) {
            ++piecewise_invalid;
        }
    }

    auto linear = calculate_validation_metrics(
        linear_observations,
        linear_invalid
    );

    auto piecewise = calculate_validation_metrics(
        piecewise_observations,
        piecewise_invalid
    );

    PredictionModel selected;

    if (linear_invalid != piecewise_invalid) {
        selected =
            linear_invalid < piecewise_invalid
            ? PredictionModel::LINEAR
            : PredictionModel::PIECEWISE;
    } else {
        // Primary selection criterion:
        // absolute prediction error in milliseconds.
        selected =
            linear.mae <= piecewise.mae
            ? PredictionModel::LINEAR
            : PredictionModel::PIECEWISE;
    }

    return {
        linear,
        piecewise,
        selected
    };
}
