#pragma once

#include "benchmark_dataset.hpp"
#include "regression.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

enum class PredictionModel {
    LINEAR,
    PIECEWISE
};

enum class TimingMetric {
    MEDIAN,
    P95
};

struct PerformancePoint {
    std::uint64_t iterations;
    double execution_ms;
};

class DevicePerformanceModel {
private:
    std::string device_;
    std::string backend_;

    TimingMetric metric_;

    std::vector<PerformancePoint> points_;

    LinearModel linear_;

    static double interpolate(
        const PerformancePoint& left,
        const PerformancePoint& right,
        std::uint64_t iterations
    ) {
        double fraction =
            static_cast<double>(
                iterations - left.iterations
            ) /
            static_cast<double>(
                right.iterations - left.iterations
            );

        return left.execution_ms +
            fraction *
            (right.execution_ms - left.execution_ms);
    }

    void train() {
        if (points_.size() < 2) {
            throw std::runtime_error(
                "At least two performance points required"
            );
        }

        std::sort(
            points_.begin(),
            points_.end(),
            [](const auto& a, const auto& b) {
                return a.iterations < b.iterations;
            }
        );

        std::vector<RegressionSample> samples;

        samples.reserve(points_.size());

        for (size_t i = 0; i < points_.size(); ++i) {
            const auto& point = points_[i];

            if (point.iterations == 0 ||
                point.iterations > 1000000000ULL ||
                !std::isfinite(point.execution_ms) ||
                point.execution_ms <= 0) {
                throw std::runtime_error(
                    "Invalid performance point"
                );
            }

            if (i > 0 &&
                point.iterations ==
                points_[i - 1].iterations) {
                throw std::runtime_error(
                    "Duplicate performance point"
                );
            }

            samples.push_back({
                point.iterations / 1e6,
                point.execution_ms
            });
        }

        linear_ = fit_linear_regression(samples);
    }

public:
    DevicePerformanceModel(
        const DeviceDataset& dataset,
        TimingMetric metric = TimingMetric::MEDIAN
    )
        : device_(dataset.device),
          backend_(dataset.backend),
          metric_(metric) {

        for (const auto& profile : dataset.profiles) {
            double time =
                metric == TimingMetric::MEDIAN
                ? profile.total.median
                : profile.total.p95;

            points_.push_back({
                profile.iterations,
                time
            });
        }

        train();
    }

    DevicePerformanceModel(
        std::string device,
        std::string backend,
        const std::vector<PerformancePoint>& points,
        TimingMetric metric = TimingMetric::MEDIAN
    )
        : device_(device),
          backend_(backend),
          metric_(metric),
          points_(points) {

        train();
    }

    double predict_linear(
        std::uint64_t iterations
    ) const {
        if (iterations == 0) {
            return 0.0;
        }

        if (iterations > points_.back().iterations) {
            throw std::runtime_error(
                "Prediction exceeds measured range"
            );
        }

        double prediction =
            linear_.predict(iterations / 1e6);

        if (!std::isfinite(prediction) ||
            prediction <= 0) {
            throw std::runtime_error(
                "Invalid linear prediction"
            );
        }

        return prediction;
    }

    double predict_piecewise(
        std::uint64_t iterations
    ) const {
        if (iterations == 0) {
            return 0.0;
        }

        // Below the smallest measured workload,
        // retain the measured startup latency.
        if (iterations <= points_.front().iterations) {
            return points_.front().execution_ms;
        }

        if (iterations > points_.back().iterations) {
            throw std::runtime_error(
                "Prediction exceeds measured range"
            );
        }

        auto upper = std::lower_bound(
            points_.begin(),
            points_.end(),
            iterations,
            [](const PerformancePoint& point,
               std::uint64_t value) {
                return point.iterations < value;
            }
        );

        if (upper->iterations == iterations) {
            return upper->execution_ms;
        }

        return interpolate(
            *(upper - 1),
            *upper,
            iterations
        );
    }

    double predict(
        std::uint64_t iterations,
        PredictionModel model
    ) const {
        switch (model) {
            case PredictionModel::LINEAR:
                return predict_linear(iterations);

            case PredictionModel::PIECEWISE:
                return predict_piecewise(iterations);
        }

        throw std::runtime_error(
            "Unknown prediction model"
        );
    }

    const std::string& device() const {
        return device_;
    }

    const std::string& backend() const {
        return backend_;
    }

    TimingMetric metric() const {
        return metric_;
    }

    const LinearModel& linear_model() const {
        return linear_;
    }

    const std::vector<PerformancePoint>& points() const {
        return points_;
    }
};
