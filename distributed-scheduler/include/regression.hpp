#pragma once

#include <vector>
#include <cmath>
#include <stdexcept>
#include <cstddef>

struct RegressionSample {
    double x;
    double y;
};

struct LinearModel {
    double slope;
    double intercept;
    double r_squared;
    double rmse;
    std::size_t sample_count;

    double predict(double x) const {
        return slope * x + intercept;
    }
};

inline LinearModel fit_linear_regression(
    const std::vector<RegressionSample>& samples,
    bool nonnegative_intercept = false
) {
    if (samples.size() < 2) {
        throw std::invalid_argument(
            "At least two samples required"
        );
    }

    double mean_x = 0.0;
    double mean_y = 0.0;

    for (const auto& sample : samples) {
        if (!std::isfinite(sample.x) ||
            !std::isfinite(sample.y)) {
            throw std::invalid_argument(
                "Non-finite sample"
            );
        }

        mean_x += sample.x;
        mean_y += sample.y;
    }

    mean_x /= samples.size();
    mean_y /= samples.size();

    double covariance = 0.0;
    double variance_x = 0.0;

    for (const auto& sample : samples) {
        double dx = sample.x - mean_x;
        double dy = sample.y - mean_y;

        covariance += dx * dy;
        variance_x += dx * dx;
    }

    if (variance_x <= 0.0) {
        throw std::invalid_argument(
            "Workload sizes must vary"
        );
    }

    double slope = covariance / variance_x;

    double intercept =
        mean_y - slope * mean_x;

    // For timings, the least-squares optimum on the boundary goes through zero.
    if (nonnegative_intercept && intercept < 0.0) {
        double xy = 0.0, xx = 0.0;
        for (const auto& sample : samples) {
            xy += sample.x * sample.y;
            xx += sample.x * sample.x;
        }
        slope = xy / xx;
        intercept = 0.0;
    }

    double residual_sum = 0.0;
    double total_sum = 0.0;

    for (const auto& sample : samples) {
        double predicted =
            slope * sample.x + intercept;

        double residual =
            sample.y - predicted;

        double deviation =
            sample.y - mean_y;

        residual_sum += residual * residual;
        total_sum += deviation * deviation;
    }

    double r_squared = total_sum > 0.0
        ? 1.0 - residual_sum / total_sum
        : (residual_sum == 0.0 ? 1.0 : 0.0);

    double rmse = std::sqrt(
        residual_sum / samples.size()
    );

    return LinearModel{
        slope,
        intercept,
        r_squared,
        rmse,
        samples.size()
    };
}
