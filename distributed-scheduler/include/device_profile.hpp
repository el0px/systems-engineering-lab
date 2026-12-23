#pragma once

#include "model_validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class DeviceProfile {
private:
    DevicePerformanceModel model_;

    PredictionModel selected_;

    std::vector<PerformancePoint> envelope_;

    bool remote_;
    bool available_ = true;

    double communication_ms_ = 0.0;
    double queue_ms_ = 0.0;

public:
    DeviceProfile(
        DevicePerformanceModel model,
        PredictionModel selected,
        bool remote
    )
        : model_(std::move(model)),
          selected_(selected),
          remote_(remote) {

        envelope_ = model_.points();

        double previous = 0.0;

        for (auto& point : envelope_) {
            point.execution_ms = std::max(
                previous,
                point.execution_ms
            );

            previous = point.execution_ms;
        }

        if (selected_ == PredictionModel::LINEAR) {
            const auto& linear = model_.linear_model();

            if (!std::isfinite(linear.slope) ||
                !std::isfinite(linear.intercept) ||
                linear.slope < 0 ||
                linear.intercept < 0) {
                selected_ = PredictionModel::PIECEWISE;
            }
        }
    }

    // Takes over another profile's timings. Availability, node and
    // communication cost stay.
    void set_timings(const DeviceProfile& measured) {
        if (measured.backend() != backend() ||
            measured.remote_ != remote_) {
            throw std::invalid_argument("Profile of another device");
        }

        model_ = measured.model_;
        selected_ = measured.selected_;
        envelope_ = measured.envelope_;
    }

    void set_available(bool available) {
        available_ = available;
    }

    void set_communication_ms(double value) {
        if (!std::isfinite(value) || value < 0) {
            throw std::runtime_error(
                "Invalid communication cost"
            );
        }

        communication_ms_ = value;
    }

    void set_queue_ms(double value) {
        if (!std::isfinite(value) || value < 0) {
            throw std::runtime_error(
                "Invalid queue cost"
            );
        }

        queue_ms_ = value;
    }

    double predict_compute(
        std::uint64_t iterations
    ) const {
        if (iterations == 0) {
            return 0.0;
        }

        if (iterations > max_iterations()) {
            throw std::runtime_error(
                "Workload exceeds model range"
            );
        }

        if (selected_ == PredictionModel::LINEAR) {
            return model_.predict_linear(iterations);
        }

        if (iterations <= envelope_.front().iterations) {
            return envelope_.front().execution_ms;
        }

        auto upper = std::lower_bound(
            envelope_.begin(),
            envelope_.end(),
            iterations,
            [](const PerformancePoint& point,
               std::uint64_t value) {
                return point.iterations < value;
            }
        );

        if (upper->iterations == iterations) {
            return upper->execution_ms;
        }

        const auto& left = *(upper - 1);
        const auto& right = *upper;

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

    double predict_completion(
        std::uint64_t iterations
    ) const {
        if (iterations == 0) {
            return 0.0;
        }

        return predict_compute(iterations)
            + communication_ms_
            + queue_ms_;
    }

    std::uint64_t capacity(
        double deadline_ms,
        std::uint64_t limit
    ) const {
        if (!available_ ||
            !std::isfinite(deadline_ms) ||
            deadline_ms <= 0) {
            return 0;
        }

        std::uint64_t low = 0;

        std::uint64_t high =
            std::min(limit, max_iterations());

        while (low < high) {
            std::uint64_t middle =
                low + (high - low + 1) / 2;

            if (predict_completion(middle)
                <= deadline_ms) {
                low = middle;
            } else {
                high = middle - 1;
            }
        }

        return low;
    }

    const std::vector<PerformancePoint>& points() const {
        return envelope_;
    }

    std::uint64_t max_iterations() const {
        return envelope_.back().iterations;
    }

    bool available() const {
        return available_;
    }

    bool remote() const {
        return remote_;
    }

    const std::string& device() const {
        return model_.device();
    }

    const std::string& backend() const {
        return model_.backend();
    }

    PredictionModel selected_model() const {
        return selected_;
    }
};
