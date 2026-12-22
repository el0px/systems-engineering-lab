#pragma once

#include "device_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct DeviceAllocation {
    std::string device;

    std::uint64_t iterations = 0;

    double compute_ms = 0.0;
    double completion_ms = 0.0;
};

struct HeterogeneousDecision {
    std::vector<DeviceAllocation> allocations;

    std::uint64_t total_iterations = 0;

    double predicted_makespan_ms = 0.0;
    double best_single_device_ms = 0.0;
    double predicted_speedup = 1.0;

    size_t active_devices = 0;
};

inline HeterogeneousDecision schedule_heterogeneous(
    std::uint64_t iterations,
    const std::vector<DeviceProfile>& devices,
    double minimum_gain = 0.05
) {
    if (iterations == 0 ||
        iterations > 1000000000ULL ||
        devices.empty() ||
        !std::isfinite(minimum_gain) ||
        minimum_gain < 0 ||
        minimum_gain >= 1) {
        throw std::runtime_error(
            "Invalid scheduling request"
        );
    }

    double best_single =
        std::numeric_limits<double>::infinity();

    size_t best_device = devices.size();

    std::uint64_t total_capacity = 0;
    double upper_bound = 0.0;

    for (size_t i = 0; i < devices.size(); ++i) {
        const auto& device = devices[i];

        if (!device.available()) {
            continue;
        }

        auto maximum = std::min(
            iterations,
            device.max_iterations()
        );

        total_capacity += std::min(
            maximum,
            iterations - total_capacity
        );

        upper_bound = std::max(
            upper_bound,
            device.predict_completion(maximum)
        );

        if (maximum == iterations) {
            double time =
                device.predict_completion(iterations);

            if (time < best_single) {
                best_single = time;
                best_device = i;
            }
        }
    }

    if (total_capacity < iterations) {
        throw std::runtime_error(
            "Insufficient available device capacity"
        );
    }

    if (std::isfinite(best_single)) {
        upper_bound = best_single;
    }

    auto feasible = [&](double deadline) {
        std::uint64_t capacity = 0;

        for (const auto& device : devices) {
            capacity += device.capacity(
                deadline,
                iterations - capacity
            );

            if (capacity >= iterations) {
                return true;
            }
        }

        return false;
    };

    double low = 0.0;
    double high = upper_bound;

    if (!feasible(high)) {
        throw std::runtime_error(
            "Invalid scheduling upper bound"
        );
    }

    // Absolute deadline precision: 1 nanosecond.
    constexpr double tolerance_ms = 0.000001;

    for (int step = 0;
         step < 80 && high - low > tolerance_ms;
         ++step) {

        double middle = low + (high - low) / 2.0;

        if (feasible(middle)) {
            high = middle;
        } else {
            low = middle;
        }
    }

    HeterogeneousDecision decision{};

    decision.total_iterations = iterations;
    decision.best_single_device_ms = best_single;

    decision.allocations.resize(devices.size());

    for (size_t i = 0; i < devices.size(); ++i) {
        decision.allocations[i].device =
            devices[i].device();
    }

    std::vector<size_t> order;

    for (size_t i = 0; i < devices.size(); ++i) {
        if (devices[i].available()) {
            order.push_back(i);
        }
    }

    // Prefer larger feasible allocations.
    // Prefer local devices when capacities tie.
    std::stable_sort(
        order.begin(),
        order.end(),
        [&](size_t a, size_t b) {
            auto ca = devices[a].capacity(
                high, iterations
            );

            auto cb = devices[b].capacity(
                high, iterations
            );

            if (ca != cb) {
                return ca > cb;
            }

            return !devices[a].remote()
                && devices[b].remote();
        }
    );

    std::uint64_t remaining = iterations;

    for (auto i : order) {
        auto assigned = devices[i].capacity(
            high,
            remaining
        );

        decision.allocations[i].iterations =
            assigned;

        remaining -= assigned;

        if (remaining == 0) {
            break;
        }
    }

    if (remaining != 0) {
        throw std::runtime_error(
            "Allocation failed to conserve workload"
        );
    }

    auto finalize = [&]() {
        decision.predicted_makespan_ms = 0.0;
        decision.active_devices = 0;

        for (size_t i = 0; i < devices.size(); ++i) {
            auto& allocation =
                decision.allocations[i];

            allocation.compute_ms =
                devices[i].predict_compute(
                    allocation.iterations
                );

            allocation.completion_ms =
                devices[i].predict_completion(
                    allocation.iterations
                );

            if (allocation.iterations > 0) {
                ++decision.active_devices;
            }

            decision.predicted_makespan_ms =
                std::max(
                    decision.predicted_makespan_ms,
                    allocation.completion_ms
                );
        }
    };

    finalize();

    // Avoid unnecessary distribution when the
    // predicted improvement is too small.
    if (best_device < devices.size()) {
        double gain =
            (best_single -
             decision.predicted_makespan_ms)
            / best_single;

        if (gain < minimum_gain) {
            for (auto& allocation :
                 decision.allocations) {
                allocation.iterations = 0;
            }

            decision.allocations[best_device]
                .iterations = iterations;

            finalize();
        }

        decision.predicted_speedup =
            best_single /
            decision.predicted_makespan_ms;
    } else {
        // No single device can execute this workload.
        decision.predicted_speedup =
            std::numeric_limits<double>::quiet_NaN();
    }

    return decision;
}
