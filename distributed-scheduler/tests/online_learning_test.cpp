#include "online_learning.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <vector>
#include <cmath>
#include <chrono>

int main() {
    std::cout << std::fixed
              << std::setprecision(6);

    LinearModel initial{
        0.012447,
        0.329220,
        0.999934,
        0.037001,
        6
    };

    OnlineLinearModel model(initial);

    const double true_slope = 0.020;
    const double true_intercept = 0.400;

    const std::vector<uint64_t> workloads{
        1000000ULL,
        10000000ULL,
        50000000ULL,
        100000000ULL,
        500000000ULL,
        1000000000ULL
    };

    const uint64_t validation_workload =
        750000000ULL;

    double expected =
        true_intercept +
        true_slope *
        (validation_workload / 1e6);

    double initial_prediction =
        model.predict(validation_workload);

    double initial_error =
        std::abs(
            initial_prediction - expected
        );

    std::cout << "--- Online Learning Test ---\n";

    std::cout << "Initial slope: "
              << model.get_slope() << '\n';

    std::cout << "Initial intercept: "
              << model.get_intercept() << '\n';

    std::cout << "Initial validation error: "
              << initial_error << " ms\n";

    double total_update_ns = 0.0;

    int accepted = 0;
    int rejected = 0;

    for (int epoch = 0; epoch < 100; ++epoch) {
        for (uint64_t iterations : workloads) {

            double actual =
                true_intercept +
                true_slope *
                (iterations / 1e6);

            auto start =
                std::chrono::steady_clock::now();

            auto update =
                model.update(iterations, actual);

            auto end =
                std::chrono::steady_clock::now();

            total_update_ns +=
                std::chrono::duration<
                    double, std::nano
                >(end - start).count();

            if (update.accepted) {
                ++accepted;
            } else {
                ++rejected;
            }
        }

        if ((epoch + 1) % 10 == 0) {
            double prediction =
                model.predict(
                    validation_workload
                );

            std::cout << "\nEpoch "
                      << epoch + 1 << '\n';

            std::cout << "Slope: "
                      << model.get_slope() << '\n';

            std::cout << "Intercept: "
                      << model.get_intercept()
                      << '\n';

            std::cout << "Validation error: "
                      << std::abs(
                          prediction - expected
                      )
                      << " ms\n";
        }
    }

    double final_error = std::abs(
        model.predict(validation_workload) -
        expected
    );

    assert(accepted > 0);

    assert(final_error < initial_error);

    assert(final_error < 0.1);

    assert(
        model.observation_count() ==
        static_cast<uint64_t>(accepted)
    );

    assert(
        std::abs(
            model.get_slope() - true_slope
        ) < 0.001
    );

    std::cout << "\n--- Learning Results ---\n";

    std::cout << "Accepted updates: "
              << accepted << '\n';

    std::cout << "Rejected updates: "
              << rejected << '\n';

    std::cout << "Initial error: "
              << initial_error << " ms\n";

    std::cout << "Final error: "
              << final_error << " ms\n";

    std::cout << "Error reduction: "
              << (
                  1.0 -
                  final_error / initial_error
              ) * 100.0
              << "%\n";

    std::cout << "Average update cost: "
              << total_update_ns /
                 (accepted + rejected)
              << " ns\n";

    std::cout << "\nALL TESTS PASSED\n";

    return 0;
}
