#include "online_latency.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <chrono>
#include <cmath>

int main() {
    std::cout << std::fixed
              << std::setprecision(6);

    OnlineLatencyModel model(
        4.5,
        0.5,
        0.15
    );

    std::cout
        << "--- Online Latency Test ---\n";

    auto print_state =
        [&](const char* label) {

            std::cout << "\n"
                      << label << '\n';

            std::cout << "Mean: "
                      << model.mean()
                      << " ms\n";

            std::cout << "Stddev: "
                      << model.standard_deviation()
                      << " ms\n";

            std::cout << "Conservative estimate: "
                      << model.conservative_estimate()
                      << " ms\n";

            std::cout << "Observations: "
                      << model.observation_count()
                      << '\n';
        };

    print_state("Initial state");

    double total_update_ns = 0.0;

    auto observe = [&](double latency) {
        auto start =
            std::chrono::steady_clock::now();

        model.update(latency);

        auto end =
            std::chrono::steady_clock::now();

        total_update_ns +=
            std::chrono::duration<
                double, std::nano
            >(end - start).count();
    };

    // Phase A: Stable network.

    for (int i = 0; i < 50; ++i) {
        double latency =
            4.0 + (i % 5) * 0.2;

        observe(latency);
    }

    print_state("Stable network");

    assert(
        std::abs(model.mean() - 4.4) < 0.3
    );

    // Phase B: Network congestion.

    for (int i = 0; i < 50; ++i) {
        double latency =
            12.0 + (i % 5) * 0.4;

        observe(latency);

        if ((i + 1) % 10 == 0) {
            std::cout
                << "Congestion observation "
                << i + 1
                << ": "
                << model.mean()
                << " ms\n";
        }
    }

    print_state("Congested network");

    assert(model.mean() > 12.0);

    assert(model.mean() < 13.5);

    // Phase C: Network recovery.

    for (int i = 0; i < 50; ++i) {
        double latency =
            4.0 + (i % 5) * 0.2;

        observe(latency);
    }

    print_state("Recovered network");

    assert(
        std::abs(model.mean() - 4.4) < 0.3
    );

    // Verify state restoration.

    auto snapshot = model.snapshot();

    OnlineLatencyModel restored(snapshot);

    assert(restored.mean() == model.mean());

    assert(
        restored.variance() ==
        model.variance()
    );

    assert(
        restored.observation_count() ==
        model.observation_count()
    );

    assert(model.observation_count() == 150);

    assert(
        model.conservative_estimate() >=
        model.mean()
    );

    // Verify invalid observations are rejected.

    bool rejected = false;

    try {
        model.update(-1.0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    assert(rejected);

    std::cout
        << "\nState restoration: PASSED\n";

    std::cout
        << "Invalid observation: REJECTED\n";

    std::cout << "Average update cost: "
              << total_update_ns / 150.0
              << " ns\n";

    std::cout
        << "\nALL TESTS PASSED\n";

    return 0;
}
