#include "scheduler.hpp"
#include "statistics.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>

void test_scheduler(
    uint64_t iterations,
    double latency
) {
    auto decision = schedule_latency_aware(
        iterations,
        78.613e9,
        21.895e9,
        latency
    );

    assert(
        decision.local_iterations +
        decision.remote_iterations ==
        iterations
    );

    std::cout << "\n--- Scheduling Test ---\n";

    std::cout << "Iterations: "
              << iterations << '\n';

    std::cout << "Overhead: "
              << latency << " ms\n";

    std::cout << "Decision: "
              << (
                  decision.mode ==
                  SchedulingMode::DISTRIBUTED
                  ? "DISTRIBUTED"
                  : "LOCAL_ONLY"
              ) << '\n';

    std::cout << "Local iterations: "
              << decision.local_iterations << '\n';

    std::cout << "Remote iterations: "
              << decision.remote_iterations << '\n';

    std::cout << "Local baseline: "
              << decision.local_baseline_ms
              << " ms\n";

    std::cout << "Predicted total: "
              << decision.predicted_total_ms
              << " ms\n";

    std::cout << "Predicted speedup: "
              << decision.predicted_speedup
              << "x\n";
}

int main() {
    std::cout << std::fixed
              << std::setprecision(3);

    auto stats = calculate_statistics({
        4, 3, 5, 4, 307,
        4, 3, 5, 4, 3
    });

    assert(stats.median == 4.0);
    assert(stats.maximum == 307.0);

    std::cout << "--- Statistics Test ---\n";
    std::cout << "Mean: " << stats.mean << '\n';
    std::cout << "Median: " << stats.median << '\n';
    std::cout << "P95: " << stats.p95 << '\n';

    for (double latency : {
        0.0, 1.0, 4.0, 10.0, 20.0, 307.0
    }) {
        test_scheduler(
            1000000000ULL,
            latency
        );
    }

    test_scheduler(100000000ULL, 4.0);
    test_scheduler(10000000ULL, 4.0);

    auto high_latency = schedule_latency_aware(
        1000000000ULL,
        78.613e9,
        21.895e9,
        307.0
    );

    assert(
        high_latency.mode ==
        SchedulingMode::LOCAL_ONLY
    );

    auto low_latency = schedule_latency_aware(
        1000000000ULL,
        78.613e9,
        21.895e9,
        1.0
    );

    assert(
        low_latency.mode ==
        SchedulingMode::DISTRIBUTED
    );

    std::cout << "\nALL TESTS PASSED\n";

    return 0;
}
