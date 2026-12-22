#include "model_scheduler.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>

void print_decision(
    uint64_t iterations,
    const ClusterPerformanceModel& model,
    LatencyPolicy policy
) {
    auto decision = schedule_with_model(
        iterations,
        model,
        policy
    );

    assert(
        decision.local_iterations +
        decision.remote_iterations ==
        iterations
    );

    assert(
        decision.predicted_total_ms <=
        decision.baseline_ms
    );

    std::cout << "\nWorkload: "
              << iterations / 1e6
              << "M iterations\n";

    std::cout << "Policy: "
              << (
                  policy == LatencyPolicy::MEDIAN
                  ? "MEDIAN"
                  : "P95"
              ) << '\n';

    std::cout << "Mode: "
              << execution_mode_name(decision.mode)
              << '\n';

    std::cout << "Local iterations: "
              << decision.local_iterations << '\n';

    std::cout << "Remote iterations: "
              << decision.remote_iterations << '\n';

    std::cout << "Communication overhead: "
              << decision.overhead_ms << " ms\n";

    std::cout << "Local baseline: "
              << decision.baseline_ms << " ms\n";

    std::cout << "Predicted total: "
              << decision.predicted_total_ms
              << " ms\n";

    std::cout << "Predicted speedup: "
              << decision.predicted_speedup
              << "x\n";
}

int main() {
    std::cout << std::fixed
              << std::setprecision(6);

    ClusterPerformanceModel model{};

    model.local_model = LinearModel{
        0.012447,
        0.329220,
        0.999934,
        0.037001,
        6
    };

    model.remote_model = LinearModel{
        0.033546,
        1.033323,
        0.988330,
        1.333350,
        6
    };

    model.overhead.median = 4.418826;
    model.overhead.p95 = 9.674858;

    std::cout << "--- Model Scheduler Test ---\n";

    for (uint64_t iterations : {
        1000000ULL,
        10000000ULL,
        100000000ULL,
        250000000ULL,
        500000000ULL,
        750000000ULL,
        1000000000ULL
    }) {
        print_decision(
            iterations,
            model,
            LatencyPolicy::MEDIAN
        );

        print_decision(
            iterations,
            model,
            LatencyPolicy::P95
        );
    }

    auto small = schedule_with_model(
        10000000ULL,
        model
    );

    assert(
        small.mode == ExecutionMode::LOCAL_ONLY
    );

    auto large = schedule_with_model(
        1000000000ULL,
        model
    );

    assert(
        large.mode == ExecutionMode::DISTRIBUTED
    );

    // Synthetic test: a much faster remote node.

    auto fast_remote = model;

    fast_remote.remote_model.slope = 0.001;
    fast_remote.remote_model.intercept = 0.01;
    fast_remote.overhead.median = 0.01;

    auto remote_only = schedule_with_model(
        1000000ULL,
        fast_remote
    );

    assert(
        remote_only.mode ==
        ExecutionMode::REMOTE_ONLY
    );

    std::cout << "\nALL TESTS PASSED\n";

    return 0;
}
