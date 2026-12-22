#include "adaptive_engine.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <cmath>
#include <vector>
#include <chrono>

int main() {
    std::cout << std::fixed
              << std::setprecision(6);

    ClusterPerformanceModel initial{};

    initial.local_model = LinearModel{
        0.012, 0.3, 0.99, 0.05, 6
    };

    initial.remote_model = LinearModel{
        0.030, 0.5, 0.99, 0.05, 6
    };

    initial.overhead =
        calculate_statistics(
            {3.8, 4.0, 4.0, 4.0, 4.2}
        );

    AdaptiveEngine engine(initial);

    constexpr uint64_t workload =
        1000000000ULL;

    auto print_decision =
        [&](const char* label) {

            auto decision =
                engine.schedule_adaptive(
                    workload
                );

            std::cout << "\n"
                      << label << '\n';

            std::cout << "Mode: "
                      << execution_mode_name(
                          decision.mode
                      ) << '\n';

            std::cout << "Local iterations: "
                      << decision.local_iterations
                      << '\n';

            std::cout << "Remote iterations: "
                      << decision.remote_iterations
                      << '\n';

            std::cout << "Predicted time: "
                      << decision.predicted_total_ms
                      << " ms\n";

            std::cout << "Learned overhead: "
                      << engine.latency_model().mean()
                      << " ms\n";

            std::cout << "Local slope: "
                      << engine.local_model().get_slope()
                      << '\n';

            std::cout << "Remote slope: "
                      << engine.remote_model().get_slope()
                      << '\n';

            return decision;
        };

    const std::vector<uint64_t> workloads{
        1000000ULL,
        10000000ULL,
        50000000ULL,
        100000000ULL,
        250000000ULL,
        500000000ULL
    };

    double total_update_ns = 0.0;
    uint64_t updates = 0;

    auto simulate =
        [&](double local_slope,
            double remote_slope,
            double overhead,
            int epochs) {

            for (int epoch = 0;
                 epoch < epochs;
                 ++epoch) {

                for (auto iterations : workloads) {

                    double millions =
                        iterations / 1e6;

                    double local_ms =
                        0.3 +
                        local_slope * millions;

                    double remote_ms =
                        0.5 +
                        remote_slope * millions;

                    LearningObservation observation{
                        iterations,
                        iterations,
                        local_ms,
                        remote_ms,
                        remote_ms + overhead
                    };

                    auto start =
                        std::chrono::steady_clock::now();

                    auto result =
                        engine.observe(observation);

                    auto end =
                        std::chrono::steady_clock::now();

                    total_update_ns +=
                        std::chrono::duration<
                            double, std::nano
                        >(end - start).count();

                    ++updates;

                    assert(result.local_updated);
                    assert(result.remote_updated);
                    assert(result.latency_updated);
                }
            }
        };

    std::cout
        << "--- Adaptive Engine Test ---\n";

    auto static_initial =
        engine.schedule_static(workload);

    // Phase A: Normal operation.

    simulate(
        0.012,
        0.030,
        4.0,
        10
    );

    auto normal =
        print_decision("Normal operation");

    assert(
        normal.mode ==
        ExecutionMode::DISTRIBUTED
    );

    // Phase B: Network congestion.

    simulate(
        0.012,
        0.030,
        15.0,
        10
    );

    auto congested =
        print_decision("Network congestion");

    assert(
        congested.mode ==
        ExecutionMode::LOCAL_ONLY
    );

    // Phase C: Network recovery.

    simulate(
        0.012,
        0.030,
        4.0,
        10
    );

    auto recovered =
        print_decision("Network recovery");

    assert(
        recovered.mode ==
        ExecutionMode::DISTRIBUTED
    );

    // Phase D: Local CPU slowdown.

    simulate(
        0.040,
        0.030,
        4.0,
        100
    );

    auto slowed =
        print_decision("Local CPU slowdown");

    assert(
        slowed.remote_iterations >
        recovered.remote_iterations
    );

    assert(
        std::abs(
            engine.local_model().get_slope() -
            0.040
        ) < 0.002
    );

    // Verify static model remains unchanged.

    auto static_final =
        engine.schedule_static(workload);

    assert(
        static_initial.local_iterations ==
        static_final.local_iterations
    );

    assert(
        static_initial.remote_iterations ==
        static_final.remote_iterations
    );

    assert(
        static_initial.predicted_total_ms ==
        static_final.predicted_total_ms
    );

    std::cout
        << "\nStatic model isolation: PASSED\n";

    // Verify missing remote observations
    // do not modify remote models.

    auto before = engine.snapshot();

    LearningObservation local_only{
        100000000ULL,
        0,
        4.3,
        std::nullopt,
        std::nullopt
    };

    auto result =
        engine.observe(local_only);

    auto after = engine.snapshot();

    assert(result.local_updated);
    assert(!result.remote_updated);
    assert(!result.latency_updated);

    assert(
        before.remote.observations ==
        after.remote.observations
    );

    assert(
        before.latency.observations ==
        after.latency.observations
    );

    std::cout
        << "Observation isolation: PASSED\n";

    // Verify invalid observations do not
    // partially update the engine.

    bool rejected = false;

    try {
        engine.observe(
            LearningObservation{
                1000000ULL,
                1000000ULL,
                0.5,
                2.0,
                1.0
            }
        );
    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    assert(rejected);

    assert(
        engine.local_model().observation_count() ==
        after.local.observations
    );

    std::cout
        << "Invalid observation isolation: PASSED\n";

    // Verify persistence of all three models.

    HardwareInfo local_hw{};
    local_hw.hostname = "local-node";
    local_hw.cpu_model = "Ryzen 9 9900X";
    local_hw.pool_threads = 16;

    HardwareInfo remote_hw{};
    remote_hw.hostname = "remote-node";
    remote_hw.cpu_model = "Ryzen 5 3600";
    remote_hw.pool_threads = 12;

    auto metadata = create_model_metadata(
        local_hw,
        remote_hw,
        TaskType::SUM_RANGE
    );

    const std::string directory =
        "benchmarks/adaptive_engine_test";

    save_learning_state(
        engine.snapshot(),
        metadata,
        directory
    );

    auto restored =
        load_learning_state(
            metadata,
            directory
        );

    assert(restored.has_value());

    AdaptiveEngine resumed(
        initial,
        *restored
    );

    auto original_decision =
        engine.schedule_adaptive(workload);

    auto resumed_decision =
        resumed.schedule_adaptive(workload);

    assert(
        original_decision.predicted_total_ms ==
        resumed_decision.predicted_total_ms
    );

    assert(
        original_decision.remote_iterations ==
        resumed_decision.remote_iterations
    );

    assert(
        resumed.latency_model().mean() ==
        engine.latency_model().mean()
    );

    std::cout
        << "Integrated persistence: PASSED\n";

    std::cout << "\n--- Engine Results ---\n";

    std::cout << "Local observations: "
              << engine.local_model()
                       .observation_count()
              << '\n';

    std::cout << "Remote observations: "
              << engine.remote_model()
                       .observation_count()
              << '\n';

    std::cout << "Latency observations: "
              << engine.latency_model()
                       .observation_count()
              << '\n';

    std::cout << "Combined update cost: "
              << total_update_ns / updates
              << " ns\n";

    std::cout << "Learning state size: "
              << sizeof(ClusterLearningState)
              << " bytes\n";

    std::cout << "State file size: "
              << std::filesystem::file_size(
                  learning_state_path(
                      metadata,
                      directory
                  )
              )
              << " bytes\n";

    std::cout
        << "\nALL TESTS PASSED\n";

    return 0;
}
