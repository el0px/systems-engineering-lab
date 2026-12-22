#include "online_model_store.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <cmath>
#include <chrono>
#include <vector>

int main() {
    std::cout << std::fixed
              << std::setprecision(12);

    LinearModel initial{
        0.012447,
        0.329220,
        0.999934,
        0.037001,
        6
    };

    OnlineLinearModel continuous(initial);
    OnlineLinearModel interrupted(initial);
    OnlineLinearModel remote(initial);

    HardwareInfo local_hardware{};
    local_hardware.hostname = "local-node";
    local_hardware.cpu_model = "Ryzen 9 9900X";
    local_hardware.pool_threads = 16;

    HardwareInfo remote_hardware{};
    remote_hardware.hostname = "remote-node";
    remote_hardware.cpu_model = "Ryzen 5 3600";
    remote_hardware.pool_threads = 12;

    auto metadata = create_model_metadata(
        local_hardware,
        remote_hardware,
        TaskType::SUM_RANGE
    );

    const std::string directory =
        "benchmarks/learning_state_test";

    const std::vector<uint64_t> workloads{
        1000000ULL,
        10000000ULL,
        50000000ULL,
        100000000ULL,
        500000000ULL,
        1000000000ULL
    };

    auto train_epoch =
        [&](OnlineLinearModel& model) {
            for (auto iterations : workloads) {
                double actual =
                    0.4 +
                    0.020 * (iterations / 1e6);

                auto result =
                    model.update(
                        iterations,
                        actual
                    );

                assert(result.accepted);
            }
        };

    // Uninterrupted learning.

    for (int i = 0; i < 100; ++i) {
        train_epoch(continuous);
    }

    // Interrupted learning.

    for (int i = 0; i < 50; ++i) {
        train_epoch(interrupted);
    }

    auto before = interrupted.snapshot();

    ClusterLearningState cluster{
        before,
        remote.snapshot()
    };

    auto save_start =
        std::chrono::steady_clock::now();

    save_learning_state(
        cluster,
        metadata,
        directory
    );

    auto save_end =
        std::chrono::steady_clock::now();

    auto restored = load_learning_state(
        metadata,
        directory
    );

    auto load_end =
        std::chrono::steady_clock::now();

    assert(restored.has_value());

    OnlineLinearModel resumed(
        restored->local
    );

    auto after = resumed.snapshot();

    assert(before.intercept == after.intercept);
    assert(before.slope == after.slope);
    assert(before.p00 == after.p00);
    assert(before.p01 == after.p01);
    assert(before.p11 == after.p11);

    assert(
        before.forgetting_factor ==
        after.forgetting_factor
    );

    assert(
        before.observations ==
        after.observations
    );

    std::cout
        << "--- Learning Persistence Test ---\n";

    std::cout << "Saved observations: "
              << before.observations << '\n';

    std::cout << "Restored observations: "
              << resumed.observation_count()
              << '\n';

    std::cout
        << "Exact state restoration: PASSED\n";

    // Continue learning after restart.

    for (int i = 0; i < 50; ++i) {
        train_epoch(resumed);
    }

    auto final_continuous =
        continuous.snapshot();

    auto final_resumed =
        resumed.snapshot();

    assert(
        final_continuous.slope ==
        final_resumed.slope
    );

    assert(
        final_continuous.intercept ==
        final_resumed.intercept
    );

    assert(
        final_continuous.p00 ==
        final_resumed.p00
    );

    assert(
        final_continuous.p01 ==
        final_resumed.p01
    );

    assert(
        final_continuous.p11 ==
        final_resumed.p11
    );

    assert(
        final_continuous.observations ==
        final_resumed.observations
    );

    std::cout << "\nContinuous slope: "
              << continuous.get_slope()
              << '\n';

    std::cout << "Resumed slope: "
              << resumed.get_slope()
              << '\n';

    std::cout << "Continuous intercept: "
              << continuous.get_intercept()
              << '\n';

    std::cout << "Resumed intercept: "
              << resumed.get_intercept()
              << '\n';

    std::cout
        << "Learning continuity: PASSED\n";

    // Configuration invalidation.

    auto changed = metadata;
    changed.local_threads = 8;

    assert(!load_learning_state(
        changed,
        directory
    ).has_value());

    std::cout
        << "Configuration invalidation: PASSED\n";

    // Calibration invalidation.

    changed = metadata;
    ++changed.trained_at;

    assert(!load_learning_state(
        changed,
        directory
    ).has_value());

    std::cout
        << "Calibration invalidation: PASSED\n";

    auto path = learning_state_path(
        metadata,
        directory
    );

    std::cout << "\nState file size: "
              << std::filesystem::file_size(path)
              << " bytes\n";

    std::cout << "Save time: "
              << std::chrono::duration<
                     double, std::milli
                 >(save_end - save_start).count()
              << " ms\n";

    std::cout << "Load time: "
              << std::chrono::duration<
                     double, std::milli
                 >(load_end - save_end).count()
              << " ms\n";

    // Corruption test.

    {
        std::ofstream out(path);
        out << "CORRUPTED_STATE";
    }

    assert(!load_learning_state(
        metadata,
        directory
    ).has_value());

    std::cout
        << "Corrupted state rejected\n";

    // Save the final valid state.

    save_learning_state(
        ClusterLearningState{
            resumed.snapshot(),
            remote.snapshot()
        },
        metadata,
        directory
    );

    std::cout << "\nALL TESTS PASSED\n";

    return 0;
}
