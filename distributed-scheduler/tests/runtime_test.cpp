#include "runtime_options.hpp"
#include "workload_generator.hpp"
#include "session_statistics.hpp"

#include <iostream>
#include <cassert>
#include <cmath>

int main() {
    std::cout
        << "--- Runtime Infrastructure Test ---\n";

    // Test fixed workloads.

    WorkloadGenerator fixed(
        1000000000ULL,
        false
    );

    for (int i = 0; i < 1000; ++i) {
        assert(fixed.next() == 1000000000ULL);
    }

    std::cout
        << "Fixed workload generation: PASSED\n";

    // Test deterministic mixed workloads.

    WorkloadGenerator mixed_a(
        1000000000ULL,
        true,
        42
    );

    WorkloadGenerator mixed_b(
        1000000000ULL,
        true,
        42
    );

    uint64_t minimum = 1000000000ULL;
    uint64_t maximum = 0;
    uint64_t total = 0;

    for (int i = 0; i < 1000; ++i) {
        uint64_t a = mixed_a.next();
        uint64_t b = mixed_b.next();

        assert(a == b);
        assert(a >= 1);
        assert(a <= 1000000000ULL);

        minimum = std::min(minimum, a);
        maximum = std::max(maximum, a);
        total += a;
    }

    std::cout
        << "Deterministic mixed workloads: PASSED\n";

    std::cout << "Minimum generated workload: "
              << minimum << '\n';

    std::cout << "Maximum generated workload: "
              << maximum << '\n';

    std::cout << "Mean generated workload: "
              << total / 1000.0 << '\n';

    // Test command-line configuration.

    char arg0[] = "controller";
    char arg1[] = "1000000000";
    char arg2[] = "16";
    char arg3[] = "--runs";
    char arg4[] = "1000";
    char arg5[] = "--checkpoint-every";
    char arg6[] = "100";
    char arg7[] = "--mixed";
    char arg8[] = "--probe-every";
    char arg9[] = "25";

    char* argv[]{
        arg0, arg1, arg2, arg3, arg4,
        arg5, arg6, arg7, arg8, arg9
    };

    auto options = parse_options(10, argv);

    assert(options.runs == 1000);
    assert(options.checkpoint_every == 100);
    assert(options.probe_every == 25);
    assert(options.local_threads == 16);
    assert(options.mixed);

    std::cout
        << "Runtime option parsing: PASSED\n";

    // Test session statistics.

    SessionStatistics statistics;

    statistics.reserve(3);

    statistics.observe({
        1000000000ULL,
        ExecutionMode::DISTRIBUTED,
        10.0,
        12.0,
        1.0,
        0.5,
        15.0
    });

    statistics.observe({
        500000000ULL,
        ExecutionMode::LOCAL_ONLY,
        6.0,
        5.0,
        1.0,
        0.5,
        5.0
    });

    statistics.observe({
        1000000000ULL,
        ExecutionMode::DISTRIBUTED,
        10.0,
        10.0,
        1.0,
        0.5,
        15.0
    });

    statistics.record_checkpoint(5.0);

    assert(statistics.count() == 3);

    assert(
        std::abs(statistics.mae() - 1.0)
        < 1e-9
    );

    assert(
        std::abs(
            statistics.rmse() -
            std::sqrt(5.0 / 3.0)
        ) < 1e-9
    );

    assert(
        std::abs(
            statistics.aggregate_speedup() -
            35.0 / 27.0
        ) < 1e-9
    );

    std::cout
        << "Session statistics: PASSED\n";

    statistics.print(35.0);

    std::cout
        << "\nALL TESTS PASSED\n";

    return 0;
}
