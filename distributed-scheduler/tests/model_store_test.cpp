#include "model_store.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <chrono>
#include <fstream>

int main() {
    std::cout << std::fixed
              << std::setprecision(9);

    ClusterPerformanceModel original{};

    original.local_model = LinearModel{
        0.012447,
        0.329220,
        0.999934,
        0.037001,
        6
    };

    original.remote_model = LinearModel{
        0.033546,
        1.033323,
        0.988330,
        1.333350,
        6
    };

    original.overhead = calculate_statistics({
        3.9, 4.1, 4.2, 4.3, 4.4,
        4.5, 4.8, 5.1, 6.2, 9.7
    });

    const std::string filename =
        "benchmarks/test_model.dat";

    auto save_start =
        std::chrono::steady_clock::now();

    save_performance_model(
        original,
        filename
    );

    auto save_end =
        std::chrono::steady_clock::now();

    auto load_start =
        std::chrono::steady_clock::now();

    auto loaded =
        load_performance_model(filename);

    auto load_end =
        std::chrono::steady_clock::now();

    assert(
        original.local_model.slope ==
        loaded.local_model.slope
    );

    assert(
        original.local_model.intercept ==
        loaded.local_model.intercept
    );

    assert(
        original.remote_model.slope ==
        loaded.remote_model.slope
    );

    assert(
        original.remote_model.intercept ==
        loaded.remote_model.intercept
    );

    assert(
        original.overhead.median ==
        loaded.overhead.median
    );

    assert(
        original.overhead.p95 ==
        loaded.overhead.p95
    );

    std::cout << "--- Persistence Test ---\n";

    std::cout << "Save time: "
              << std::chrono::duration<
                  double, std::milli
              >(save_end - save_start).count()
              << " ms\n";

    std::cout << "Load time: "
              << std::chrono::duration<
                  double, std::milli
              >(load_end - load_start).count()
              << " ms\n";

    std::cout << "File size: "
              << std::filesystem::file_size(filename)
              << " bytes\n";

    for (uint64_t iterations : {
        1000000ULL,
        10000000ULL,
        100000000ULL,
        500000000ULL,
        1000000000ULL
    }) {
        auto before = schedule_with_model(
            iterations,
            original
        );

        auto after = schedule_with_model(
            iterations,
            loaded
        );

        assert(before.mode == after.mode);

        assert(
            before.local_iterations ==
            after.local_iterations
        );

        assert(
            before.remote_iterations ==
            after.remote_iterations
        );

        assert(
            before.predicted_total_ms ==
            after.predicted_total_ms
        );

        std::cout << "\nWorkload: "
                  << iterations / 1e6
                  << "M\n";

        std::cout << "Mode: "
                  << execution_mode_name(after.mode)
                  << '\n';

        std::cout << "Prediction: "
                  << after.predicted_total_ms
                  << " ms\n";

        std::cout << "Persistence verified\n";
    }

    // Verify corrupted files are rejected.

    const std::string bad_file =
        "benchmarks/corrupted_model.dat";

    {
        std::ofstream out(bad_file);
        out << "INVALID_MODEL\n";
    }

    bool rejected = false;

    try {
        load_performance_model(bad_file);
    } catch (const std::exception&) {
        rejected = true;
    }

    assert(rejected);

    std::filesystem::remove(bad_file);

    std::cout << "\nCorrupted model rejected\n";
    std::cout << "ALL TESTS PASSED\n";

    return 0;
}
