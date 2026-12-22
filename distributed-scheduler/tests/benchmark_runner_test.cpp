#include "benchmark_runner.hpp"
#include <chrono>

int main() {
    try {
        run_benchmark(
            "Synthetic",
            "TEST",
            "benchmarks/runner_test.csv",

            [](std::uint64_t n) -> BenchmarkResult {
                return {
                    benchmark_config::expected_sum(n),
                    0.5,
                    std::nullopt
                };
            }
        );

        return 0;

    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
