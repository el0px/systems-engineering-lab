#include "cuda_executor.cuh"
#include "benchmark_runner.hpp"

#include <iostream>
#include <chrono>
#include <stdexcept>
#include <vector>
#include <utility>

int main() {
    try {
        using Clock = std::chrono::steady_clock;

        auto start = Clock::now();

        CUDAExecutor executor;

        auto end = Clock::now();

        double initialization_ms =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        std::cout << "GPU: "
                  << executor.device_name() << '\n';

        std::cout << "Initialization: "
                  << initialization_ms << " ms\n";

        std::cout << "Threads per block: "
                  << executor.local_size() << '\n';

        std::cout << "Blocks: "
                  << executor.group_count() << '\n';

        const std::vector<
            std::pair<std::uint64_t, std::uint64_t>
        > ranges = {
            {0, 0},
            {1, 1},
            {100, 100},
            {100, 1000},
            {500000000, 1000000000},
            {999999999, 1000000000}
        };

        std::uint64_t next_id = 1;

        for (auto [first, last] : ranges) {
            Task task{
                next_id++,
                TaskType::SUM_RANGE,
                first,
                last
            };

            auto result = executor.execute(task);

            std::uint64_t expected =
                (last - first + 1) *
                (first + last) / 2;

            if (result.task_result.result != expected ||
                result.task_result.task_id != task.id) {
                throw std::runtime_error(
                    "Range correctness test failed"
                );
            }
        }

        std::cout << "ALL RANGE TESTS PASSED\n";

        run_benchmark(
            "local-node_RTX5070",
            "CUDA",
            "benchmarks/local-node_RTX5070.csv",

            [&](std::uint64_t n) -> BenchmarkResult {
                Task task{
                    next_id++,
                    TaskType::SUM_RANGE,
                    1,
                    n
                };

                auto result = executor.execute(task);

                return {
                    result.task_result.result,
                    result.total_ms,
                    result.kernel_ms
                };
            }
        );

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
