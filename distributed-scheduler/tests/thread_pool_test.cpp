#include "thread_pool.hpp"
#include "executor.hpp"
#include "partitioner.hpp"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <string>
#include <stdexcept>
#include <vector>
#include <future>

int main(int argc, char* argv[]) {
    using Clock = std::chrono::steady_clock;

    uint64_t iterations = argc > 1
        ? std::stoull(argv[1])
        : 1000000000ULL;

    if (iterations == 0 || iterations > 1000000000ULL) {
        throw std::invalid_argument("Invalid iteration count");
    }

    Task original{
        1,
        TaskType::SUM_RANGE,
        1,
        iterations
    };

    const uint64_t expected =
        iterations * (iterations + 1) / 2;

    std::cout << std::fixed << std::setprecision(3);

    std::cout << "--- Thread Pool Benchmark ---\n";
    std::cout << "Hostname threads: "
              << std::thread::hardware_concurrency()
              << '\n';

    std::cout << "Total iterations: "
              << iterations << '\n';

    double baseline_ms = 0.0;

    for (uint32_t count : {1, 2, 4, 8, 12, 16, 24}) {

        ThreadPool pool(count);

        auto partitions = partition_equal(
            original,
            count
        );

        std::vector<std::future<TaskResult>> futures;

        futures.reserve(partitions.size());

        auto start = Clock::now();

        for (const auto& task : partitions) {
            futures.push_back(
                pool.submit([task] {
                    return execute_task(task);
                })
            );
        }

        uint64_t combined = 0;

        for (auto& future : futures) {
            combined += future.get().result;
        }

        auto end = Clock::now();

        double elapsed = std::chrono::duration<
            double, std::milli
        >(end - start).count();

        if (combined != expected) {
            throw std::runtime_error(
                "Incorrect combined result"
            );
        }

        if (count == 1) {
            baseline_ms = elapsed;
        }

        double speedup = baseline_ms / elapsed;

        double efficiency =
            speedup / count * 100.0;

        double throughput =
            static_cast<double>(iterations)
            / (elapsed / 1000.0);

        std::cout << "\n--- "
                  << count << " Threads ---\n";

        std::cout << "Result: "
                  << combined << '\n';

        std::cout << "Time: "
                  << elapsed << " ms\n";

        std::cout << "Speedup: "
                  << speedup << "x\n";

        std::cout << "Parallel efficiency: "
                  << efficiency << "%\n";

        std::cout << "Throughput: "
                  << throughput / 1e9
                  << " billion iterations/s\n";

        std::cout << "Result verified\n";
    }

    return 0;
}
