#include "benchmark_runner.hpp"
#include "thread_pool.hpp"
#include "parallel_executor.hpp"
#include "hardware.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <stdexcept>
#include <cstdint>

using Clock = std::chrono::steady_clock;

int main(int argc, char* argv[]) {
    try {
        if (argc != 2 && argc != 3) {
            throw std::runtime_error(
                "Usage: cpu_benchmark <threads> [local|remote]"
            );
        }

        auto threads = std::stoull(argv[1]);

        if (threads == 0 || threads > 256) {
            throw std::runtime_error(
                "Invalid thread count"
            );
        }

        HardwareInfo hardware = discover_hardware();

        auto init_start = Clock::now();

        ThreadPool pool(threads);

        auto init_end = Clock::now();

        double initialization_ms =
            std::chrono::duration<double, std::milli>(
                init_end - init_start
            ).count();

        std::cout << "Hostname: "
                  << hardware.hostname << '\n';

        std::cout << "CPU: "
                  << hardware.cpu_model << '\n';

        std::cout << "Logical threads: "
                  << hardware.logical_threads << '\n';

        std::cout << "Pool threads: "
                  << pool.size() << '\n';

        std::cout << "Initialization: "
                  << initialization_ms << " ms\n";

        std::string role = argc == 3 ? argv[2] : "local";
        if (role != "local" && role != "remote")
            throw std::invalid_argument("Expected local or remote");
        std::string device =
            role + "-node_CPU_" +
            std::to_string(threads) + "T";

        std::string filename =
            "benchmarks/" + device + ".csv";

        std::uint64_t next_task_id = 1;

        run_benchmark(
            device,
            "CPU",
            filename,

            [&](std::uint64_t n) -> BenchmarkResult {
                Task task{
                    next_task_id++,
                    TaskType::SUM_RANGE,
                    1,
                    n
                };

                auto start = Clock::now();

                TaskResult result =
                    execute_parallel(pool, task);

                auto end = Clock::now();

                double total_ms =
                    std::chrono::duration<double, std::milli>(
                        end - start
                    ).count();

                return {
                    result.result,
                    total_ms,
                    std::nullopt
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
