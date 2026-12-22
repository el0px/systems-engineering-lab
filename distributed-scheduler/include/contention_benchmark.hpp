#pragma once

#include "thread_pool.hpp"
#include "parallel_executor.hpp"
#include "statistics.hpp"
#include "benchmark_config.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <future>
#include <barrier>
#include <chrono>
#include <stdexcept>
#include <cstdint>
#include <string>
#include <thread>

struct ContentionSample {
    double cpu_ms;
    double gpu_ms;
    double makespan_ms;
};

inline std::uint64_t range_sum(
    std::uint64_t first,
    std::uint64_t last
) {
    return (last - first + 1) *
           (first + last) / 2;
}

template <typename GPUExecutor>
void run_contention_benchmark(
    ThreadPool& pool,
    GPUExecutor& gpu,
    const std::string& device,
    const std::string& filename
) {
    using Clock = std::chrono::steady_clock;

    constexpr size_t warmups = 10;
    constexpr size_t measurements = 100;

    const std::vector<std::uint64_t> workloads = {
        1000000,
        10000000,
        100000000,
        500000000,
        1000000000
    };

    const std::vector<unsigned> cpu_percentages = {
        5, 25, 50, 75
    };

    std::ofstream output(filename);

    if (!output) {
        throw std::runtime_error(
            "Cannot create contention CSV"
        );
    }

    output
        << "device,iterations,cpu_percentage,run,"
        << "cpu_iterations,gpu_iterations,"
        << "isolated_cpu_ms,isolated_gpu_ms,"
        << "concurrent_cpu_ms,concurrent_gpu_ms,"
        << "makespan_ms\n";

    output << std::fixed << std::setprecision(9);

    std::cout << std::fixed << std::setprecision(6);

    std::uint64_t next_id = 1;

    for (auto n : workloads) {
        for (auto percentage : cpu_percentages) {
            auto cpu_n = n * percentage / 100;
            auto gpu_n = n - cpu_n;

            Task cpu_task{
                next_id++,
                TaskType::SUM_RANGE,
                1,
                cpu_n
            };

            Task gpu_task{
                next_id++,
                TaskType::SUM_RANGE,
                cpu_n + 1,
                n
            };

            auto run_cpu = [&]() {
                auto start = Clock::now();

                auto result =
                    execute_parallel(pool, cpu_task);

                auto end = Clock::now();

                if (result.result !=
                    range_sum(cpu_task.start,
                              cpu_task.end)) {
                    throw std::runtime_error(
                        "CPU result incorrect"
                    );
                }

                return std::chrono::duration<
                    double, std::milli
                >(end - start).count();
            };

            auto run_gpu = [&]() {
                auto result = gpu.execute(gpu_task);

                if (result.task_result.result !=
                    range_sum(gpu_task.start,
                              gpu_task.end)) {
                    throw std::runtime_error(
                        "GPU result incorrect"
                    );
                }

                return result.total_ms;
            };

            auto run_concurrent = [&]() {
                std::barrier gate(2);

                auto cpu_future = std::async(
                    std::launch::async,
                    [&]() {
                        gate.arrive_and_wait();
                        return run_cpu();
                    }
                );

                auto start = Clock::now();

                gate.arrive_and_wait();

                double gpu_ms = run_gpu();

                double cpu_ms = cpu_future.get();

                auto end = Clock::now();

                double makespan =
                    std::chrono::duration<
                        double, std::milli
                    >(end - start).count();

                return ContentionSample{
                    cpu_ms,
                    gpu_ms,
                    makespan
                };
            };

            std::vector<double> isolated_cpu;
            std::vector<double> isolated_gpu;
            std::vector<double> concurrent_cpu;
            std::vector<double> concurrent_gpu;
            std::vector<double> makespans;

            for (size_t i = 0;
                 i < warmups + measurements;
                 ++i) {

                double cpu_ms = 0.0;
                double gpu_ms = 0.0;

                ContentionSample concurrent{};

                // Rotate execution order to reduce
                // systematic ordering effects.
                switch (i % 3) {
                    case 0:
                        cpu_ms = run_cpu();
                        gpu_ms = run_gpu();
                        concurrent = run_concurrent();
                        break;

                    case 1:
                        gpu_ms = run_gpu();
                        concurrent = run_concurrent();
                        cpu_ms = run_cpu();
                        break;

                    case 2:
                        concurrent = run_concurrent();
                        cpu_ms = run_cpu();
                        gpu_ms = run_gpu();
                        break;
                }

                if (i < warmups) {
                    continue;
                }

                isolated_cpu.push_back(cpu_ms);
                isolated_gpu.push_back(gpu_ms);

                concurrent_cpu.push_back(
                    concurrent.cpu_ms
                );

                concurrent_gpu.push_back(
                    concurrent.gpu_ms
                );

                makespans.push_back(
                    concurrent.makespan_ms
                );

                output
                    << device << ','
                    << n << ','
                    << percentage << ','
                    << i - warmups + 1 << ','
                    << cpu_n << ','
                    << gpu_n << ','
                    << cpu_ms << ','
                    << gpu_ms << ','
                    << concurrent.cpu_ms << ','
                    << concurrent.gpu_ms << ','
                    << concurrent.makespan_ms
                    << '\n';
            }

            auto ic =
                calculate_statistics(isolated_cpu);

            auto ig =
                calculate_statistics(isolated_gpu);

            auto cc =
                calculate_statistics(concurrent_cpu);

            auto cg =
                calculate_statistics(concurrent_gpu);

            auto wall =
                calculate_statistics(makespans);

            double cpu_penalty =
                (cc.median / ic.median - 1.0)
                * 100.0;

            double gpu_penalty =
                (cg.median / ig.median - 1.0)
                * 100.0;

            double ideal_makespan =
                std::max(ic.median, ig.median);

            double overlap_penalty =
                (wall.median / ideal_makespan - 1.0)
                * 100.0;

            std::cout
                << "\nIterations: " << n
                << "\nCPU allocation: "
                << percentage << "%"

                << "\nIsolated CPU: "
                << ic.median << " ms"

                << "\nIsolated GPU: "
                << ig.median << " ms"

                << "\nConcurrent CPU: "
                << cc.median << " ms"

                << "\nConcurrent GPU: "
                << cg.median << " ms"

                << "\nCPU penalty: "
                << cpu_penalty << "%"

                << "\nGPU penalty: "
                << gpu_penalty << "%"

                << "\nIdeal makespan: "
                << ideal_makespan << " ms"

                << "\nActual makespan: "
                << wall.median << " ms"

                << "\nMakespan penalty: "
                << overlap_penalty << "%"

                << "\nMakespan P95: "
                << wall.p95 << " ms"

                << "\nCombined throughput: "
                << n / (wall.median / 1000.0)
                    / 1e9
                << " billion iterations/sec"

                << "\nCorrect: 100/100\n";

            output.flush();

            if (!output) {
                throw std::runtime_error(
                    "Contention CSV write failed"
                );
            }
        }
    }

    std::cout
        << "\nALL CONTENTION TESTS PASSED\n"
        << "Results saved to: "
        << filename << '\n';
}
