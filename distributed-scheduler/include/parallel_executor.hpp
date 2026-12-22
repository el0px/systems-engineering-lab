#pragma once

#include "thread_pool.hpp"
#include "partitioner.hpp"
#include "executor.hpp"

#include <chrono>
#include <vector>
#include <future>
#include <stdexcept>

inline TaskResult execute_parallel(
    ThreadPool& pool,
    const Task& original
) {
    if (original.type != TaskType::SUM_RANGE) {
        throw std::invalid_argument("Unsupported task type");
    }

    auto start = std::chrono::steady_clock::now();

    auto partitions = partition_equal(
        original,
        static_cast<uint32_t>(pool.size())
    );

    std::vector<std::future<TaskResult>> futures;

    futures.reserve(partitions.size());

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

    auto end = std::chrono::steady_clock::now();

    auto elapsed = std::chrono::duration_cast<
        std::chrono::nanoseconds
    >(end - start).count();

    return TaskResult{
        original.id,
        combined,
        static_cast<uint64_t>(elapsed)
    };
}
