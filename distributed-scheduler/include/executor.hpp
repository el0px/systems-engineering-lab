#pragma once

#include "protocol.hpp"
#include <chrono>
#include <stdexcept>

inline TaskResult execute_task(const Task& task) {
    if (task.type != TaskType::SUM_RANGE) {
        throw std::invalid_argument("Unknown task type");
    }

    if (task.start > task.end ||
        task.end > 1000000000ULL) {
        throw std::invalid_argument("Invalid task range");
    }

    auto start_time = std::chrono::steady_clock::now();

    uint64_t result = 0;

    for (uint64_t i = task.start; i <= task.end; ++i) {
        result += i;
    }

    auto end_time = std::chrono::steady_clock::now();

    auto elapsed = std::chrono::duration_cast<
        std::chrono::nanoseconds
    >(end_time - start_time).count();

    return TaskResult{
        task.id,
        result,
        static_cast<uint64_t>(elapsed)
    };
}
