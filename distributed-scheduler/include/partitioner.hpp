#pragma once

#include <vector>
#include <cstdint>
#include <stdexcept>
#include <algorithm>

#include "protocol.hpp"

inline std::vector<Task> partition_equal(
    const Task& original,
    uint32_t partitions
) {
    if (partitions == 0) {
        throw std::invalid_argument(
            "Partition count cannot be zero"
        );
    }

    if (original.start > original.end ||
        original.end > 1000000000ULL) {
        throw std::invalid_argument("Invalid range");
    }

    uint64_t total_items =
        original.end - original.start + 1;

    partitions = static_cast<uint32_t>(
        std::min<uint64_t>(partitions, total_items)
    );

    uint64_t base_size = total_items / partitions;
    uint64_t remainder = total_items % partitions;

    std::vector<Task> tasks;
    tasks.reserve(partitions);

    uint64_t current_start = original.start;

    for (uint32_t i = 0; i < partitions; ++i) {
        uint64_t size = base_size;

        if (i < remainder) {
            ++size;
        }

        uint64_t current_end =
            current_start + size - 1;

        tasks.push_back(Task{
            static_cast<uint64_t>(i) + 1,
            original.type,
            current_start,
            current_end
        });

        current_start = current_end + 1;
    }

    return tasks;
}


inline std::vector<Task> partition_weighted(
    const Task& original,
    const std::vector<uint32_t>& weights
) {
    if (weights.empty()) {
        throw std::invalid_argument("No worker weights");
    }

    if (original.start > original.end ||
        original.end > 1000000000ULL) {
        throw std::invalid_argument("Invalid range");
    }

    uint64_t total_weight = 0;

    for (uint32_t weight : weights) {
        if (weight == 0) {
            throw std::invalid_argument("Zero weight");
        }

        total_weight += weight;
    }

    uint64_t total_items =
        original.end - original.start + 1;

    std::vector<Task> tasks;

    uint64_t assigned = 0;

    for (std::size_t i = 0; i < weights.size(); ++i) {
        uint64_t size;

        if (i == weights.size() - 1) {
            size = total_items - assigned;
        } else {
            size = total_items * weights[i]
                   / total_weight;
        }

        if (size == 0) {
            continue;
        }

        uint64_t start = original.start + assigned;
        uint64_t end = start + size - 1;

        tasks.push_back(Task{
            static_cast<uint64_t>(i) + 1,
            original.type,
            start,
            end
        });

        assigned += size;
    }

    return tasks;
}
