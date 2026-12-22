#include "partitioner.hpp"
#include "executor.hpp"

#include <iostream>
#include <cassert>

void test_partitions(
    const std::vector<Task>& tasks,
    const Task& original
) {
    uint64_t total_result = 0;
    uint64_t total_items = 0;
    uint64_t expected_start = original.start;

    for (const auto& task : tasks) {
        assert(task.start == expected_start);
        assert(task.end >= task.start);

        uint64_t size = task.end - task.start + 1;

        TaskResult result = execute_task(task);

        total_result += result.result;
        total_items += size;

        expected_start = task.end + 1;

        std::cout << "Partition " << task.id
                  << ": " << task.start
                  << " - " << task.end
                  << " (" << size << " items)\n";
    }

    uint64_t expected_result =
        execute_task(original).result;

    assert(total_result == expected_result);
    assert(total_items ==
           original.end - original.start + 1);

    assert(expected_start == original.end + 1);

    std::cout << "Total result: "
              << total_result << '\n';

    std::cout << "Partition test passed\n";
}

int main() {
    Task original{
        1,
        TaskType::SUM_RANGE,
        1,
        100000000
    };

    std::cout << "--- Equal Partitioning ---\n";

    auto equal = partition_equal(original, 2);

    test_partitions(equal, original);

    std::cout << "\n--- Weighted Partitioning ---\n";

    auto weighted = partition_weighted(
        original,
        {24, 12}
    );

    test_partitions(weighted, original);

    return 0;
}
