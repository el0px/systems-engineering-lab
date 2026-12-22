#include "executor.hpp"
#include <iostream>
#include <cassert>

int main() {
    Task task{
        1,
        TaskType::SUM_RANGE,
        1,
        1000000
    };

    TaskResult result = execute_task(task);

    assert(result.task_id == task.id);
    assert(result.result == 500000500000ULL);

    std::cout << "Task ID: " << result.task_id << '\n';
    std::cout << "Result: " << result.result << '\n';
    std::cout << "Execution time: "
              << result.execution_time_ns << " ns\n";

    std::cout << "Executor test passed\n";
}
