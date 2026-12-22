#include "heterogeneous_executor.hpp"
#include <iostream>

int main() {
    ThreadPool pool(2);
    using B = ComputeBackend;
    WorkerGpu gpu{{B::OPENCL, "test", 1, 1, true}, [](const Task& t) {
        return GpuMeasurement{{t.id, (t.start + t.end)*(t.end-t.start+1)/2, 1}, 1};
    }};
    for (uint64_t count : {1, 2, 37, 101}) {
        for (uint64_t cpu = 0; cpu <= count; ++cpu) {
            HeterogeneousTask t{7, TaskType::SUM_RANGE, 19, 18+count, cpu,
                                cpu == count ? B::CPU : B::OPENCL};
            auto r = execute_heterogeneous(pool, t, gpu);
            validate_result_for_task(t, r);
        }
    }
    HeterogeneousTask t{8, TaskType::SUM_RANGE, 5, 8, 2, B::OPENCL};
    auto reject = [&] {
        try { execute_heterogeneous(pool, t, gpu); }
        catch (const std::exception&) { return; }
        throw std::runtime_error("Accepted invalid task or result");
    };
    gpu.capability.available = false;
    reject();
    gpu.capability.available = true;
    gpu.run = [](const Task&) { return GpuMeasurement{{8, 0, 1}, 1}; };
    reject();
    t.cpu_iterations = 5;
    reject();
    std::cout << "Executor checks passed\n";
}
