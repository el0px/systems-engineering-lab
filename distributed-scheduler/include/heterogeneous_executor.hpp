#pragma once
#include "heterogeneous_protocol.hpp"
#include "parallel_executor.hpp"
#include <functional>
#include <future>
#include <chrono>

struct GpuMeasurement {
    TaskResult task;
    uint64_t kernel_ns;
};

struct WorkerGpu {
    DeviceCapability capability{ComputeBackend::OPENCL, "OpenCL unavailable", 0, 0, false};
    std::function<GpuMeasurement(const Task&)> run;
};

inline HeterogeneousTaskResult execute_heterogeneous(
    ThreadPool& pool, const HeterogeneousTask& task, const WorkerGpu& gpu
) {
    using Clock = std::chrono::steady_clock;
    const auto begin = Clock::now();
    const auto gpu_count = heterogeneous_gpu_iterations(task);
    if (gpu_count && (!gpu.run || !gpu.capability.available ||
                      task.gpu_backend != gpu.capability.backend))
        throw std::invalid_argument("Requested GPU unavailable");

    HeterogeneousTaskResult out{};
    out.task_id = task.id;
    const auto split = task.start + task.cpu_iterations;
    auto run_gpu = [&] {
        const Task suffix{task.id, task.type, split, task.end};
        auto measured = gpu.run(suffix);
        if (measured.task.task_id != task.id ||
            measured.task.result != (split + task.end) * gpu_count / 2)
            throw std::runtime_error("Invalid GPU result");
        return measured;
    };
    std::future<GpuMeasurement> pending;
    if (gpu_count && task.cpu_iterations)
        pending = std::async(std::launch::async, run_gpu);
    if (task.cpu_iterations) {
        auto cpu = execute_parallel(pool, {task.id, task.type, task.start, split - 1});
        out.cpu_execution_ns = cpu.execution_time_ns;
        out.result = cpu.result;
    }
    if (gpu_count) {
        auto measured = pending.valid() ? pending.get() : run_gpu();
        out.result += measured.task.result;
        out.gpu_execution_ns = measured.task.execution_time_ns;
        out.gpu_kernel_ns = measured.kernel_ns;
    }
    out.total_execution_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - begin).count();
    validate_result_for_task(task, out);
    return out;
}
