#include "cuda_backend.hpp"
#include "cuda_executor.cuh"

#include <cmath>
#include <memory>

WorkerGpu create_cuda_gpu() {
    auto gpu = std::make_shared<CUDAExecutor>();

    cudaDeviceProp properties{};

    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
        throw std::runtime_error("CUDA device properties unavailable");
    }

    return {
        {ComputeBackend::CUDA, gpu->device_name(),
         static_cast<uint32_t>(properties.multiProcessorCount),
         static_cast<uint64_t>(properties.totalGlobalMem), true},
        [gpu](const Task& task) {
            auto measured = gpu->execute(task);

            if (!std::isfinite(measured.kernel_ms) ||
                measured.kernel_ms < 0 || measured.kernel_ms > 1e9) {
                throw std::runtime_error("Invalid kernel duration");
            }

            return GpuMeasurement{
                measured.task_result,
                static_cast<uint64_t>(
                    std::llround(measured.kernel_ms * 1e6))
            };
        }
    };
}
