#pragma once

#include <cuda_runtime.h>

#include "protocol.hpp"

#include <vector>
#include <string>
#include <chrono>
#include <stdexcept>
#include <cstdint>
#include <mutex>

struct CUDAExecutionResult {
    TaskResult task_result;
    double kernel_ms;
    double total_ms;
};

namespace cuda_detail {

using u64 = unsigned long long;

static __global__ void sum_range(
    u64 start,
    u64 end,
    u64* partial
) {
    extern __shared__ u64 scratch[];

    unsigned int lid = threadIdx.x;

    u64 gid =
        static_cast<u64>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    u64 stride =
        static_cast<u64>(gridDim.x) * blockDim.x;

    u64 sum = 0;

    for (u64 i = start + gid;
         i <= end;
         i += stride) {
        sum += i;
    }

    scratch[lid] = sum;

    __syncthreads();

    for (unsigned int offset = blockDim.x / 2;
         offset > 0;
         offset >>= 1) {

        if (lid < offset) {
            scratch[lid] += scratch[lid + offset];
        }

        __syncthreads();
    }

    if (lid == 0) {
        partial[blockIdx.x] = scratch[0];
    }
}

}

class CUDAExecutor {
private:
    using u64 = cuda_detail::u64;

    int device_id_ = 0;
    std::string device_name_;

    int threads_ = 256;
    int blocks_ = 0;

    u64* device_partial_ = nullptr;

    cudaStream_t stream_ = nullptr;
    cudaEvent_t kernel_start_ = nullptr;
    cudaEvent_t kernel_end_ = nullptr;

    std::vector<u64> partial_;

    std::mutex mutex_;

    static void check(
        cudaError_t error,
        const char* operation
    ) {
        if (error != cudaSuccess) {
            throw std::runtime_error(
                std::string(operation) + ": " +
                cudaGetErrorString(error)
            );
        }
    }

    void cleanup() noexcept {
        if (cudaSetDevice(device_id_) != cudaSuccess) {
            return;
        }

        if (stream_) {
            cudaStreamSynchronize(stream_);
        }

        if (kernel_start_) {
            cudaEventDestroy(kernel_start_);
        }

        if (kernel_end_) {
            cudaEventDestroy(kernel_end_);
        }

        if (device_partial_) {
            cudaFree(device_partial_);
        }

        if (stream_) {
            cudaStreamDestroy(stream_);
        }

        kernel_start_ = nullptr;
        kernel_end_ = nullptr;
        device_partial_ = nullptr;
        stream_ = nullptr;
    }

    void initialize() {
        check(cudaSetDevice(device_id_),
              "Device selection");

        cudaDeviceProp properties{};

        check(cudaGetDeviceProperties(
            &properties, device_id_
        ), "Device properties");

        device_name_ = properties.name;

        cudaFuncAttributes attributes{};

        check(cudaFuncGetAttributes(
            &attributes,
            cuda_detail::sum_range
        ), "Kernel attributes");

        while (
            threads_ > properties.maxThreadsPerBlock ||
            threads_ > attributes.maxThreadsPerBlock
        ) {
            threads_ /= 2;
        }

        if (threads_ == 0 ||
            properties.multiProcessorCount == 0) {
            throw std::runtime_error(
                "Invalid CUDA configuration"
            );
        }

        blocks_ = properties.multiProcessorCount * 4;

        partial_.resize(blocks_);

        check(cudaStreamCreateWithFlags(
            &stream_, cudaStreamNonBlocking
        ), "Stream creation");

        check(cudaMalloc(
            reinterpret_cast<void**>(&device_partial_),
            blocks_ * sizeof(u64)
        ), "Device allocation");

        check(cudaEventCreate(&kernel_start_),
              "Start event creation");

        check(cudaEventCreate(&kernel_end_),
              "End event creation");
    }

public:
    explicit CUDAExecutor(int device_id = 0)
        : device_id_(device_id) {
        try {
            initialize();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~CUDAExecutor() {
        cleanup();
    }

    CUDAExecutor(const CUDAExecutor&) = delete;

    CUDAExecutor& operator=(
        const CUDAExecutor&
    ) = delete;

    const std::string& device_name() const {
        return device_name_;
    }

    int local_size() const {
        return threads_;
    }

    int group_count() const {
        return blocks_;
    }

    CUDAExecutionResult execute(const Task& task) {
        if (task.type != TaskType::SUM_RANGE ||
            task.start > task.end ||
            task.end > 1000000000ULL) {
            throw std::runtime_error(
                "Invalid CUDA task"
            );
        }

        using Clock = std::chrono::steady_clock;

        auto start_time = Clock::now();

        std::lock_guard<std::mutex> lock(mutex_);

        check(cudaSetDevice(device_id_),
              "Device selection");

        size_t shared_bytes =
            threads_ * sizeof(u64);

        check(cudaEventRecord(
            kernel_start_, stream_
        ), "Start event");

        cuda_detail::sum_range<<<
            blocks_,
            threads_,
            shared_bytes,
            stream_
        >>>(
            task.start,
            task.end,
            device_partial_
        );

        check(cudaGetLastError(),
              "Kernel launch");

        check(cudaEventRecord(
            kernel_end_, stream_
        ), "End event");

        check(cudaMemcpyAsync(
            partial_.data(),
            device_partial_,
            blocks_ * sizeof(u64),
            cudaMemcpyDeviceToHost,
            stream_
        ), "Result readback");

        check(cudaStreamSynchronize(stream_),
              "Stream synchronization");

        std::uint64_t result = 0;

        for (auto value : partial_) {
            result += value;
        }

        float kernel_ms = 0;

        check(cudaEventElapsedTime(
            &kernel_ms,
            kernel_start_,
            kernel_end_
        ), "Kernel profiling");

        auto end_time = Clock::now();

        auto elapsed_ns =
            std::chrono::duration_cast<
                std::chrono::nanoseconds
            >(end_time - start_time).count();

        return {
            TaskResult{
                task.id,
                result,
                static_cast<std::uint64_t>(elapsed_ns)
            },
            static_cast<double>(kernel_ms),
            elapsed_ns / 1e6
        };
    }
};
