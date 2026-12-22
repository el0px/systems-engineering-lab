#pragma once

#define CL_TARGET_OPENCL_VERSION 120

#include <CL/cl.h>

#include "protocol.hpp"

#include <vector>
#include <string>
#include <chrono>
#include <stdexcept>
#include <cstdint>
#include <mutex>

struct OpenCLExecutionResult {
    TaskResult task_result;
    double kernel_ms;
    double total_ms;
};

class OpenCLExecutor {
private:
    cl_platform_id platform_ = nullptr;
    cl_device_id device_ = nullptr;
    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;
    cl_mem output_ = nullptr;

    std::string device_name_;
    cl_uint units_ = 0;

    size_t local_size_ = 256;
    size_t group_count_ = 0;
    size_t global_size_ = 0;

    std::vector<cl_ulong> partial_;

    std::mutex mutex_;

    static constexpr const char* source_ = R"CLC(

    __kernel void sum_range(
        const ulong start,
        const ulong end,
        __global ulong* partial,
        __local ulong* scratch
    ) {
        size_t gid = get_global_id(0);
        size_t lid = get_local_id(0);
        size_t stride = get_global_size(0);

        ulong sum = 0;

        for (ulong i = start + gid;
             i <= end;
             i += stride) {
            sum += i;
        }

        scratch[lid] = sum;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (size_t offset = get_local_size(0) / 2;
             offset > 0;
             offset >>= 1) {

            if (lid < offset) {
                scratch[lid] += scratch[lid + offset];
            }

            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (lid == 0) {
            partial[get_group_id(0)] = scratch[0];
        }
    }

    )CLC";

    static void check(
        cl_int error,
        const char* operation
    ) {
        if (error != CL_SUCCESS) {
            throw std::runtime_error(
                std::string(operation) +
                " failed: " +
                std::to_string(error)
            );
        }
    }

    void cleanup() noexcept {
        if (queue_) clFinish(queue_);

        if (output_) clReleaseMemObject(output_);
        if (kernel_) clReleaseKernel(kernel_);
        if (program_) clReleaseProgram(program_);
        if (queue_) clReleaseCommandQueue(queue_);
        if (context_) clReleaseContext(context_);

        output_ = nullptr;
        kernel_ = nullptr;
        program_ = nullptr;
        queue_ = nullptr;
        context_ = nullptr;
    }

    void initialize() {
        cl_int error;

        cl_uint platform_count = 0;

        check(clGetPlatformIDs(
            0, nullptr, &platform_count
        ), "Platform count");

        std::vector<cl_platform_id>
            platforms(platform_count);

        check(clGetPlatformIDs(
            platform_count,
            platforms.data(),
            nullptr
        ), "Platform discovery");

        for (auto platform : platforms) {
            cl_device_id candidate = nullptr;

            if (clGetDeviceIDs(
                platform,
                CL_DEVICE_TYPE_GPU,
                1,
                &candidate,
                nullptr
            ) == CL_SUCCESS) {
                platform_ = platform;
                device_ = candidate;
                break;
            }
        }

        if (!device_) {
            throw std::runtime_error(
                "No OpenCL GPU found"
            );
        }

        char name[256]{};

        check(clGetDeviceInfo(
            device_, CL_DEVICE_NAME,
            sizeof(name), name, nullptr
        ), "Device name");

        device_name_ = name;

        cl_uint& compute_units = units_;

        check(clGetDeviceInfo(
            device_,
            CL_DEVICE_MAX_COMPUTE_UNITS,
            sizeof(compute_units),
            &compute_units,
            nullptr
        ), "Compute units");

        context_ = clCreateContext(
            nullptr, 1, &device_,
            nullptr, nullptr, &error
        );

        check(error, "Context creation");

        queue_ = clCreateCommandQueue(
            context_, device_,
            CL_QUEUE_PROFILING_ENABLE,
            &error
        );

        check(error, "Queue creation");

        const char* source = source_;

        program_ = clCreateProgramWithSource(
            context_, 1, &source,
            nullptr, &error
        );

        check(error, "Program creation");

        error = clBuildProgram(
            program_, 1, &device_,
            nullptr, nullptr, nullptr
        );

        if (error != CL_SUCCESS) {
            size_t size = 0;

            clGetProgramBuildInfo(
                program_, device_,
                CL_PROGRAM_BUILD_LOG,
                0, nullptr, &size
            );

            std::vector<char> log(size + 1, '\0');

            clGetProgramBuildInfo(
                program_, device_,
                CL_PROGRAM_BUILD_LOG,
                size, log.data(), nullptr
            );

            throw std::runtime_error(
                std::string("Kernel build failed:\n") +
                log.data()
            );
        }

        kernel_ = clCreateKernel(
            program_, "sum_range", &error
        );

        check(error, "Kernel creation");

        size_t max_group_size = 0;

        check(clGetKernelWorkGroupInfo(
            kernel_, device_,
            CL_KERNEL_WORK_GROUP_SIZE,
            sizeof(max_group_size),
            &max_group_size,
            nullptr
        ), "Kernel work-group limit");

        while (local_size_ > max_group_size) {
            local_size_ /= 2;
        }

        if (local_size_ == 0 || compute_units == 0) {
            throw std::runtime_error(
                "Invalid GPU configuration"
            );
        }

        group_count_ = compute_units * 4;
        global_size_ = group_count_ * local_size_;

        partial_.resize(group_count_);

        output_ = clCreateBuffer(
            context_,
            CL_MEM_WRITE_ONLY,
            group_count_ * sizeof(cl_ulong),
            nullptr,
            &error
        );

        check(error, "Output allocation");

        check(clSetKernelArg(
            kernel_, 2,
            sizeof(output_), &output_
        ), "Output argument");

        check(clSetKernelArg(
            kernel_, 3,
            local_size_ * sizeof(cl_ulong),
            nullptr
        ), "Local memory argument");
    }

public:
    OpenCLExecutor() {
        try {
            initialize();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~OpenCLExecutor() {
        cleanup();
    }

    OpenCLExecutor(const OpenCLExecutor&) = delete;

    OpenCLExecutor& operator=(
        const OpenCLExecutor&
    ) = delete;

    uint32_t compute_units() const { return units_; }
    uint64_t memory_bytes() const {
        cl_ulong bytes = 0;
        check(clGetDeviceInfo(device_, CL_DEVICE_GLOBAL_MEM_SIZE,
                              sizeof(bytes), &bytes, nullptr), "GPU memory");
        return bytes;
    }

    const std::string& device_name() const {
        return device_name_;
    }

    size_t local_size() const {
        return local_size_;
    }

    size_t group_count() const {
        return group_count_;
    }

    OpenCLExecutionResult execute(const Task& task) {
        if (task.type != TaskType::SUM_RANGE ||
            task.start > task.end ||
            task.end > 1000000000ULL) {
            throw std::runtime_error(
                "Invalid OpenCL task"
            );
        }

        using Clock = std::chrono::steady_clock;

        auto start_time = Clock::now();

        std::lock_guard<std::mutex> lock(mutex_);

        cl_ulong start = task.start;
        cl_ulong end = task.end;

        check(clSetKernelArg(
            kernel_, 0, sizeof(start), &start
        ), "Start argument");

        check(clSetKernelArg(
            kernel_, 1, sizeof(end), &end
        ), "End argument");

        struct EventGuard {
            cl_event event = nullptr;

            ~EventGuard() {
                if (event) clReleaseEvent(event);
            }
        } guard;

        check(clEnqueueNDRangeKernel(
            queue_, kernel_, 1, nullptr,
            &global_size_, &local_size_,
            0, nullptr, &guard.event
        ), "Kernel execution");

        check(clEnqueueReadBuffer(
            queue_, output_, CL_TRUE, 0,
            partial_.size() * sizeof(cl_ulong),
            partial_.data(),
            0, nullptr, nullptr
        ), "Result readback");

        std::uint64_t result = 0;

        for (auto value : partial_) {
            result += value;
        }

        cl_ulong kernel_start = 0;
        cl_ulong kernel_end = 0;

        check(clGetEventProfilingInfo(
            guard.event,
            CL_PROFILING_COMMAND_START,
            sizeof(kernel_start),
            &kernel_start,
            nullptr
        ), "Profiling start");

        check(clGetEventProfilingInfo(
            guard.event,
            CL_PROFILING_COMMAND_END,
            sizeof(kernel_end),
            &kernel_end,
            nullptr
        ), "Profiling end");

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
            (kernel_end - kernel_start) / 1e6,
            elapsed_ns / 1e6
        };
    }
};
