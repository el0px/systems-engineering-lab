#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

using u64 = unsigned long long;

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(error)
        );
    }
}

__global__ void sum_range(u64 n, u64* partial) {
    extern __shared__ u64 scratch[];

    unsigned int lid = threadIdx.x;

    u64 gid =
        static_cast<u64>(blockIdx.x) * blockDim.x
        + threadIdx.x;

    u64 stride =
        static_cast<u64>(gridDim.x) * blockDim.x;

    u64 sum = 0;

    for (u64 i = gid + 1; i <= n; i += stride) {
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

int main() {
    try {
        cudaDeviceProp properties{};

        check(cudaGetDeviceProperties(&properties, 0),
              "Device discovery");

        check(cudaSetDevice(0), "Device selection");

        std::cout << std::fixed << std::setprecision(6);

        std::cout << "GPU: " << properties.name << '\n';

        std::cout << "Compute capability: "
                  << properties.major << "."
                  << properties.minor << '\n';

        std::cout << "Streaming multiprocessors: "
                  << properties.multiProcessorCount << '\n';

        constexpr int threads = 256;

        const int blocks =
            properties.multiProcessorCount * 4;

        const int total_threads = blocks * threads;

        const size_t shared_bytes =
            threads * sizeof(u64);

        const size_t output_bytes =
            blocks * sizeof(u64);

        std::cout << "Threads per block: "
                  << threads << '\n';

        std::cout << "Blocks: " << blocks << '\n';

        std::cout << "Total threads: "
                  << total_threads << '\n';

        u64* device_partial = nullptr;

        check(cudaMalloc(
            reinterpret_cast<void**>(&device_partial),
            output_bytes
        ), "Device allocation");

        std::vector<u64> partial(blocks);

        cudaEvent_t kernel_start;
        cudaEvent_t kernel_end;

        check(cudaEventCreate(&kernel_start),
              "Start event creation");

        check(cudaEventCreate(&kernel_end),
              "End event creation");

        const std::vector<u64> workloads = {
            1,
            1000,
            1000000,
            10000000,
            100000000,
            1000000000
        };

        for (u64 n : workloads) {
            auto start =
                std::chrono::steady_clock::now();

            check(cudaEventRecord(kernel_start),
                  "Start event");

            sum_range<<<blocks, threads, shared_bytes>>>(
                n, device_partial
            );

            check(cudaGetLastError(),
                  "Kernel launch");

            check(cudaEventRecord(kernel_end),
                  "End event");

            check(cudaMemcpy(
                partial.data(),
                device_partial,
                output_bytes,
                cudaMemcpyDeviceToHost
            ), "Result readback");

            u64 result = 0;

            for (u64 value : partial) {
                result += value;
            }

            auto end =
                std::chrono::steady_clock::now();

            check(cudaEventSynchronize(kernel_end),
                  "Kernel synchronization");

            float kernel_ms = 0;

            check(cudaEventElapsedTime(
                &kernel_ms,
                kernel_start,
                kernel_end
            ), "Kernel profiling");

            double total_ms =
                std::chrono::duration<double, std::milli>(
                    end - start
                ).count();

            u64 expected = n * (n + 1) / 2;

            std::cout << "\nIterations: " << n
                      << "\nResult: " << result
                      << "\nExpected: " << expected
                      << "\nKernel time: " << kernel_ms << " ms"
                      << "\nTotal time: " << total_ms << " ms"
                      << "\nCorrect: "
                      << (result == expected ? "YES" : "NO")
                      << '\n';

            if (result != expected) {
                throw std::runtime_error(
                    "Incorrect GPU result"
                );
            }
        }

        check(cudaEventDestroy(kernel_start),
              "Start event cleanup");

        check(cudaEventDestroy(kernel_end),
              "End event cleanup");

        check(cudaFree(device_partial),
              "Device memory cleanup");

        std::cout << "\nALL CUDA TESTS PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
