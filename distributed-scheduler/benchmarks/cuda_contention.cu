#include "cuda_executor.cuh"
#include "contention_benchmark.hpp"

#include <iostream>
#include <exception>

int main() {
    try {
        ThreadPool pool(16);
        CUDAExecutor gpu;

        std::cout
            << "CPU threads: " << pool.size()
            << "\nGPU: " << gpu.device_name()
            << '\n';

        run_contention_benchmark(
            pool,
            gpu,
            "local-node",
            "benchmarks/local-node_contention.csv"
        );

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
