#include "opencl_executor.hpp"
#include "contention_benchmark.hpp"

#include <iostream>
#include <exception>

int main() {
    try {
        ThreadPool pool(12);
        OpenCLExecutor gpu;

        std::cout
            << "CPU threads: " << pool.size()
            << "\nGPU: " << gpu.device_name()
            << '\n';

        run_contention_benchmark(
            pool,
            gpu,
            "remote-node",
            "benchmarks/remote-node_contention.csv"
        );

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
