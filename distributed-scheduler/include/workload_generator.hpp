#pragma once

#include <cstdint>
#include <random>
#include <stdexcept>

class WorkloadGenerator {
private:
    uint64_t maximum_iterations;
    bool mixed;

    std::mt19937_64 generator;

public:
    explicit WorkloadGenerator(
        uint64_t iterations,
        bool mixed_workloads = false,
        uint64_t seed = 42
    )
        : maximum_iterations(iterations),
          mixed(mixed_workloads),
          generator(seed) {

        if (iterations == 0 ||
            iterations > 1000000000ULL) {

            throw std::invalid_argument(
                "Invalid workload size"
            );
        }
    }

    uint64_t next() {
        if (!mixed) {
            return maximum_iterations;
        }

        std::uniform_int_distribution<uint64_t>
            distribution(
                1,
                maximum_iterations
            );

        return distribution(generator);
    }
};
