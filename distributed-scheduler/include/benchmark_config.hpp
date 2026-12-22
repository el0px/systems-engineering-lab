#pragma once

#include <array>
#include <cstdint>
#include <cstddef>

namespace benchmark_config {

inline constexpr std::size_t WARMUP_RUNS = 10;
inline constexpr std::size_t MEASURED_RUNS = 100;

inline constexpr std::array<std::uint64_t, 12> WORKLOADS = {
    1000ULL,
    10000ULL,
    100000ULL,
    500000ULL,
    1000000ULL,
    5000000ULL,
    10000000ULL,
    50000000ULL,
    100000000ULL,
    250000000ULL,
    500000000ULL,
    1000000000ULL
};

inline constexpr std::uint64_t expected_sum(
    std::uint64_t n
) {
    return n * (n + 1) / 2;
}

}
