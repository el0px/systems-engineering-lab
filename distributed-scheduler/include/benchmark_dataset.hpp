#pragma once

#include "benchmark_config.hpp"
#include "statistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct BenchmarkSample {
    std::uint64_t iterations;
    std::uint64_t run;

    std::optional<double> kernel_ms;

    double total_ms;
};

struct WorkloadProfile {
    std::uint64_t iterations;

    SampleStatistics total;
    std::optional<SampleStatistics> kernel;
};

struct DeviceDataset {
    std::string device;
    std::string backend;

    std::vector<BenchmarkSample> samples;
    std::vector<WorkloadProfile> profiles;
};

namespace dataset_detail {

inline std::vector<std::string> split_csv(
    const std::string& line
) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;

    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }

    if (!line.empty() && line.back() == ',') {
        fields.emplace_back();
    }

    return fields;
}

inline std::uint64_t parse_integer(
    const std::string& value
) {
    if (value.empty() ||
        value.find_first_not_of("0123456789")
            != std::string::npos) {
        throw std::runtime_error(
            "Invalid integer: " + value
        );
    }

    return std::stoull(value);
}

inline double parse_time(
    const std::string& value,
    bool allow_zero = false
) {
    size_t consumed = 0;

    double result = std::stod(value, &consumed);

    if (consumed != value.size() ||
        !std::isfinite(result) ||
        result < 0 ||
        (!allow_zero && result == 0)) {
        throw std::runtime_error(
            "Invalid execution time: " + value
        );
    }

    return result;
}

}

inline DeviceDataset load_benchmark_dataset(
    const std::string& filename
) {
    std::ifstream input(filename);

    if (!input) {
        throw std::runtime_error(
            "Cannot open dataset: " + filename
        );
    }

    DeviceDataset dataset;

    std::string line;

    if (!std::getline(input, line)) {
        throw std::runtime_error("Empty dataset");
    }

    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }

    const std::string expected_header =
        "device,backend,iterations,run,"
        "kernel_ms,total_ms,correct";

    if (line != expected_header) {
        throw std::runtime_error(
            "Invalid dataset header"
        );
    }

    std::map<
        std::uint64_t,
        std::vector<BenchmarkSample>
    > grouped;

    std::map<
        std::uint64_t,
        std::set<std::uint64_t>
    > run_ids;

    size_t line_number = 1;

    while (std::getline(input, line)) {
        ++line_number;

        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        try {
            auto fields =
                dataset_detail::split_csv(line);

            if (fields.size() != 7) {
                throw std::runtime_error(
                    "Invalid column count"
                );
            }

            if (fields[0].empty()) {
                throw std::runtime_error(
                    "Missing device identifier"
                );
            }

            if (dataset.samples.empty()) {
                dataset.device = fields[0];
                dataset.backend = fields[1];
            }

            if (fields[0] != dataset.device ||
                fields[1] != dataset.backend) {
                throw std::runtime_error(
                    "Inconsistent device or backend"
                );
            }

            if (dataset.backend != "CPU" &&
                dataset.backend != "CUDA" &&
                dataset.backend != "OpenCL") {
                throw std::runtime_error(
                    "Unsupported backend"
                );
            }

            BenchmarkSample sample{};

            sample.iterations =
                dataset_detail::parse_integer(
                    fields[2]
                );

            sample.run =
                dataset_detail::parse_integer(
                    fields[3]
                );

            const auto& workloads =
                benchmark_config::WORKLOADS;

            if (std::find(
                    workloads.begin(),
                    workloads.end(),
                    sample.iterations
                ) == workloads.end()) {
                throw std::runtime_error(
                    "Unexpected workload size"
                );
            }

            if (!run_ids[sample.iterations]
                    .insert(sample.run).second) {
                throw std::runtime_error(
                    "Duplicate run ID"
                );
            }

            if (!fields[4].empty()) {
                sample.kernel_ms =
                    dataset_detail::parse_time(
                        fields[4], true
                    );
            }

            sample.total_ms =
                dataset_detail::parse_time(
                    fields[5]
                );

            if (dataset.backend == "CPU" &&
                sample.kernel_ms.has_value()) {
                throw std::runtime_error(
                    "Unexpected CPU kernel timing"
                );
            }

            if (dataset.backend != "CPU" &&
                !sample.kernel_ms.has_value()) {
                throw std::runtime_error(
                    "Missing GPU kernel timing"
                );
            }

            if (fields[6] != "1" &&
                fields[6] != "true" &&
                fields[6] != "YES") {
                throw std::runtime_error(
                    "Incorrect benchmark result"
                );
            }

            dataset.samples.push_back(sample);

            grouped[sample.iterations]
                .push_back(sample);

        } catch (const std::exception& e) {
            throw std::runtime_error(
                filename + ":" +
                std::to_string(line_number) +
                ": " + e.what()
            );
        }
    }

    if (input.bad()) {
        throw std::runtime_error(
            "Dataset read failure"
        );
    }

    if (grouped.size() !=
        benchmark_config::WORKLOADS.size()) {
        throw std::runtime_error(
            "Missing workload profiles"
        );
    }

    for (const auto& [iterations, samples] : grouped) {
        if (samples.size() !=
            benchmark_config::MEASURED_RUNS) {
            throw std::runtime_error(
                "Unexpected sample count"
            );
        }

        std::vector<double> total_times;
        std::vector<double> kernel_times;

        for (const auto& sample : samples) {
            total_times.push_back(sample.total_ms);

            if (sample.kernel_ms.has_value()) {
                kernel_times.push_back(
                    *sample.kernel_ms
                );
            }
        }

        WorkloadProfile profile{
            iterations,
            calculate_statistics(total_times),
            std::nullopt
        };

        if (!kernel_times.empty()) {
            profile.kernel =
                calculate_statistics(kernel_times);
        }

        dataset.profiles.push_back(profile);
    }

    return dataset;
}
