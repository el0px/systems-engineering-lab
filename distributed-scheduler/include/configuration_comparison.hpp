#pragma once

#include "heterogeneous_runtime.hpp"
#include "runtime_options.hpp"
#include "statistics.hpp"
#include "workload_generator.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

enum DeviceMask : unsigned {
    LOCAL_CPU = 1, LOCAL_GPU = 2, REMOTE_CPU = 4, REMOTE_GPU = 8
};

inline unsigned device_mask(const DeviceProfile& device) {
    const bool gpu = profile_backend(device) != ComputeBackend::CPU;
    return device.remote() ? (gpu ? REMOTE_GPU : REMOTE_CPU)
                           : (gpu ? LOCAL_GPU : LOCAL_CPU);
}

struct ComparedConfiguration {
    const char* name;
    unsigned devices;  // Zero leaves the choice to the scheduler.
};

// The four single devices come first; the summary relies on it.
inline const std::vector<ComparedConfiguration>& compared_configurations() {
    static const std::vector<ComparedConfiguration> all = {
        {"local_cpu", LOCAL_CPU},
        {"remote_cpu", REMOTE_CPU},
        {"local_cuda", LOCAL_GPU},
        {"remote_opencl", REMOTE_GPU},
        {"local_cpu_cuda", LOCAL_CPU | LOCAL_GPU},
        {"remote_cpu_opencl", REMOTE_CPU | REMOTE_GPU},
        {"distributed_cpu", LOCAL_CPU | REMOTE_CPU},
        {"distributed_gpu", LOCAL_GPU | REMOTE_GPU},
        {"distributed_all",
         LOCAL_CPU | LOCAL_GPU | REMOTE_CPU | REMOTE_GPU},
        {"adaptive", 0}
    };
    return all;
}

struct FixedDecision {
    HeterogeneousDecision decision;
    // The scheduler would have idled a device, so shares follow throughput.
    bool forced = false;
};

// Splits the workload so that every selected device takes part. The session's
// scheduler decides the shares when its best split already uses all of them.
inline FixedDecision schedule_fixed(
    const HeterogeneousRuntime& runtime,
    std::uint64_t iterations,
    std::vector<DeviceProfile> devices,
    unsigned selected
) {
    std::vector<std::size_t> active;
    unsigned found = 0;

    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto mask = device_mask(devices[i]);

        if ((selected & mask) && devices[i].available()) {
            active.push_back(i);
            found |= mask;
        } else {
            devices[i].set_available(false);
        }
    }

    if (selected == 0 || found != selected || iterations < active.size()) {
        throw std::runtime_error("Configuration cannot run this workload");
    }

    FixedDecision fixed;

    if (active.size() > 1) {
        fixed.decision = runtime.schedule(iterations, devices, 0.0);

        if (std::all_of(active.begin(), active.end(), [&](std::size_t i) {
                return fixed.decision.allocations[i].iterations > 0;
            })) {
            return fixed;
        }

        fixed.forced = true;
    }

    std::vector<double> throughput;

    for (auto i : active) {
        throughput.push_back(1.0 / devices[i].predict_compute(iterations));
    }

    const double total = std::accumulate(
        throughput.begin(), throughput.end(), 0.0);
    const auto fastest = static_cast<std::size_t>(
        std::max_element(throughput.begin(), throughput.end()) -
        throughput.begin());

    auto& decision = fixed.decision;
    decision = {};
    decision.total_iterations = iterations;
    decision.active_devices = active.size();
    decision.allocations.resize(devices.size());

    for (std::size_t i = 0; i < devices.size(); ++i) {
        decision.allocations[i].device = devices[i].device();
    }

    std::uint64_t remaining = iterations;

    auto assign = [&](std::size_t index, std::uint64_t share) {
        auto& allocation = decision.allocations[index];
        allocation.iterations = share;
        allocation.compute_ms = devices[index].predict_compute(share);
        allocation.completion_ms = devices[index].predict_completion(share);
        decision.predicted_makespan_ms = std::max(
            decision.predicted_makespan_ms, allocation.completion_ms);
        remaining -= share;
    };

    for (std::size_t k = 0; k < active.size(); ++k) {
        if (k != fastest) {
            assign(active[k], std::max<std::uint64_t>(1,
                static_cast<std::uint64_t>(
                    iterations * (throughput[k] / total))));
        }
    }

    assign(active[fastest], remaining);
    return fixed;
}

// Runs every configuration on each workload of one sequence. The order is
// reshuffled per workload so that drift and leftovers from the previous
// configuration do not favor any of them.
inline void run_configuration_comparison(
    HeterogeneousRuntime& runtime,
    const ControllerOptions& options,
    const std::function<bool()>& attach,
    const std::string& log_file = "benchmarks/comparison_v1.csv"
) {
    auto available = [&] {
        unsigned mask = 0;
        for (const auto& device : runtime.devices()) {
            if (device.available()) mask |= device_mask(device);
        }
        return mask;
    };

    // Devices present at the start must stay present for every workload.
    const unsigned required = available();
    std::vector<ComparedConfiguration> configurations;
    std::ptrdiff_t singles = 0;

    for (const auto& configuration : compared_configurations()) {
        if ((configuration.devices & required) != configuration.devices) {
            std::cout << "Skipping " << configuration.name
                      << ": device unavailable\n";
            continue;
        }

        configurations.push_back(configuration);
        singles += std::has_single_bit(configuration.devices);
    }

    const auto parent = std::filesystem::path(log_file).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);

    const bool write_header = !std::filesystem::exists(log_file) ||
        std::filesystem::file_size(log_file) == 0;

    std::ofstream log(log_file, std::ios::app);
    log << std::fixed << std::setprecision(6);

    if (write_header) {
        log << "session_id,round,position,configuration,iterations,"
               "local_cpu_iterations,local_gpu_iterations,"
               "remote_cpu_iterations,remote_gpu_iterations,forced_split,"
               "predicted_ms,scheduling_us,execution_ms,end_to_end_ms,"
               "local_cpu_ms,local_gpu_ms,local_node_ms,"
               "remote_cpu_ms,remote_gpu_ms,remote_node_ms,"
               "remote_round_trip_ms,recoveries\n";
    }

    const auto session_id =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

    struct Outcome { HeterogeneousMetrics metrics; bool forced; };

    auto run_one = [&](const ComparedConfiguration& configuration,
                       std::uint64_t iterations) {
        if (configuration.devices == 0) {
            return Outcome{runtime.execute(iterations), false};
        }

        bool forced = false;
        auto metrics = runtime.execute(iterations,
            [&](std::uint64_t n, const std::vector<DeviceProfile>& devices) {
                auto fixed = schedule_fixed(
                    runtime, n, devices, configuration.devices);
                forced = fixed.forced;
                return fixed.decision;
            });
        return Outcome{metrics, forced};
    };

    // The scheduling decision plus execution up to the verified sum, including
    // the network, and any model update before the next workload can start.
    auto end_to_end = [](const HeterogeneousMetrics& metrics) {
        return (metrics.scheduling_us + metrics.learning_us) / 1000.0 +
               metrics.total_ms;
    };

    std::vector<std::size_t> order(configurations.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::mt19937_64 shuffler(7);

    std::vector<std::vector<double>> times(configurations.size());
    std::vector<std::uint64_t> fastest(configurations.size());
    std::vector<std::uint64_t> forced_splits(configurations.size());
    std::uint64_t discarded = 0;

    constexpr std::uint64_t warmup_rounds = 10;
    WorkloadGenerator warmup(options.iterations, options.mixed, 1);
    WorkloadGenerator generator(options.iterations, options.mixed, 42);

    for (std::uint64_t round = 1;
         round <= warmup_rounds + options.runs; ++round) {

        for (int attempt = 0; (available() & required) != required; ++attempt) {
            if (attempt == 5) {
                throw std::runtime_error(
                    "A compared device was lost");
            }
            if (attempt > 0) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
            attach();
        }

        const bool measured = round > warmup_rounds;
        // Every configuration needs at least one iteration per device.
        const auto iterations = std::max<std::uint64_t>(
            4, measured ? generator.next() : warmup.next());

        std::shuffle(order.begin(), order.end(), shuffler);
        std::vector<double> round_times(configurations.size());
        std::vector<bool> round_forced(configurations.size());
        bool complete = true;

        for (std::size_t position = 0; position < order.size(); ++position) {
            const auto index = order[position];
            const auto outcome = run_one(configurations[index], iterations);
            const auto& metrics = outcome.metrics;

            round_times[index] = end_to_end(metrics);
            round_forced[index] = outcome.forced;

            if (measured) {
                const auto& local = metrics.local;
                const auto& remote = metrics.remote;

                log << session_id << ',' << round - warmup_rounds << ','
                    << position << ',' << configurations[index].name << ','
                    << iterations << ',' << local.cpu_iterations << ','
                    << local.gpu_iterations << ',' << remote.cpu_iterations
                    << ',' << remote.gpu_iterations << ',' << outcome.forced
                    << ',' << metrics.predicted_ms << ','
                    << metrics.scheduling_us << ',' << metrics.total_ms
                    << ',' << round_times[index] << ',' << local.cpu_ms
                    << ',' << local.gpu_ms << ',' << local.node_ms << ','
                    << remote.cpu_ms << ',' << remote.gpu_ms << ','
                    << remote.node_ms << ',' << remote.round_trip_ms << ','
                    << metrics.recoveries << '\n';
            }

            // After a failure this configuration ran on other devices, and
            // later ones would too. The log keeps the time; the paired
            // summary leaves the round out.
            if (metrics.recoveries > 0) {
                complete = false;
                break;
            }
        }

        if (!measured) continue;

        if (complete) {
            for (std::size_t i = 0; i < times.size(); ++i) {
                times[i].push_back(round_times[i]);
                forced_splits[i] += round_forced[i];
            }
            ++fastest[static_cast<std::size_t>(
                std::min_element(round_times.begin(), round_times.end()) -
                round_times.begin())];
        } else {
            ++discarded;
        }

        const auto done = round - warmup_rounds;
        if (done % 100 == 0 || done == options.runs) {
            log.flush();
            std::cout << '[' << done << '/' << options.runs << "]\n";
        }
    }

    log.flush();
    if (!log) throw std::runtime_error("Comparison log write failed");
    if (times[0].empty()) throw std::runtime_error("No complete rounds");

    std::vector<double> totals;
    for (const auto& samples : times) {
        totals.push_back(std::accumulate(
            samples.begin(), samples.end(), 0.0));
    }

    const auto best_single = static_cast<std::size_t>(
        std::min_element(totals.begin(), totals.begin() + singles) -
        totals.begin());

    std::cout << "\n--- Configuration Comparison ---\n"
              << "Complete rounds: " << times[0].size()
              << ", discarded after a failure: " << discarded
              << "\nFastest single device: "
              << configurations[best_single].name
              << "\nEnd-to-end milliseconds. Speedup is total time of the "
                 "fastest single device divided by total time.\n\n"
              << std::left << std::setw(19) << "configuration" << std::right
              << std::setw(10) << "mean" << std::setw(10) << "median"
              << std::setw(10) << "p95" << std::setw(10) << "max"
              << std::setw(10) << "speedup" << std::setw(9) << "fastest"
              << std::setw(8) << "forced" << '\n'
              << std::fixed << std::setprecision(3);

    for (std::size_t i = 0; i < times.size(); ++i) {
        const auto timing = calculate_statistics(times[i]);
        std::cout << std::left << std::setw(19) << configurations[i].name
                  << std::right << std::setw(10) << timing.mean
                  << std::setw(10) << timing.median
                  << std::setw(10) << timing.p95
                  << std::setw(10) << timing.maximum
                  << std::setw(10) << totals[best_single] / totals[i]
                  << std::setw(9) << fastest[i]
                  << std::setw(8) << forced_splits[i] << '\n';
    }

    std::cout << "\nComparison log: " << log_file << '\n';
}
