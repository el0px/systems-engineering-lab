#pragma once

#include "heterogeneous_protocol.hpp"
#include "heterogeneous_scheduler.hpp"
#include "statistics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// One task as the controller saw it. The wall time includes dispatch and, for
// the remote node, the network round trip.
struct NodeSample {
    std::uint64_t cpu_iterations = 0;
    std::uint64_t gpu_iterations = 0;

    double cpu_ms = 0.0;
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
};

// Learned departure of a device from its calibrated time. The identity until
// online learning changes it.
struct TimingCorrection {
    double intercept_ms = 0.0;
    double slope = 1.0;

    double apply(double ms) const { return intercept_ms + slope * ms; }
};

// Timing of one node, measured through the path that real tasks take.
//
// The GPU kernel does not slow down when the CPU pool is busy, but the host
// thread that collects its result has to wait for a core. Measured GPU
// completion therefore grows with the CPU share's duration:
//
//     node(c, g) = max(cpu(c), gpu(g) + gpu_wait * cpu(c))
//
// `residual_ms` holds wall time minus that estimate for every calibration
// task. It carries dispatch, network and variability together.
struct NodeContentionModel {
    std::optional<DeviceProfile> cpu;
    std::optional<DeviceProfile> gpu;

    double gpu_wait = 0.0;
    std::vector<double> residual_ms;

    // Indexed by [CPU, GPU] and [alone, node's other device also running].
    std::array<std::array<TimingCorrection, 2>, 2> corrections{};

    // Calibrated times, without corrections.
    double cpu_baseline(std::uint64_t iterations) const {
        return iterations ? cpu.value().predict_compute(iterations) : 0.0;
    }

    double gpu_baseline(std::uint64_t cpu_n, std::uint64_t gpu_n) const {
        return gpu_n ? gpu.value().predict_compute(gpu_n) +
                       gpu_wait * cpu_baseline(cpu_n)
                     : 0.0;
    }

    double baseline(std::uint64_t cpu_n, std::uint64_t gpu_n) const {
        return std::max(cpu_baseline(cpu_n), gpu_baseline(cpu_n, gpu_n));
    }

    double cpu_time(std::uint64_t cpu_n, std::uint64_t gpu_n = 0) const {
        return cpu_n ? corrections[0][gpu_n > 0].apply(cpu_baseline(cpu_n))
                     : 0.0;
    }

    double gpu_time(std::uint64_t cpu_n, std::uint64_t gpu_n) const {
        return gpu_n ? corrections[1][cpu_n > 0].apply(
                           gpu_baseline(cpu_n, gpu_n))
                     : 0.0;
    }

    double predict(std::uint64_t cpu_n, std::uint64_t gpu_n) const {
        return std::max(cpu_time(cpu_n, gpu_n), gpu_time(cpu_n, gpu_n));
    }
};

inline NodeContentionModel fit_node_contention(
    const std::vector<NodeSample>& samples,
    const std::string& cpu_name,
    const std::string& gpu_name,
    ComputeBackend gpu_backend,
    bool remote
) {
    std::map<std::uint64_t, std::vector<double>> cpu_times;
    std::map<std::uint64_t, std::vector<double>> gpu_times;

    for (const auto& sample : samples) {
        if (sample.gpu_iterations == 0) {
            cpu_times[sample.cpu_iterations].push_back(sample.cpu_ms);
        } else if (sample.cpu_iterations == 0) {
            gpu_times[sample.gpu_iterations].push_back(sample.gpu_ms);
        }
    }

    auto profile = [&](const auto& times, const std::string& name,
                       ComputeBackend backend) {
        std::vector<PerformancePoint> points;

        for (const auto& [iterations, values] : times) {
            points.push_back(
                {iterations, calculate_statistics(values).median});
        }

        return DeviceProfile(
            DevicePerformanceModel(name, backend_name(backend), points),
            PredictionModel::PIECEWISE, remote);
    };

    NodeContentionModel model;

    if (!cpu_times.empty()) {
        model.cpu = profile(cpu_times, cpu_name, ComputeBackend::CPU);
    }
    if (!gpu_times.empty()) {
        model.gpu = profile(gpu_times, gpu_name, gpu_backend);
    }

    std::vector<double> waits;

    for (const auto& sample : samples) {
        if (sample.cpu_iterations && sample.gpu_iterations) {
            waits.push_back(
                (sample.gpu_ms - model.gpu_time(0, sample.gpu_iterations)) /
                sample.cpu_ms);
        }
    }

    if (!waits.empty()) {
        model.gpu_wait = std::max(0.0, calculate_statistics(waits).median);
    }

    for (const auto& sample : samples) {
        model.residual_ms.push_back(
            sample.wall_ms - model.predict(sample.cpu_iterations,
                                           sample.gpu_iterations));
    }

    if (model.residual_ms.empty() || !std::isfinite(model.gpu_wait)) {
        throw std::runtime_error("Contention calibration failed");
    }

    return model;
}

// Runs a fixed set of tasks on one node. `execute` takes a CPU and a GPU
// share. Configurations are interleaved so drift affects all of them alike.
inline std::vector<NodeSample> sample_node(
    bool has_cpu,
    bool has_gpu,
    const std::function<NodeSample(std::uint64_t, std::uint64_t)>& execute
) {
    constexpr std::uint64_t M = 1000000;
    constexpr int warmups = 2;
    constexpr int measurements = 10;

    std::vector<std::pair<std::uint64_t, std::uint64_t>> shares;

    for (auto n : {1 * M, 10 * M, 50 * M, 100 * M,
                   200 * M, 500 * M, 1000 * M}) {
        if (has_cpu) shares.push_back({n, 0});
        if (has_gpu) shares.push_back({0, n});
    }

    if (has_cpu && has_gpu) {
        for (auto cpu : {25 * M, 100 * M, 200 * M}) {
            for (auto gpu : {200 * M, 600 * M}) {
                shares.push_back({cpu, gpu});
            }
        }
    }

    std::vector<NodeSample> samples;

    for (int run = 0; run < warmups + measurements; ++run) {
        for (const auto& [cpu, gpu] : shares) {
            auto sample = execute(cpu, gpu);

            if (run >= warmups) {
                samples.push_back(sample);
            }
        }
    }

    return samples;
}

// Chooses the split with the lowest expected completion time, or the lowest
// P95 with TimingMetric::P95. The result only names devices that are
// available, and `devices` keeps its order in the allocations.
inline HeterogeneousDecision schedule_contention_aware(
    std::uint64_t iterations,
    const std::vector<DeviceProfile>& devices,
    const NodeContentionModel& local,
    const NodeContentionModel* remote,
    TimingMetric metric = TimingMetric::MEDIAN,
    double minimum_gain = 0.05
) {
    if (iterations == 0 || iterations > 1000000000ULL ||
        !std::isfinite(minimum_gain) ||
        minimum_gain < 0 || minimum_gain >= 1) {
        throw std::runtime_error("Invalid scheduling request");
    }

    // Allocation index of each usable device: [node][0 = CPU, 1 = GPU].
    std::optional<std::size_t> slot[2][2];
    const NodeContentionModel* nodes[2] = {&local, remote};

    for (std::size_t i = 0; i < devices.size(); ++i) {
        const int node = devices[i].remote();
        const int gpu = devices[i].backend() != "CPU";

        if (devices[i].available() && nodes[node] &&
            (gpu ? nodes[node]->gpu : nodes[node]->cpu)) {
            slot[node][gpu] = i;
        }
    }

    struct Split {
        std::uint64_t cpu = 0;
        std::uint64_t gpu = 0;
        double ms = std::numeric_limits<double>::infinity();
    };

    // Best way for one node to run n iterations, ignoring its residual. The
    // cost is not unimodal in the CPU share, so candidates are enumerated.
    auto split_node = [&](int node, std::uint64_t n, unsigned steps) {
        Split best;

        if (n == 0) {
            best.ms = 0.0;
            return best;
        }

        for (unsigned step = 0; step <= steps; ++step) {
            const auto cpu = n * step / steps;
            const auto gpu = n - cpu;

            if ((cpu && !slot[node][0]) || (gpu && !slot[node][1])) {
                continue;
            }

            const double ms = nodes[node]->predict(cpu, gpu);

            if (ms < best.ms) {
                best = {cpu, gpu, ms};
            }
        }

        return best;
    };

    std::vector<double> totals;

    // Expected or P95 time over the residuals seen during calibration.
    auto cost = [&](double local_ms, double remote_ms) {
        const auto& a = local.residual_ms;

        // Idle nodes add no residual.
        const std::size_t count = remote_ms > 0.0
            ? remote->residual_ms.size() : a.size();

        totals.clear();
        double sum = 0.0;

        for (std::size_t k = 0; k < count; ++k) {
            const double total = std::max(
                local_ms > 0.0 ? local_ms + a[k % a.size()] : 0.0,
                remote_ms > 0.0 ? remote_ms + remote->residual_ms[k] : 0.0);
            sum += total;
            totals.push_back(total);
        }

        if (metric == TimingMetric::MEDIAN) {
            return sum / count;
        }

        const auto nth = totals.begin() + (count * 95 / 100);
        std::nth_element(totals.begin(), nth, totals.end());
        return *nth;
    };

    struct Candidate {
        Split local;
        Split remote;
        double cost_ms = std::numeric_limits<double>::infinity();
    };

    auto evaluate = [&](std::uint64_t remote_n, unsigned steps) {
        Candidate candidate{split_node(0, iterations - remote_n, steps),
                            split_node(1, remote_n, steps)};

        if (std::isfinite(candidate.local.ms) &&
            std::isfinite(candidate.remote.ms)) {
            candidate.cost_ms =
                cost(candidate.local.ms, candidate.remote.ms);
        }

        return candidate;
    };

    // Whole workload on one device.
    Candidate single;

    for (int node : {0, 1}) {
        for (int gpu : {0, 1}) {
            if (!slot[node][gpu]) {
                continue;
            }

            Split all{gpu ? 0 : iterations, gpu ? iterations : 0, 0.0};
            all.ms = nodes[node]->predict(all.cpu, all.gpu);

            Candidate candidate;
            (node ? candidate.remote : candidate.local) = all;
            (node ? candidate.local : candidate.remote) = {0, 0, 0.0};
            candidate.cost_ms =
                cost(candidate.local.ms, candidate.remote.ms);

            if (candidate.cost_ms < single.cost_ms) {
                single = candidate;
            }
        }
    }

    if (!std::isfinite(single.cost_ms)) {
        throw std::runtime_error("Insufficient available device capacity");
    }

    Candidate best = single;
    std::uint64_t best_remote = 0;

    auto consider = [&](std::uint64_t remote_n, unsigned steps) {
        auto candidate = evaluate(remote_n, steps);

        if (candidate.cost_ms < best.cost_ms) {
            best = candidate;
            best_remote = remote_n;
        }
    };

    consider(0, 64);

    // Reaching the remote node costs at least its smallest residual, so a
    // fast local result ends the search here.
    const bool remote_usable =
        (slot[1][0] || slot[1][1]) &&
        best.cost_ms > *std::min_element(
            remote->residual_ms.begin(), remote->residual_ms.end());

    if (remote_usable) {
        constexpr unsigned coarse = 32;
        constexpr int fine = 8;

        for (unsigned step = 1; step <= coarse; ++step) {
            consider(iterations * step / coarse, 16);
        }

        const auto center = best_remote;

        for (int step = -fine + 1; step < fine; ++step) {
            const auto shift = static_cast<std::int64_t>(
                iterations / (coarse * fine)) * step;
            const auto remote_n =
                static_cast<std::int64_t>(center) + shift;

            if (remote_n > 0 &&
                remote_n <= static_cast<std::int64_t>(iterations)) {
                consider(static_cast<std::uint64_t>(remote_n), 32);
            }
        }
    }

    if (best.cost_ms > single.cost_ms * (1.0 - minimum_gain)) {
        best = single;
    }

    HeterogeneousDecision decision;

    decision.total_iterations = iterations;
    decision.predicted_makespan_ms = best.cost_ms;
    decision.best_single_device_ms = single.cost_ms;
    decision.predicted_speedup = single.cost_ms / best.cost_ms;

    for (const auto& device : devices) {
        decision.allocations.push_back({device.device(), 0, 0.0, 0.0});
    }

    for (int node : {0, 1}) {
        const auto& split = node ? best.remote : best.local;

        for (int gpu : {0, 1}) {
            const auto share = gpu ? split.gpu : split.cpu;

            if (share == 0) {
                continue;
            }

            auto& allocation = decision.allocations[*slot[node][gpu]];

            allocation.iterations = share;
            allocation.compute_ms = gpu
                ? nodes[node]->gpu_time(0, share)
                : nodes[node]->cpu_time(share);
            allocation.completion_ms = gpu
                ? nodes[node]->gpu_time(split.cpu, share)
                : nodes[node]->cpu_time(share, split.gpu);
            ++decision.active_devices;
        }
    }

    return decision;
}
