// Synthetic timings only. Checks fitting and scheduling, not real speed.
#include "contention_model.hpp"

#include <iostream>

using B = ComputeBackend;
constexpr std::uint64_t M = 1000000;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Node {
    double cpu_rate, gpu_rate, wait, overhead;  // ms per million, share, ms

    NodeSample run(std::uint64_t c, std::uint64_t g) const {
        const double cpu = c ? 0.05 + cpu_rate * c / 1e6 : 0.0;
        const double gpu = g ? 0.1 + gpu_rate * g / 1e6 + wait * cpu : 0.0;
        return {c, g, cpu, gpu, std::max(cpu, gpu) + overhead};
    }

    NodeContentionModel fit(B gpu, bool remote) const {
        return fit_node_contention(
            sample_node(true, gpu != B::CPU,
                [&](auto c, auto g) { return run(c, g); }),
            "cpu", "gpu", gpu, remote);
    }
};

std::vector<DeviceProfile> devices() {
    std::vector<DeviceProfile> out;
    auto add = [&](const char* name, B backend, bool remote) {
        out.emplace_back(DevicePerformanceModel(name, backend_name(backend),
            std::vector<PerformancePoint>{{1, 1}, {1000 * M, 2}}),
            PredictionModel::PIECEWISE, remote);
    };
    add("local-cpu", B::CPU, false);
    add("remote-cpu", B::CPU, true);
    add("remote-gpu", B::OPENCL, true);
    add("local-gpu", B::CUDA, false);
    return out;
}

int main() try {
    const Node local_node{0.013, 0.0005, 0.0, 0.05};
    const Node waiting{0.04, 0.007, 0.45, 4.0};
    const Node independent{0.04, 0.007, 0.0, 4.0};

    const auto local = local_node.fit(B::CUDA, false);
    const auto contended = waiting.fit(B::OPENCL, true);
    const auto free_node = independent.fit(B::OPENCL, true);

    require(std::abs(contended.gpu_wait - 0.45) < 1e-6 &&
            free_node.gpu_wait < 1e-9, "Wrong fitted wait");
    // A split that was not part of the calibration.
    require(std::abs(contended.predict(150 * M, 400 * M) + 4.0 -
                     waiting.run(150 * M, 400 * M).wall_ms) < 1e-6,
            "Wrong held-out prediction");

    auto all = devices();
    auto check = [&](const HeterogeneousDecision& d, std::uint64_t n) {
        std::uint64_t sum = 0;
        std::size_t active = 0;
        for (std::size_t i = 0; i < all.size(); ++i) {
            sum += d.allocations[i].iterations;
            active += d.allocations[i].iterations > 0;
            require(all[i].available() || !d.allocations[i].iterations,
                    "Unavailable device selected");
        }
        require(sum == n && active == d.active_devices &&
                d.predicted_speedup >= 1.0, "Invalid decision");
    };

    // A fast local GPU makes the network not worth its cost.
    auto d = schedule_contention_aware(1000 * M, all, local, &contended);
    check(d, 1000 * M);
    require(d.allocations[1].iterations + d.allocations[2].iterations == 0,
            "Remote node used needlessly");

    all[3].set_available(false);

    // The remote CPU delays its GPU by more than it contributes.
    d = schedule_contention_aware(1000 * M, all, local, &contended);
    check(d, 1000 * M);
    require(d.allocations[0].iterations && d.allocations[2].iterations &&
            !d.allocations[1].iterations, "Contention ignored");

    // Without that delay the same CPU is worth using.
    d = schedule_contention_aware(1000 * M, all, local, &free_node);
    check(d, 1000 * M);
    require(d.active_devices == 3, "Expected three devices");

    // P95 scheduling hedges against rare delays. The mean only does so once
    // delays are common enough to outweigh the time saved in normal runs.
    const auto steady =
        schedule_contention_aware(1000 * M, all, local, &contended);
    auto delayed = [&](std::size_t tenths, TimingMetric metric) {
        auto model = contended;
        for (std::size_t i = 0; i < model.residual_ms.size(); ++i)
            if (i % 10 < tenths) model.residual_ms[i] += 4.0;
        d = schedule_contention_aware(1000 * M, all, local, &model, metric);
        check(d, 1000 * M);
        return d.allocations[2].iterations;
    };
    const auto share = steady.allocations[2].iterations;
    require(delayed(2, TimingMetric::P95) < share &&
            delayed(8, TimingMetric::MEDIAN) < share, "Uncertainty ignored");

    for (std::uint64_t n : {1ULL, 2ULL, 31ULL, 33ULL, 999999937ULL})
        check(schedule_contention_aware(n, all, local, &contended), n);

    // Every reachable availability pattern, with and without the worker.
    for (int mask = 0; mask < 16; ++mask) {
        for (int i = 0; i < 4; ++i) all[i].set_available(mask & (1 << i));
        for (const auto* remote : {&contended,
                 static_cast<const NodeContentionModel*>(nullptr)}) {
            const bool possible = remote ? mask != 0 : (mask & 9) != 0;
            bool scheduled = true;
            try { check(schedule_contention_aware(
                      700 * M, all, local, remote), 700 * M); }
            catch (const std::runtime_error&) { scheduled = false; }
            require(scheduled == possible, "Wrong availability handling");
        }
    }

    std::cout << "Contention model checks passed (synthetic timings)\n";
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
