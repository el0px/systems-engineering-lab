#include "benchmark_inputs.hpp"

#include "heterogeneous_scheduler.hpp"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <string>

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_synthetic_scheduler() {
    std::vector<PerformancePoint> points = {
        {1000000, 1.0},
        {5000000, 5.0},
        {10000000, 10.0},
        {20000000, 20.0}
    };

    std::vector<DeviceProfile> devices;

    for (int i = 0; i < 2; ++i) {
        devices.emplace_back(
            DevicePerformanceModel(
                "Synthetic_" + std::to_string(i),
                "CPU",
                points
            ),
            PredictionModel::LINEAR,
            false
        );
    }

    auto decision = schedule_heterogeneous(
        10000000,
        devices
    );

    require(
        decision.active_devices == 2,
        "Expected two active devices"
    );

    require(
        decision.allocations[0].iterations +
        decision.allocations[1].iterations ==
        10000000,
        "Workload conservation failed"
    );

    require(
        std::abs(
            decision.predicted_makespan_ms - 5.0
        ) < 0.00001,
        "Incorrect synthetic makespan"
    );

    devices[1].set_communication_ms(20.0);

    decision = schedule_heterogeneous(
        10000000,
        devices
    );

    require(
        decision.active_devices == 1 &&
        decision.allocations[0].iterations ==
        10000000,
        "Communication cost not respected"
    );

    devices[0].set_available(false);

    decision = schedule_heterogeneous(
        10000000,
        devices
    );

    require(
        decision.allocations[0].iterations == 0 &&
        decision.allocations[1].iterations ==
        10000000,
        "Unavailable device selected"
    );

    devices[1].set_available(false);

    bool rejected = false;

    try {
        schedule_heterogeneous(10000000, devices);
    } catch (const std::runtime_error&) {
        rejected = true;
    }

    require(
        rejected,
        "Unavailable cluster accepted"
    );

    std::cout
        << "Synthetic scheduler tests passed\n";
}

void print_decision(
    const HeterogeneousDecision& decision
) {
    std::cout
        << "\nWorkload: "
        << decision.total_iterations << '\n';

    for (const auto& allocation :
         decision.allocations) {

        if (allocation.iterations == 0) {
            continue;
        }

        double percentage =
            static_cast<double>(
                allocation.iterations
            ) /
            decision.total_iterations * 100.0;

        std::cout
            << "  " << allocation.device
            << ": " << allocation.iterations
            << " (" << percentage << "%)"
            << " | Compute: "
            << allocation.compute_ms << " ms"
            << " | Completion: "
            << allocation.completion_ms << " ms\n";
    }

    std::cout
        << "Active devices: "
        << decision.active_devices << '\n'

        << "Predicted makespan: "
        << decision.predicted_makespan_ms
        << " ms\n"

        << "Best single device: "
        << decision.best_single_device_ms
        << " ms\n"

        << "Predicted speedup: "
        << decision.predicted_speedup
        << "x\n";
}

int main() {
    try {
        test_synthetic_scheduler();

        const auto files = benchmark_inputs();

        std::vector<DeviceProfile> devices;

        for (std::size_t i = 0; i < files.size(); ++i) {
            const auto& file = files[i];
            auto dataset =
                load_benchmark_dataset(file);

            DevicePerformanceModel model(
                dataset,
                TimingMetric::MEDIAN
            );

            auto validation =
                validate_device_model(model);

            const bool remote = i == 1 || i == 2;

            devices.emplace_back(
                std::move(model),
                validation.selected_model,
                remote
            );
        }

        const std::vector<std::uint64_t> workloads = {
            1000,
            1000000,
            10000000,
            100000000,
            500000000,
            1000000000
        };

        std::cout << std::fixed
                  << std::setprecision(6);

        size_t decisions = 0;
        double inference_us = 0.0;

        for (double latency : {0.0, 1.0, 4.0, 10.0}) {
            for (auto& device : devices) {
                device.set_communication_ms(
                    device.remote() ? latency : 0.0
                );
            }

            std::cout
                << "\n=== REMOTE OVERHEAD: "
                << latency << " ms ===\n";

            for (auto n : workloads) {
                auto start =
                    std::chrono::steady_clock::now();

                auto decision =
                    schedule_heterogeneous(
                        n, devices
                    );

                auto end =
                    std::chrono::steady_clock::now();

                inference_us +=
                    std::chrono::duration<
                        double, std::micro
                    >(end - start).count();

                std::uint64_t sum = 0;

                for (const auto& allocation :
                     decision.allocations) {
                    sum += allocation.iterations;
                }

                require(
                    sum == n,
                    "Real workload conservation failed"
                );

                require(
                    decision.predicted_speedup >=
                    1.0 - 1e-9,
                    "Selected slower predicted schedule"
                );

                print_decision(decision);

                ++decisions;
            }
        }

        std::cout
            << "\n=== RTX 5070 UNAVAILABLE ===\n";

        for (auto& device : devices) {
            if (device.backend() == "CUDA") {
                device.set_available(false);
            }

            device.set_communication_ms(
                device.remote() ? 4.0 : 0.0
            );
        }

        auto fallback =
            schedule_heterogeneous(
                1000000000,
                devices
            );

        print_decision(fallback);

        for (size_t i = 0; i < devices.size(); ++i) {
            if (!devices[i].available()) {
                require(
                    fallback.allocations[i]
                        .iterations == 0,
                    "Unavailable GPU selected"
                );
            }
        }

        std::cout
            << "\n=== SCHEDULER SUMMARY ===\n"
            << "Benchmark decisions: "
            << decisions << '\n'
            << "Average inference: "
            << inference_us / decisions
            << " us\n"
            << "ALL SCHEDULER TESTS PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr
            << "Error: " << e.what() << '\n';

        return 1;
    }
}
