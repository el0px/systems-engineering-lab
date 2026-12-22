#include "benchmark_inputs.hpp"

#include "device_performance_model.hpp"

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_synthetic_model() {
    const std::vector<PerformancePoint> points = {
        {1000000, 0.5},
        {2000000, 0.7},
        {3000000, 0.9}
    };

    DevicePerformanceModel model(
        "Synthetic",
        "CPU",
        points
    );

    require(
        std::abs(
            model.linear_model().slope - 0.2
        ) < 1e-9,
        "Incorrect linear slope"
    );

    require(
        std::abs(
            model.linear_model().intercept - 0.3
        ) < 1e-9,
        "Incorrect linear intercept"
    );

    require(
        std::abs(
            model.predict_linear(1500000) - 0.6
        ) < 1e-9,
        "Incorrect linear prediction"
    );

    require(
        std::abs(
            model.predict_piecewise(1500000) - 0.6
        ) < 1e-9,
        "Incorrect interpolation"
    );

    require(
        model.predict_linear(0) == 0.0 &&
        model.predict_piecewise(0) == 0.0,
        "Incorrect zero-workload behavior"
    );

    require(
        model.predict_piecewise(1000) == 0.5,
        "Incorrect lower boundary behavior"
    );

    bool rejected = false;

    try {
        model.predict_piecewise(4000000);
    } catch (const std::runtime_error&) {
        rejected = true;
    }

    require(
        rejected,
        "Out-of-range prediction accepted"
    );

    std::cout
        << "Synthetic model tests passed\n";
}

int main() {
    try {
        test_synthetic_model();

        const auto files = benchmark_inputs();

        const std::vector<std::uint64_t> workloads = {
            1000,
            2500000,
            25000000,
            75000000,
            375000000,
            750000000,
            1000000000
        };

        std::cout << std::fixed
                  << std::setprecision(6);

        size_t models_tested = 0;

        for (const auto& file : files) {
            auto dataset =
                load_benchmark_dataset(file);

            for (auto metric : {
                TimingMetric::MEDIAN,
                TimingMetric::P95
            }) {
                DevicePerformanceModel model(
                    dataset,
                    metric
                );

                const auto& linear =
                    model.linear_model();

                std::cout
                    << "\n=== " << model.device()
                    << " ===\n";

                std::cout
                    << "Metric: "
                    << (metric == TimingMetric::MEDIAN
                        ? "MEDIAN" : "P95")
                    << '\n'

                    << "Slope: "
                    << linear.slope << '\n'

                    << "Intercept: "
                    << linear.intercept << '\n'

                    << "R-squared: "
                    << linear.r_squared << '\n'

                    << "Training RMSE: "
                    << linear.rmse << " ms\n";

                // Verify exact reconstruction at
                // measured interpolation points.
                for (const auto& point : model.points()) {
                    require(
                        std::abs(
                            model.predict_piecewise(
                                point.iterations
                            ) - point.execution_ms
                        ) < 1e-9,
                        "Measured point mismatch"
                    );
                }

                std::cout
                    << std::setw(14) << "Iterations"
                    << std::setw(16) << "Linear ms"
                    << std::setw(16) << "Piecewise ms"
                    << '\n';

                for (auto n : workloads) {
                    double piecewise =
                        model.predict_piecewise(n);

                    require(
                        std::isfinite(piecewise) &&
                        piecewise > 0,
                        "Invalid piecewise prediction"
                    );

                    std::cout
                        << std::setw(14) << n;

                    try {
                        double prediction =
                            model.predict_linear(n);

                        std::cout
                            << std::setw(16)
                            << prediction;

                    } catch (const std::runtime_error&) {
                        std::cout
                            << std::setw(16)
                            << "INVALID";
                    }

                    std::cout
                        << std::setw(16)
                        << piecewise
                        << '\n';
                }

                ++models_tested;
            }
        }

        std::cout
            << "\n=== MODEL SUMMARY ===\n"
            << "Devices: " << files.size() << '\n'
            << "Timing profiles: "
            << models_tested << '\n'
            << "Prediction methods: 2\n"
            << "ALL MODEL TESTS PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
