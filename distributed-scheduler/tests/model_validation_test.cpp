#include "benchmark_inputs.hpp"

#include "model_validation.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>

const char* model_name(PredictionModel model) {
    return model == PredictionModel::LINEAR
        ? "LINEAR"
        : "PIECEWISE";
}

void print_metrics(
    const std::string& name,
    const ValidationMetrics& metrics
) {
    std::cout
        << std::left
        << std::setw(12) << name

        << std::right
        << std::setw(12) << metrics.mae
        << std::setw(12) << metrics.rmse
        << std::setw(12) << metrics.mape
        << std::setw(12) << metrics.mean_bias
        << std::setw(12) << metrics.max_absolute_error
        << std::setw(10) << metrics.invalid_predictions
        << '\n';
}

void test_validation_metrics() {
    const std::vector<PredictionObservation>
        observations = {
            {1000, 1.0, 2.0},
            {2000, 2.0, 1.0}
        };

    auto metrics =
        calculate_validation_metrics(observations);

    if (std::abs(metrics.mae - 1.0) > 1e-9 ||
        std::abs(metrics.rmse - 1.0) > 1e-9 ||
        std::abs(metrics.mape - 75.0) > 1e-9 ||
        std::abs(metrics.mean_bias) > 1e-9) {
        throw std::runtime_error(
            "Validation metric calculation failed"
        );
    }

    std::vector<PerformancePoint> points = {
        {1000000, 0.5},
        {2000000, 0.7},
        {3000000, 0.9},
        {4000000, 1.1},
        {5000000, 1.3}
    };

    DevicePerformanceModel model(
        "Synthetic",
        "CPU",
        points
    );

    auto result = validate_device_model(model);

    if (result.linear.mae > 1e-9 ||
        result.piecewise.mae > 1e-9 ||
        result.linear.predictions != 3 ||
        result.piecewise.predictions != 3 ||
        result.linear.invalid_predictions != 0 ||
        result.piecewise.invalid_predictions != 0) {
        throw std::runtime_error(
            "Synthetic cross-validation failed"
        );
    }

    std::cout
        << "Synthetic validation tests passed\n";
}

int main() {
    try {
        test_validation_metrics();

        const auto files = benchmark_inputs();

        std::ofstream output(
            "benchmarks/model_validation.csv"
        );

        if (!output) {
            throw std::runtime_error(
                "Cannot create validation CSV"
            );
        }

        output
            << "device,backend,metric,model,"
            << "mae,rmse,mape,mean_bias,"
            << "max_absolute_error,predictions,"
            << "invalid_predictions,selected\n";

        output << std::fixed
               << std::setprecision(9);

        std::cout << std::fixed
                  << std::setprecision(6);

        size_t total_predictions = 0;
        size_t total_invalid = 0;
        size_t linear_selected = 0;
        size_t piecewise_selected = 0;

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

                auto result =
                    validate_device_model(model);

                const char* metric_name =
                    metric == TimingMetric::MEDIAN
                    ? "MEDIAN"
                    : "P95";

                std::cout
                    << "\n=== " << model.device()
                    << " / " << metric_name
                    << " ===\n";

                std::cout
                    << std::left
                    << std::setw(12) << "Model"

                    << std::right
                    << std::setw(12) << "MAE ms"
                    << std::setw(12) << "RMSE ms"
                    << std::setw(12) << "MAPE %"
                    << std::setw(12) << "Bias ms"
                    << std::setw(12) << "Max error"
                    << std::setw(10) << "Invalid"
                    << '\n';

                print_metrics(
                    "LINEAR",
                    result.linear
                );

                print_metrics(
                    "PIECEWISE",
                    result.piecewise
                );

                std::cout
                    << "Selected: "
                    << model_name(result.selected_model)
                    << '\n';

                auto write_row = [&](
                    PredictionModel type,
                    const ValidationMetrics& metrics
                ) {
                    output
                        << dataset.device << ','
                        << dataset.backend << ','
                        << metric_name << ','
                        << model_name(type) << ','
                        << metrics.mae << ','
                        << metrics.rmse << ','
                        << metrics.mape << ','
                        << metrics.mean_bias << ','
                        << metrics.max_absolute_error << ','
                        << metrics.predictions << ','
                        << metrics.invalid_predictions << ','
                        << (type == result.selected_model
                            ? 1 : 0)
                        << '\n';
                };

                write_row(
                    PredictionModel::LINEAR,
                    result.linear
                );

                write_row(
                    PredictionModel::PIECEWISE,
                    result.piecewise
                );

                total_predictions +=
                    result.linear.predictions +
                    result.piecewise.predictions;

                total_invalid +=
                    result.linear.invalid_predictions +
                    result.piecewise.invalid_predictions;

                if (result.selected_model ==
                    PredictionModel::LINEAR) {
                    ++linear_selected;
                } else {
                    ++piecewise_selected;
                }
            }
        }

        output.flush();

        if (!output) {
            throw std::runtime_error(
                "Validation CSV write failed"
            );
        }

        if (total_predictions + total_invalid != 160) {
            throw std::runtime_error(
                "Unexpected prediction count"
            );
        }

        std::cout
            << "\n=== VALIDATION SUMMARY ===\n"
            << "Attempted predictions: "
            << total_predictions + total_invalid << '\n'
            << "Valid predictions: "
            << total_predictions << '\n'
            << "Invalid predictions: "
            << total_invalid << '\n'
            << "Linear models selected: "
            << linear_selected << '\n'
            << "Piecewise models selected: "
            << piecewise_selected << '\n'
            << "ALL VALIDATION TESTS PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr
            << "Error: "
            << e.what() << '\n';

        return 1;
    }
}
