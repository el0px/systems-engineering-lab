#include "regression.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <cmath>

int main() {
    const std::vector<RegressionSample> boundary{{1,1}, {2,3}};
    const auto constrained = fit_linear_regression(boundary, true);
    if (constrained.intercept != 0 || std::abs(constrained.slope - 1.4) > 1e-10 ||
        fit_linear_regression(boundary).intercept != -1 || constrained.rmse <= 0)
        throw std::runtime_error("Timing regression boundary failed");
    std::cout << std::fixed
              << std::setprecision(6);

    // Known relationship: y = 2x + 3

    std::vector<RegressionSample> exact_samples{
        {1, 5},
        {2, 7},
        {3, 9},
        {4, 11},
        {5, 13}
    };

    auto exact =
        fit_linear_regression(exact_samples);

    assert(std::abs(exact.slope - 2.0) < 1e-9);
    assert(std::abs(exact.intercept - 3.0) < 1e-9);
    assert(std::abs(exact.r_squared - 1.0) < 1e-9);
    assert(exact.rmse < 1e-9);

    std::cout << "--- Exact Regression ---\n";

    std::cout << "Slope: "
              << exact.slope << '\n';

    std::cout << "Intercept: "
              << exact.intercept << '\n';

    std::cout << "R-squared: "
              << exact.r_squared << '\n';

    std::cout << "RMSE: "
              << exact.rmse << '\n';

    // Actual local-node baseline measurements.
    // X = millions of iterations
    // Y = execution time in milliseconds

    std::vector<RegressionSample> benchmark_samples{
        {10, 0.449},
        {100, 1.591},
        {1000, 13.139}
    };

    auto model =
        fit_linear_regression(benchmark_samples);

    assert(model.slope > 0.0);

    std::cout << "\n--- local-node Performance Model ---\n";

    std::cout << "Slope: "
              << model.slope
              << " ms/million iterations\n";

    std::cout << "Fixed overhead: "
              << model.intercept
              << " ms\n";

    std::cout << "R-squared: "
              << model.r_squared << '\n';

    std::cout << "RMSE: "
              << model.rmse
              << " ms\n";

    for (double workload : {
        1.0, 10.0, 50.0, 100.0,
        250.0, 500.0, 1000.0
    }) {
        std::cout << "\nWorkload: "
                  << workload
                  << " million iterations\n";

        std::cout << "Predicted time: "
                  << model.predict(workload)
                  << " ms\n";
    }

    std::cout << "\nALL TESTS PASSED\n";

    return 0;
}
