#include "benchmark_inputs.hpp"

#include "benchmark_dataset.hpp"

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <stdexcept>
#include <set>

int main() {
    try {
        const auto files = benchmark_inputs();

        size_t total_samples = 0;
        size_t total_profiles = 0;

        std::set<std::string> device_ids;

        std::cout << std::fixed
                  << std::setprecision(6);

        for (const auto& file : files) {
            auto dataset =
                load_benchmark_dataset(file);

            if (!device_ids.insert(
                    dataset.device
                ).second) {
                throw std::runtime_error(
                    "Duplicate device dataset"
                );
            }

            total_samples += dataset.samples.size();
            total_profiles += dataset.profiles.size();

            std::cout
                << "\n=== " << dataset.device
                << " ===\n";

            std::cout
                << "Backend: "
                << dataset.backend << '\n'
                << "Samples: "
                << dataset.samples.size() << '\n'
                << "Profiles: "
                << dataset.profiles.size() << '\n';

            std::cout
                << std::setw(14) << "Iterations"
                << std::setw(14) << "Median ms"
                << std::setw(14) << "P95 ms"
                << std::setw(14) << "Kernel ms"
                << '\n';

            for (const auto& profile :
                 dataset.profiles) {

                std::cout
                    << std::setw(14)
                    << profile.iterations

                    << std::setw(14)
                    << profile.total.median

                    << std::setw(14)
                    << profile.total.p95;

                if (profile.kernel.has_value()) {
                    std::cout
                        << std::setw(14)
                        << profile.kernel->median;
                } else {
                    std::cout
                        << std::setw(14)
                        << "N/A";
                }

                std::cout << '\n';
            }
        }

        const size_t expected_profiles =
            files.size() *
            benchmark_config::WORKLOADS.size();

        const size_t expected_samples =
            expected_profiles *
            benchmark_config::MEASURED_RUNS;

        if (total_samples != expected_samples ||
            total_profiles != expected_profiles) {
            throw std::runtime_error(
                "Dataset totals mismatch"
            );
        }

        std::cout
            << "\n=== VALIDATION SUMMARY ===\n"
            << "Devices: " << device_ids.size() << '\n'
            << "Workload profiles: "
            << total_profiles << '\n'
            << "Validated samples: "
            << total_samples << '\n'
            << "ALL DATASET TESTS PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }
}
