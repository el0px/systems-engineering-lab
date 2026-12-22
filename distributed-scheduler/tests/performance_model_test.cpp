#include "worker_address.hpp"

#include "performance_model.hpp"

#include <iostream>
#include <iomanip>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

int connect_worker() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);

    if (fd == -1) {
        throw std::runtime_error(
            "Socket creation failed"
        );
    }

    sockaddr_in address{};

    address.sin_family = AF_INET;
    address.sin_port = htons(8080);

    if (inet_pton(
        AF_INET,
        worker_address(),
        &address.sin_addr
    ) != 1) {
        close(fd);
        throw std::runtime_error("Invalid IP");
    }

    if (connect(
        fd,
        reinterpret_cast<sockaddr*>(&address),
        sizeof(address)
    ) == -1) {
        close(fd);
        throw std::runtime_error(
            "Connection failed"
        );
    }

    if (!configure_tcp_socket(fd)) {
        close(fd);
        throw std::runtime_error(
            "TCP configuration failed"
        );
    }

    return fd;
}

void print_model(
    const std::string& name,
    const LinearModel& model
) {
    std::cout << "\n--- " << name << " ---\n";

    std::cout << "Slope: "
              << model.slope
              << " ms/million iterations\n";

    std::cout << "Intercept: "
              << model.intercept
              << " ms\n";

    std::cout << "R-squared: "
              << model.r_squared << '\n';

    std::cout << "RMSE: "
              << model.rmse << " ms\n";

    std::cout << "Training points: "
              << model.sample_count << '\n';

    if (model.slope > 0.0) {
        std::cout << "Marginal throughput: "
                  << 1.0 / model.slope
                  << " billion iterations/s\n";
    }

    if (model.intercept < 0.0 ||
        model.slope <= 0.0) {
        std::cout << "WARNING: Physically "
                  << "questionable model\n";
    }
}

int main() {
    int remote_fd = -1;

    try {
        std::cout << std::fixed
                  << std::setprecision(6);

        ThreadPool pool(16);

        remote_fd = connect_worker();

        std::cout << "--- Multi-size Calibration ---\n";

        auto start =
            std::chrono::steady_clock::now();

        auto model = train_performance_model(
            pool,
            remote_fd,
            10,
            2
        );

        auto end =
            std::chrono::steady_clock::now();

        print_model(
            "local-node Model",
            model.local_model
        );

        print_model(
            "Remote Model",
            model.remote_model
        );

        std::cout << "\n--- Communication Overhead ---\n";

        std::cout << "Median: "
                  << model.overhead.median
                  << " ms\n";

        std::cout << "P95: "
                  << model.overhead.p95
                  << " ms\n";

        std::cout << "Maximum: "
                  << model.overhead.maximum
                  << " ms\n";

        std::cout << "\n--- Calibration Summary ---\n";

        std::cout << "Paired samples: "
                  << model.samples.size() << '\n';

        std::cout << "Calibration duration: "
                  << std::chrono::duration<
                      double, std::milli
                  >(end - start).count()
                  << " ms\n";

        export_performance_samples(
            model,
            "benchmarks/performance_samples.csv"
        );

        std::cout << "Dataset exported\n";

        // Held-out workload sizes not used
        // during model training.

        std::cout << "\n--- Model Validation ---\n";

        uint64_t id = 10000;

        for (uint64_t iterations : {
            5000000ULL,
            25000000ULL,
            250000000ULL,
            750000000ULL
        }) {
            Task task{
                id++,
                TaskType::SUM_RANGE,
                1,
                iterations
            };

            auto local =
                execute_parallel(pool, task);

            auto remote =
                execute_remote(remote_fd, task);

            uint64_t expected =
                iterations * (iterations + 1) / 2;

            if (local.result != expected ||
                remote.result != expected) {
                throw std::runtime_error(
                    "Validation result incorrect"
                );
            }

            double millions = iterations / 1e6;

            double local_prediction =
                model.local_model.predict(millions);

            double remote_prediction =
                model.remote_model.predict(millions);

            double local_actual =
                local.execution_time_ns / 1e6;

            double remote_actual =
                remote.execution_time_ns / 1e6;

            std::cout << "\nWorkload: "
                      << millions << "M\n";

            std::cout << "Local predicted: "
                      << local_prediction << " ms\n";

            std::cout << "Local actual: "
                      << local_actual << " ms\n";

            std::cout << "Local error: "
                      << local_actual - local_prediction
                      << " ms\n";

            std::cout << "Remote predicted: "
                      << remote_prediction << " ms\n";

            std::cout << "Remote actual: "
                      << remote_actual << " ms\n";

            std::cout << "Remote error: "
                      << remote_actual - remote_prediction
                      << " ms\n";
        }

        std::cout << "\nVALIDATION COMPLETED\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: "
                  << e.what() << '\n';

        if (remote_fd != -1) {
            close(remote_fd);
        }

        return 1;
    }

    close(remote_fd);

    return 0;
}
