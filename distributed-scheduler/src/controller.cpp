#include "worker_address.hpp"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <optional>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <sstream>

#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>

#include "protocol.hpp"
#include "network.hpp"
#include "hardware_protocol.hpp"
#include "thread_pool.hpp"
#include "performance_model.hpp"
#include "model_cache.hpp"
#include "adaptive_engine.hpp"
#include "runtime_options.hpp"
#include "runtime_executor.hpp"
#include "workload_generator.hpp"
#include "session_statistics.hpp"
#include "session_logger.hpp"
#include "remote_probe.hpp"
#include "heterogeneous_session.hpp"

using Clock = std::chrono::steady_clock;

double elapsed_ms(
    Clock::time_point start,
    Clock::time_point end
) {
    return std::chrono::duration<
        double, std::milli
    >(end - start).count();
}

int connect_worker(
    const char* ip,
    uint16_t port,
    int timeout_seconds = 0
) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);

    if (fd < 0) {
        throw std::runtime_error(
            "Socket creation failed"
        );
    }

    // Zero keeps the blocking behavior of the CPU runtime.
    // On Linux the send timeout also bounds connect().
    if (timeout_seconds > 0) {
        timeval timeout{timeout_seconds, 0};

        if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO,
                       &timeout, sizeof(timeout)) != 0 ||
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO,
                       &timeout, sizeof(timeout)) != 0) {
            close(fd);

            throw std::runtime_error(
                "Socket timeout configuration failed"
            );
        }
    }

    sockaddr_in address{};

    address.sin_family = AF_INET;
    address.sin_port = htons(port);

    if (inet_pton(
            AF_INET,
            ip,
            &address.sin_addr
        ) != 1) {

        close(fd);

        throw std::runtime_error(
            "Invalid worker address"
        );
    }

    if (connect(
            fd,
            reinterpret_cast<sockaddr*>(&address),
            sizeof(address)
        ) < 0) {

        close(fd);

        throw std::runtime_error(
            "Worker connection failed"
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

HardwareInfo request_hardware(int fd) {
    if (!send_message(
            fd,
            MessageType::HARDWARE_REQUEST,
            {}
        )) {

        throw std::runtime_error(
            "Hardware request failed"
        );
    }

    Message response{};

    if (!recv_message(fd, response)) {
        throw std::runtime_error(
            "Hardware response receive failed"
        );
    }

    if (response.type !=
        MessageType::HARDWARE_RESPONSE) {

        throw std::runtime_error(
            "Invalid hardware response"
        );
    }

    auto info =
        deserialize_hardware(response.payload);

    if (info.pool_threads == 0 ||
        info.pool_threads > 256) {

        throw std::runtime_error(
            "Invalid remote pool configuration"
        );
    }

    return info;
}

void print_learning_state(
    const AdaptiveEngine& engine
) {
    const auto& local = engine.local_model();
    const auto& remote = engine.remote_model();
    const auto& latency = engine.latency_model();

    std::cout << "\n--- Learning State ---\n";

    std::cout << "Local slope: "
              << local.get_slope() << '\n';

    std::cout << "Local intercept: "
              << local.get_intercept() << '\n';

    std::cout << "Local observations: "
              << local.observation_count() << '\n';

    std::cout << "Remote slope: "
              << remote.get_slope() << '\n';

    std::cout << "Remote intercept: "
              << remote.get_intercept() << '\n';

    std::cout << "Remote observations: "
              << remote.observation_count() << '\n';

    std::cout << "Mean communication overhead: "
              << latency.mean() << " ms\n";

    std::cout << "Communication deviation: "
              << latency.standard_deviation()
              << " ms\n";

    std::cout << "Conservative overhead: "
              << latency.conservative_estimate()
              << " ms\n";

    std::cout << "Latency observations: "
              << latency.observation_count()
              << '\n';
}

int main(int argc, char* argv[]) {
    int remote_fd = -1;

    try {
        auto controller_start = Clock::now();

        std::cout << std::fixed
                  << std::setprecision(6);

        auto options = parse_options(argc, argv);

        // ==================================
        // Hardware initialization
        // ==================================

        ThreadPool pool(options.local_threads);

        if (options.heterogeneous) {
            run_heterogeneous_session(pool, options, [] {
                return connect_worker(
                    worker_address(), 8080, 2
                );
            });

            return 0;
        }

        remote_fd = connect_worker(
            worker_address(),
            8080
        );

        auto local_hardware = discover_hardware();

        local_hardware.pool_threads =
            static_cast<uint32_t>(pool.size());

        auto remote_hardware =
            request_hardware(remote_fd);

        auto metadata = create_model_metadata(
            local_hardware,
            remote_hardware,
            TaskType::SUM_RANGE
        );

        std::ostringstream hash_stream;

        hash_stream
            << std::hex
            << hash_configuration(
                configuration_key(metadata)
            );

        std::string config_hash =
            hash_stream.str();

        std::cout << "--- Distributed Runtime ---\n";

        std::cout << "Local: "
                  << local_hardware.hostname
                  << " ("
                  << local_hardware.pool_threads
                  << " threads)\n";

        std::cout << "Remote: "
                  << remote_hardware.hostname
                  << " ("
                  << remote_hardware.pool_threads
                  << " threads)\n";

        std::cout << "Configuration: "
                  << config_hash << '\n';

        std::cout << "Scheduler: "
                  << (
                      options.static_mode
                          ? "STATIC"
                          : "ADAPTIVE"
                  ) << '\n';

        std::cout << "Workloads: "
                  << options.runs << '\n';

        std::cout << "Maximum iterations: "
                  << options.iterations << '\n';

        std::cout << "Mixed workloads: "
                  << options.mixed << '\n';

        std::cout << "Checkpoint interval: "
                  << options.checkpoint_every
                  << '\n';

        std::cout << "Benchmark enabled: "
                  << options.benchmark << '\n';

        std::cout << "Remote probing: "
                  << (
                      options.static_mode ||
                      options.probe_every == 0
                          ? "DISABLED"
                          : "ENABLED"
                  ) << '\n';

        std::cout << "Probe interval: "
                  << options.probe_every << '\n';

        // ==================================
        // Calibration and model cache
        // ==================================

        auto preparation_start = Clock::now();

        ClusterPerformanceModel model{};

        bool cache_hit = false;

        if (!options.recalibrate) {
            auto cached =
                load_cached_model(metadata);

            if (cached.has_value()) {
                metadata = load_metadata(
                    cache_path(
                        metadata,
                        "models"
                    ).string() + ".meta"
                );

                model = std::move(*cached);

                cache_hit = true;
            }
        }

        if (!cache_hit) {
            model = train_performance_model(
                pool,
                remote_fd,
                10,
                2
            );

            validate_model(model.local_model);
            validate_model(model.remote_model);

            metadata.trained_at =
                current_timestamp();

            save_cached_model(
                model,
                metadata
            );

            std::filesystem::create_directories(
                "benchmarks"
            );

            export_performance_samples(
                model,
                "benchmarks/performance_samples_" +
                config_hash + ".csv"
            );
        }

        // ==================================
        // Restore online learning
        // ==================================

        if (options.reset_learning || !cache_hit) {
            std::filesystem::remove(
                learning_state_path(metadata)
            );
        }

        std::optional<ClusterLearningState>
            restored;

        if (!options.static_mode &&
            cache_hit &&
            !options.reset_learning) {

            restored =
                load_learning_state(metadata);
        }

        AdaptiveEngine engine =
            restored.has_value()
                ? AdaptiveEngine(model, *restored)
                : AdaptiveEngine(model);

        auto preparation_end = Clock::now();

        std::cout << "Calibration cache: "
                  << (cache_hit ? "HIT" : "MISS")
                  << '\n';

        std::cout << "Learning state: "
                  << (
                      restored.has_value()
                          ? "RESTORED"
                          : "INITIALIZED"
                  ) << '\n';

        std::cout << "Model preparation: "
                  << elapsed_ms(
                      preparation_start,
                      preparation_end
                  )
                  << " ms\n";

        print_learning_state(engine);

        // ==================================
        // Continuous runtime initialization
        // ==================================

        uint64_t session_id =
            static_cast<uint64_t>(
                std::chrono::duration_cast<
                    std::chrono::nanoseconds
                >(
                    std::chrono::system_clock::now()
                        .time_since_epoch()
                ).count()
            );

        WorkloadGenerator generator(
            options.iterations,
            options.mixed,
            42
        );

        SessionStatistics statistics;

        statistics.reserve(options.runs);

        std::string log_file =
            options.static_mode
                ? "benchmarks/session_static_v3.csv"
                : "benchmarks/session_adaptive_v3.csv";

        SessionLogger logger(
            log_file,
            session_id,
            metadata
        );

        uint64_t next_task_id = 1;
        uint64_t last_checkpoint = 0;

        // Active exploration subsystem.

        RemoteProbe probe(
            options.static_mode
                ? 0
                : options.probe_every
        );

        auto checkpoint = [&]() {
            auto start = Clock::now();

            save_learning_state(
                engine.snapshot(),
                metadata
            );

            auto end = Clock::now();

            statistics.record_checkpoint(
                elapsed_ms(start, end)
            );

            last_checkpoint = statistics.count();
        };

        std::cout << "\nSession ID: "
                  << session_id << '\n';

        std::cout
            << "\nStarting continuous execution...\n";

        auto session_start = Clock::now();

        // ==================================
        // Main execution loop
        // ==================================

        for (uint64_t run = 1;
             run <= options.runs;
             ++run) {

            uint64_t iterations =
                generator.next();

            // ------------------------------
            // Scheduling inference
            // ------------------------------

            auto inference_start = Clock::now();

            auto decision =
                options.static_mode
                    ? engine.schedule_static(
                        iterations,
                        options.policy
                    )
                    : engine.schedule_adaptive(
                        iterations,
                        options.policy
                    );

            auto inference_end = Clock::now();

            double inference_us =
                elapsed_ms(
                    inference_start,
                    inference_end
                ) * 1000.0;

            // ------------------------------
            // Execute and verify workload
            // ------------------------------

            auto metrics = execute_decision(
                pool,
                remote_fd,
                decision,
                next_task_id
            );

            if (decision.remote_iterations > 0) {
                probe.record_remote_execution(run);
            }

            // ------------------------------
            // Online learning
            // ------------------------------

            double learning_us = 0.0;

            if (!options.static_mode) {
                auto learning_start = Clock::now();

                engine.observe(
                    LearningObservation{
                        decision.local_iterations,
                        decision.remote_iterations,
                        metrics.local_compute_ms,
                        metrics.remote_compute_ms,
                        metrics.remote_round_trip_ms
                    }
                );

                auto learning_end = Clock::now();

                learning_us =
                    elapsed_ms(
                        learning_start,
                        learning_end
                    ) * 1000.0;
            }

            // ------------------------------
            // Optional local baseline
            // ------------------------------

            std::optional<double> baseline_ms;

            if (options.benchmark) {
                Task baseline_task{
                    next_task_id++,
                    TaskType::SUM_RANGE,
                    1,
                    iterations
                };

                auto baseline_start = Clock::now();

                auto baseline_result =
                    execute_parallel(
                        pool,
                        baseline_task
                    );

                auto baseline_end = Clock::now();

                uint64_t expected =
                    iterations *
                    (iterations + 1) / 2;

                if (baseline_result.result != expected) {
                    throw std::runtime_error(
                        "Baseline verification failed"
                    );
                }

                baseline_ms = elapsed_ms(
                    baseline_start,
                    baseline_end
                );
            }

            // ------------------------------
            // Record workload statistics
            // ------------------------------

            statistics.observe(
                SessionObservation{
                    iterations,
                    decision.mode,
                    decision.predicted_total_ms,
                    metrics.total_ms,
                    inference_us,
                    learning_us,
                    baseline_ms
                }
            );

            logger.append(
                run,
                options.static_mode,
                options.policy,
                decision,
                metrics,
                inference_us,
                learning_us,
                baseline_ms,
                engine.local_model()
                    .observation_count(),
                engine.remote_model()
                    .observation_count(),
                engine.latency_model()
                    .observation_count()
            );

            // ------------------------------
            // Active remote exploration
            // ------------------------------

            if (!options.static_mode &&
                probe.should_probe(run)) {

                auto result = probe.execute(
                    remote_fd,
                    engine,
                    run,
                    next_task_id
                );

                std::cout
                    << "[PROBE "
                    << probe.count()
                    << "] "
                    << "run=" << run
                    << " | iterations="
                    << result.iterations
                    << " | compute="
                    << result.compute_ms
                    << " ms"
                    << " | overhead="
                    << result.overhead_ms
                    << " ms"
                    << " | learned="
                    << engine.latency_model().mean()
                    << " ms\n";
            }

            // ------------------------------
            // Periodic checkpoint
            // ------------------------------

            if (!options.static_mode &&
                run % options.checkpoint_every == 0) {

                checkpoint();
            }

            // ------------------------------
            // Progress reporting
            // ------------------------------

            if (run % 100 == 0 ||
                run == options.runs) {

                logger.flush();

                std::cout
                    << "[" << run
                    << "/" << options.runs
                    << "] "
                    << execution_mode_name(
                        decision.mode
                    )
                    << " | actual="
                    << metrics.total_ms
                    << " ms"
                    << " | MAE="
                    << statistics.mae()
                    << " ms"
                    << " | overhead="
                    << engine.latency_model().mean()
                    << " ms\n";
            }
        }

        // ==================================
        // Final checkpoint
        // ==================================

        if (!options.static_mode &&
            last_checkpoint != statistics.count()) {

            checkpoint();
        }

        logger.flush();

        auto session_end = Clock::now();

        double session_wall_ms =
            elapsed_ms(
                session_start,
                session_end
            );

        // ==================================
        // Session summary
        // ==================================

        statistics.print(session_wall_ms);

        std::cout
            << "\n--- Exploration Summary ---\n";

        std::cout << "Remote probes: "
                  << probe.count()
                  << '\n';

        std::cout << "Exploration iterations: "
                  << probe.iterations()
                  << '\n';

        std::cout << "Total exploration time: "
                  << probe.total_ms()
                  << " ms\n";

        std::cout << "Average probe time: "
                  << probe.average_ms()
                  << " ms\n";

        std::cout
            << "Amortized exploration cost: "
            << probe.total_ms() * 1000.0 /
               statistics.count()
            << " us/workload\n";

        std::cout
            << "Exploration wall-time share: "
            << probe.total_ms() /
               session_wall_ms * 100.0
            << "%\n";

        print_learning_state(engine);

        std::cout << "\nSession log: "
                  << log_file << '\n';

        std::cout << "Total controller time: "
                  << elapsed_ms(
                      controller_start,
                      Clock::now()
                  )
                  << " ms\n";

        close(remote_fd);

        return 0;

    } catch (const std::exception& error) {
        if (remote_fd >= 0) {
            close(remote_fd);
        }

        std::cerr << "Controller error: "
                  << error.what()
                  << '\n';

        return 1;
    }
}
