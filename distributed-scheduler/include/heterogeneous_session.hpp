#pragma once

#include "benchmark_inputs.hpp"
#include "configuration_comparison.hpp"
#include "cuda_backend.hpp"
#include "heterogeneous_runtime.hpp"
#include "runtime_options.hpp"
#include "session_statistics.hpp"
#include "workload_generator.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

// A device without a measured profile is left out. A profile that exists but
// is malformed, or belongs to another backend, is an error.
inline std::vector<DeviceProfile> load_device_profiles(
    TimingMetric metric
) {
    struct Slot { const char* variable; const char* backend; bool remote; };

    // Same order as benchmark_inputs().
    const Slot slots[] = {
        {"DSCHED_LOCAL_CPU_CSV", "CPU", false},
        {"DSCHED_REMOTE_CPU_CSV", "CPU", true},
        {"DSCHED_OPENCL_CSV", "OpenCL", true},
        {"DSCHED_CUDA_CSV", "CUDA", false}
    };

    const auto files = benchmark_inputs();
    std::vector<DeviceProfile> devices;

    for (std::size_t i = 0; i < files.size(); ++i) {
        if (!std::filesystem::exists(files[i])) {
            std::cerr << "No profile at " << files[i] << " (set "
                      << slots[i].variable << "). Device not used.\n";
            continue;
        }

        DevicePerformanceModel model(
            load_benchmark_dataset(files[i]), metric);

        if (model.backend() != slots[i].backend) {
            throw std::runtime_error(
                std::string(slots[i].variable) + " holds a " +
                model.backend() + " profile");
        }

        const auto selected = validate_device_model(model).selected_model;
        devices.emplace_back(std::move(model), selected, slots[i].remote);
    }

    return devices;
}

// Stand-ins for the four possible devices. Learning calibrates every device it
// finds before the first decision, so no benchmark files are needed and these
// timings are never used for one.
inline std::vector<DeviceProfile> nominal_device_profiles() {
    const std::vector<PerformancePoint> points = {
        {1000000, 1.0}, {1000000000, 1000.0}};
    std::vector<DeviceProfile> devices;

    auto add = [&](const char* name, ComputeBackend backend, bool remote) {
        devices.emplace_back(
            DevicePerformanceModel(name, backend_name(backend), points),
            PredictionModel::PIECEWISE, remote);
    };

    add("Local CPU", ComputeBackend::CPU, false);
    add("Remote CPU", ComputeBackend::CPU, true);
    add("Remote OpenCL GPU", ComputeBackend::OPENCL, true);
    add("Local CUDA GPU", ComputeBackend::CUDA, false);
    return devices;
}

inline void print_contention(
    const NodeContentionModel* model,
    const char* node
) {
    if (!model) {
        return;
    }

    const auto residual = calculate_statistics(model->residual_ms);

    std::cout << node << " contention: GPU waits for "
              << model->gpu_wait * 100.0
              << "% of the CPU time, dispatch and network median="
              << residual.median << " ms P95=" << residual.p95 << " ms\n";
}

inline void print_learning(
    const HeterogeneousRuntime& runtime,
    bool remote,
    const char* node
) {
    const auto* learner = runtime.learner(remote);

    if (!learner) {
        return;
    }

    for (bool gpu : {false, true}) {
        for (bool shared : {false, true}) {
            const auto& learned = learner->correction(gpu, shared);

            if (learned.observations() == 0) {
                continue;
            }

            const auto change = learned.coefficients();

            std::cout << node << (gpu ? " GPU " : " CPU ")
                      << (shared ? "with the other device" : "alone")
                      << ": time = " << change.intercept_ms << " ms + "
                      << change.slope << " x calibrated, error "
                      << learned.relative_deviation() * 100.0 << "%, "
                      << learned.observations() << " observations\n";
        }
    }
}

inline void run_heterogeneous_session(
    ThreadPool& pool,
    const ControllerOptions& options,
    const std::function<int()>& connect
) {
    using Clock = std::chrono::steady_clock;

    auto elapsed_since = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(
            Clock::now() - start).count();
    };

    const auto setup_start = Clock::now();
    const auto metric = options.policy == LatencyPolicy::P95
        ? TimingMetric::P95 : TimingMetric::MEDIAN;

    HeterogeneousRuntime runtime(
        pool, initialize_local_gpu(),
        options.learn ? nominal_device_profiles()
                      : load_device_profiles(metric));

    auto attach = [&] {
        try {
            const auto node = runtime.attach_worker(connect());

            std::cout << "Remote: " << node.hostname << '\n';

            for (const auto& device : node.devices) {
                std::cout << "  " << backend_name(device.backend) << ": "
                          << device.name << " available="
                          << device.available << '\n';
            }

            print_contention(runtime.contention_model(true), "Remote");
            return true;
        } catch (const std::exception& error) {
            std::cerr << "Continuing without the worker: "
                      << error.what()
                      << ". Set DSCHED_WORKER_HOST to the address of a "
                         "running worker to use it.\n";
            return false;
        }
    };

    std::cout << "--- Heterogeneous Runtime ---\n"
              << "Local CPU pool: " << pool.size() << " threads\n"
              << "Local GPU: " << runtime.local_gpu().capability.name << '\n';

    if (options.contention_aware) {
        std::optional<LearningOptions> learning;

        if (options.learn) {
            learning.emplace();
            learning->explore_every = options.probe_every;
            learning->reuse_calibration = !options.recalibrate;
            learning->reuse_corrections = !options.reset_learning;
        }

        runtime.enable_contention(metric, learning);
        print_contention(runtime.contention_model(false), "Local");
    }

    attach();

    std::cout << "Schedulable devices:\n";

    for (const auto& device : runtime.devices()) {
        std::cout << "  " << device.device() << " available="
                  << device.available();

        if (device.remote() && device.available()) {
            std::cout << " overhead="
                      << device.predict_completion(1) -
                         device.predict_compute(1) << " ms";
        }

        std::cout << '\n';
    }

    std::cout << "Setup time: " << elapsed_since(setup_start) << " ms\n";

    if (options.compare) {
        run_configuration_comparison(runtime, options, attach);
        runtime.checkpoint(true);
        return;
    }

    const std::string log_file = options.learn
        ? "benchmarks/session_heterogeneous_learning_v1.csv"
        : options.contention_aware
        ? "benchmarks/session_heterogeneous_contention_v1.csv"
        : "benchmarks/session_heterogeneous_v1.csv";

    std::filesystem::create_directories("benchmarks");

    const bool write_header =
        !std::filesystem::exists(log_file) ||
        std::filesystem::file_size(log_file) == 0;

    std::ofstream log(log_file, std::ios::app);

    log << std::fixed << std::setprecision(9);

    if (write_header) {
        log << "session_id,run,iterations,"
               "local_cpu_iterations,local_gpu_iterations,"
               "remote_cpu_iterations,remote_gpu_iterations,"
               "predicted_total_ms,actual_total_ms,"
               "local_cpu_ms,local_gpu_ms,local_node_ms,"
               "remote_cpu_ms,remote_gpu_ms,remote_node_ms,"
               "remote_round_trip_ms,recoveries,scheduling_us,"
               "local_cpu_baseline_ms"
            << (options.learn ? ",explored,learning_us\n" : "\n");
    }

    const auto session_id =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

    WorkloadGenerator generator(options.iterations, options.mixed, 42);

    SessionStatistics statistics;
    statistics.reserve(options.runs);

    std::uint64_t device_totals[4]{};
    std::uint64_t recoveries = 0;
    std::uint64_t explored = 0;
    bool checkpoint_due = false;

    // Failed reconnects back off, since each can block for the timeout.
    std::uint64_t reconnect_interval = options.probe_every;
    std::uint64_t reconnect_at = options.probe_every;

    const auto session_start = Clock::now();

    for (std::uint64_t run = 1; run <= options.runs; ++run) {
        if (!runtime.worker_attached() &&
            options.probe_every > 0 && run > reconnect_at) {

            reconnect_interval = attach()
                ? options.probe_every
                : reconnect_interval * 2;

            reconnect_at = run + reconnect_interval;
        }

        const bool attached = runtime.worker_attached();
        const auto iterations = generator.next();
        const auto metrics = runtime.execute(iterations);

        if (attached && !runtime.worker_attached()) {
            reconnect_at = run + reconnect_interval;
        }

        std::optional<double> baseline_ms;

        if (options.benchmark) {
            const auto start = Clock::now();
            const auto baseline = execute_parallel(
                pool, {run, TaskType::SUM_RANGE, 1, iterations});

            baseline_ms = elapsed_since(start);

            if (baseline.result != iterations * (iterations + 1) / 2) {
                throw std::runtime_error("Baseline verification failed");
            }
        }

        const auto& local = metrics.local;
        const auto& remote = metrics.remote;

        const std::uint64_t shares[] = {
            local.cpu_iterations, local.gpu_iterations,
            remote.cpu_iterations, remote.gpu_iterations
        };

        const bool used_local = shares[0] + shares[1] > 0;
        const bool used_remote = shares[2] + shares[3] > 0;

        statistics.observe({
            iterations,
            used_local && used_remote ? ExecutionMode::DISTRIBUTED
                : used_remote ? ExecutionMode::REMOTE_ONLY
                              : ExecutionMode::LOCAL_ONLY,
            metrics.predicted_ms, metrics.total_ms,
            metrics.scheduling_us, metrics.learning_us, baseline_ms
        });

        recoveries += metrics.recoveries;
        explored += metrics.explored;
        checkpoint_due |= run % options.checkpoint_every == 0;

        if (checkpoint_due || run == options.runs) {
            if (const auto ms = runtime.checkpoint(run == options.runs)) {
                statistics.record_checkpoint(*ms);
                checkpoint_due = false;
            }
        }

        log << session_id << ',' << run << ',' << iterations;

        for (std::size_t i = 0; i < 4; ++i) {
            device_totals[i] += shares[i];
            log << ',' << shares[i];
        }

        log << ',' << metrics.predicted_ms << ',' << metrics.total_ms
            << ',' << local.cpu_ms << ',' << local.gpu_ms
            << ',' << local.node_ms << ',' << remote.cpu_ms
            << ',' << remote.gpu_ms << ',' << remote.node_ms
            << ',' << remote.round_trip_ms << ',' << metrics.recoveries
            << ',' << metrics.scheduling_us << ',';

        if (baseline_ms) {
            log << *baseline_ms;
        }

        if (options.learn) {
            log << ',' << metrics.explored << ',' << metrics.learning_us;
        }

        log << '\n';

        if (run % 100 == 0 || run == options.runs) {
            std::cout << "[" << run << "/" << options.runs << "] sum="
                      << metrics.result << " (verified) | actual="
                      << metrics.total_ms << " ms | predicted="
                      << metrics.predicted_ms << " ms\n";
        }
    }

    const double wall_ms = elapsed_since(session_start);

    log.flush();

    if (!log) {
        throw std::runtime_error("Session log write failed");
    }

    statistics.print(wall_ms);

    if (options.learn) {
        std::cout << "\nExplored workloads: " << explored << '\n';
        print_learning(runtime, false, "Local");
        print_learning(runtime, true, "Remote");
    }

    const char* names[] = {
        "Local CPU", "Local GPU", "Remote CPU", "Remote GPU"
    };

    std::cout << "\n--- Device Shares ---\n";

    for (std::size_t i = 0; i < 4; ++i) {
        std::cout << names[i] << ": " << device_totals[i]
                  << " iterations\n";
    }

    std::cout << "Recovered ranges: " << recoveries
              << "\nSession log: " << log_file << '\n';
}
