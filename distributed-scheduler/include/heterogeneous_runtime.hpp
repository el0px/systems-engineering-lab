#pragma once

#include "calibration.hpp"
#include "contention_model.hpp"
#include "hardware.hpp"
#include "heterogeneous_learning.hpp"
#include "heterogeneous_executor.hpp"
#include "heterogeneous_scheduler.hpp"
#include "remote_executor.hpp"

#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <algorithm>
#include <limits>
#include <sstream>
#include <vector>

#include <unistd.h>

struct NodePlan {
    std::optional<HeterogeneousTask> local;
    std::optional<HeterogeneousTask> remote;
};

inline ComputeBackend profile_backend(const DeviceProfile& device) {
    for (auto backend : {ComputeBackend::CPU, ComputeBackend::CUDA,
                         ComputeBackend::OPENCL}) {
        if (device.backend() == backend_name(backend)) {
            return backend;
        }
    }

    throw std::invalid_argument("Unknown profile backend");
}

// Lays the device shares out as one contiguous range starting at `start`:
// local CPU, local GPU, remote CPU, remote GPU. The node protocol already
// gives the CPU the front of a node's range and the GPU the rest.
inline NodePlan map_allocations(
    const HeterogeneousDecision& decision,
    const std::vector<DeviceProfile>& devices,
    std::uint64_t start,
    std::uint64_t& next_task_id
) {
    if (decision.allocations.size() != devices.size()) {
        throw std::invalid_argument("Allocation and device mismatch");
    }

    NodePlan plan;
    std::uint64_t cursor = start;

    for (bool remote : {false, true}) {
        std::uint64_t cpu = 0;
        std::uint64_t gpu = 0;
        auto gpu_backend = ComputeBackend::CPU;

        for (std::size_t i = 0; i < devices.size(); ++i) {
            const auto share = decision.allocations[i].iterations;

            if (devices[i].remote() != remote || share == 0) {
                continue;
            }

            const auto backend = profile_backend(devices[i]);

            if (backend == ComputeBackend::CPU) {
                cpu += share;
            } else {
                gpu += share;
                gpu_backend = backend;
            }
        }

        if (cpu + gpu == 0) {
            continue;
        }

        HeterogeneousTask task{
            next_task_id++, TaskType::SUM_RANGE,
            cursor, cursor + cpu + gpu - 1, cpu, gpu_backend
        };

        validate_heterogeneous_task(task);
        cursor = task.end + 1;
        (remote ? plan.remote : plan.local) = task;
    }

    if (cursor - start != decision.total_iterations) {
        throw std::logic_error("Mapping failed to conserve workload");
    }

    return plan;
}

// Completed work on one node. Times from recovery rounds are added, since
// those rounds run one after another.
struct NodeMetrics {
    std::uint64_t cpu_iterations = 0;
    std::uint64_t gpu_iterations = 0;

    double cpu_ms = 0.0;
    double gpu_ms = 0.0;
    double gpu_kernel_ms = 0.0;
    double node_ms = 0.0;
    double round_trip_ms = 0.0;

    void add(const HeterogeneousTask& task,
             const HeterogeneousTaskResult& result,
             double round_trip = 0.0) {
        cpu_iterations += task.cpu_iterations;
        gpu_iterations += heterogeneous_gpu_iterations(task);
        cpu_ms += result.cpu_execution_ns / 1e6;
        gpu_ms += result.gpu_execution_ns / 1e6;
        gpu_kernel_ms += result.gpu_kernel_ns / 1e6;
        node_ms += result.total_execution_ns / 1e6;
        round_trip_ms += round_trip;
    }
};

struct HeterogeneousMetrics {
    std::uint64_t result = 0;

    NodeMetrics local;
    NodeMetrics remote;

    // First dispatch to verified sum, including any recovery.
    double total_ms = 0.0;
    double predicted_ms = 0.0;
    double scheduling_us = 0.0;

    // Ranges that had to be rescheduled after a device or node failed.
    std::uint64_t recoveries = 0;

    // Time spent updating the models, after the result was ready.
    double learning_us = 0.0;
    // Ran on a stale configuration to refresh its estimate.
    bool explored = false;
};

struct LearningOptions {
    std::string directory = "models";

    // Runs without an observation before a configuration may be explored.
    // Zero disables exploration.
    std::uint64_t explore_every = 25;

    bool reuse_calibration = true;
    bool reuse_corrections = true;

    // Largest share of workload time for exploration and checkpoints.
    double overhead_share = 0.02;
};

class HeterogeneousRuntime {
private:
    using Clock = std::chrono::steady_clock;

    ThreadPool& pool_;
    WorkerGpu local_gpu_;
    std::vector<DeviceProfile> devices_;

    int worker_fd_ = -1;
    std::uint64_t next_task_id_ = 1;

    // Set only when contention-aware scheduling is on.
    std::optional<TimingMetric> contention_metric_;
    std::optional<NodeEstimate> nodes_[2];  // Local, remote.

    // The remote estimate outlives its connection so that a returning worker
    // need not be calibrated again.
    bool remote_ready_ = false;

    std::optional<LearningOptions> learning_;
    OverheadBudget budget_{0.0};
    double checkpoint_ms_ = 0.0;
    std::uint64_t runs_ = 0;

    struct Target {
        bool remote;
        NodeUse use;
    };

    // Set while exploring a configuration keeps beating the scheduler's
    // expectation, which means its estimate is out of date.
    std::optional<Target> promising_;

    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(
            Clock::now() - start).count();
    }

    void disable_gpu(bool remote, const char* reason) {
        std::cerr << (remote ? "Remote" : "Local")
                  << " GPU disabled: " << reason << '\n';

        for (auto& device : devices_) {
            if (device.remote() == remote &&
                profile_backend(device) != ComputeBackend::CPU) {
                device.set_available(false);
            }
        }
    }

    // A GPU that cannot produce a verified sum must not be scheduled. The
    // repeats also absorb first-launch cost, which the profiles exclude.
    void check_local_gpu() {
        bool usable = local_gpu_.capability.available;

        try {
            for (int i = 0; usable && i < 10; ++i) {
                execute_heterogeneous(pool_, {
                    next_task_id_++, TaskType::SUM_RANGE,
                    1, 1000000, 0, local_gpu_.capability.backend
                }, local_gpu_);
            }
        } catch (const std::exception& error) {
            disable_gpu(false, error.what());
            return;
        }

        for (auto& device : devices_) {
            const auto backend = profile_backend(device);

            if (!device.remote() && backend != ComputeBackend::CPU) {
                device.set_available(
                    usable && backend == local_gpu_.capability.backend);
            }
        }
    }

    struct RemoteOutcome {
        HeterogeneousTaskResult result;
        double round_trip_ms;
    };

    RemoteOutcome run_remote(const HeterogeneousTask& task) const {
        const auto start = Clock::now();
        auto result = execute_remote_heterogeneous(worker_fd_, task);
        return {result, elapsed(start)};
    }

    const DeviceProfile* find_device(bool remote, bool gpu) const {
        for (const auto& device : devices_) {
            if (device.remote() == remote && device.available() &&
                (profile_backend(device) != ComputeBackend::CPU) == gpu) {
                return &device;
            }
        }

        return nullptr;
    }

    // One task on one node, through the same calls that execute workloads.
    NodeSample run_node(bool remote, std::uint64_t cpu_n, std::uint64_t gpu_n) {
        const auto* gpu = find_device(remote, true);

        if (gpu_n && !gpu) {
            throw std::logic_error("Node has no usable GPU");
        }

        const HeterogeneousTask task{
            next_task_id_++, TaskType::SUM_RANGE, 1, cpu_n + gpu_n, cpu_n,
            gpu_n ? profile_backend(*gpu) : ComputeBackend::CPU};
        const auto start = Clock::now();
        const auto result = remote
            ? run_remote(task).result
            : execute_heterogeneous(pool_, task, local_gpu_);

        return NodeSample{cpu_n, gpu_n, result.cpu_execution_ns / 1e6,
                          result.gpu_execution_ns / 1e6, elapsed(start)};
    }

    // A GPU that fails here is disabled and the node measured without it.
    NodeContentionModel calibrate_node(bool remote) {
        while (true) {
            const auto* cpu = find_device(remote, false);
            const auto* gpu = find_device(remote, true);

            auto measure = [&] {
                return fit_node_contention(
                    sample_node(cpu, gpu, [&](auto cpu_n, auto gpu_n) {
                        return run_node(remote, cpu_n, gpu_n);
                    }),
                    cpu ? cpu->device() : "", gpu ? gpu->device() : "",
                    gpu ? profile_backend(*gpu) : ComputeBackend::CPU,
                    remote);
            };

            if (!gpu) {
                return measure();
            }

            try {
                return measure();
            } catch (const RemoteRejection& error) {
                disable_gpu(true, error.what());
            } catch (const std::exception& error) {
                if (remote) {
                    throw;
                }

                disable_gpu(false, error.what());
            }
        }
    }

    // A few tasks to find out what a known node costs right now.
    // Works on a copy, so a lost connection leaves the old estimate intact.
    NodeEstimate refresh_node(bool remote, NodeEstimate node) {
        constexpr std::uint64_t M = 1000000;
        constexpr std::pair<std::uint64_t, std::uint64_t> shares[] = {
            {100 * M, 0}, {0, 200 * M}, {50 * M, 200 * M}};
        const bool cpu = find_device(remote, false);
        const bool gpu = find_device(remote, true);

        node.learner.adopt(node.model, runs_);
        node.learner.reopen(node.model);

        for (int round = 0; round < 6; ++round) {
            for (const auto& [cpu_n, gpu_n] : shares) {
                if ((cpu_n && !cpu) || (gpu_n && !gpu)) {
                    continue;
                }

                node.learner.observe(
                    node.model, run_node(remote, cpu_n, gpu_n), runs_);
            }
        }

        return node;
    }

    // With learning, the calibration replaces the initial profiles, which may
    // be nominal.
    void prepare_node(bool remote, const std::string& configuration) {
        measure_node(remote, configuration);

        if (!learning_) {
            return;
        }

        for (auto& device : devices_) {
            const auto& model = nodes_[remote]->model;
            const auto& measured =
                profile_backend(device) == ComputeBackend::CPU
                    ? model.cpu : model.gpu;

            if (device.remote() == remote && measured) {
                device.set_timings(*measured);
            }
        }
    }

    // Reuses what is known about this exact node, or calibrates it.
    void measure_node(bool remote, const std::string& configuration) {
        auto& node = nodes_[remote];

        if (learning_) {
            ModelMetadata age{};

            if (node) {
                age.trained_at = node->calibrated_at;
            }

            if (!node || node->configuration != configuration ||
                !model_is_fresh(age)) {
                node = learning_->reuse_calibration
                    ? load_node_estimate(configuration, learning_->directory)
                    : std::nullopt;

                if (node && !learning_->reuse_corrections) {
                    node->learner = {};
                }
            }

            if (node &&
                node->model.cpu.has_value() ==
                    (find_device(remote, false) != nullptr) &&
                node->model.gpu.has_value() ==
                    (find_device(remote, true) != nullptr)) {
                try {
                    node = refresh_node(remote, *node);
                    return;
                } catch (const RemoteRejection&) {
                    // Calibration finds out which device is at fault.
                } catch (const std::exception&) {
                    if (remote) {
                        throw;
                    }
                }
            }
        }

        node.reset();

        NodeEstimate fresh;
        fresh.model = calibrate_node(remote);
        fresh.configuration = configuration;
        fresh.calibrated_at = current_timestamp();

        if (learning_) {
            fresh.learner.adopt(fresh.model, runs_);
        }

        node = std::move(fresh);
    }

    std::string local_configuration() const {
        const auto hardware = discover_hardware();
        const auto& gpu = local_gpu_.capability;
        std::ostringstream key;

        key << "SUM_RANGE|local|" << hardware.hostname << '|'
            << hardware.cpu_model << '|' << pool_.size() << '|'
            << backend_name(gpu.backend) << '|' << gpu.name << '|'
            << gpu.available;
        return key.str();
    }

    static std::string remote_configuration(const NodeCapabilities& node) {
        std::ostringstream key;
        key << "SUM_RANGE|remote|" << node.hostname;

        for (const auto& device : node.devices) {
            key << '|' << backend_name(device.backend) << '|' << device.name
                << '|' << device.compute_units << '|' << device.available;
        }

        return key.str();
    }

    // Runs this workload on a configuration whose estimate is stale, instead
    // of adding probe work. Only configurations that would win if the node
    // were back at its calibrated speed, and at the lowest dispatch and
    // network cost seen so far, are worth it.
    std::optional<std::pair<Target, HeterogeneousDecision>> explore(
        std::uint64_t iterations, const HeterogeneousDecision& best
    ) const {
        if (!learning_ || learning_->explore_every == 0 ||
            !budget_.allows(0.0)) {
            return std::nullopt;
        }

        struct Choice {
            Target target;
            std::uint64_t cpu, gpu;
            double compute_ms;
        };

        std::optional<Choice> chosen;
        std::uint64_t oldest = 0;

        for (bool remote : {false, true}) {
            if (!nodes_[remote] || (remote && !remote_ready_)) {
                continue;
            }

            const auto& node = *nodes_[remote];
            const bool cpu =
                find_device(remote, false) && node.model.cpu;
            const bool gpu =
                find_device(remote, true) && node.model.gpu;

            for (auto use : {NodeUse::CPU_ALONE, NodeUse::GPU_ALONE,
                             NodeUse::BOTH}) {
                if ((use != NodeUse::GPU_ALONE && !cpu) ||
                    (use != NodeUse::CPU_ALONE && !gpu) ||
                    (use == NodeUse::BOTH && iterations < 32)) {
                    continue;
                }

                const bool promising = promising_ &&
                    promising_->remote == remote && promising_->use == use;
                const auto age = promising
                    ? std::numeric_limits<std::uint64_t>::max()
                    : runs_ - node.learner.last_run(use);

                if (age < learning_->explore_every || age <= oldest) {
                    continue;
                }

                Choice choice{{remote, use},
                    use == NodeUse::GPU_ALONE ? 0 : iterations,
                    use == NodeUse::GPU_ALONE ? iterations : 0, 0.0};

                if (use == NodeUse::BOTH) {
                    choice.compute_ms =
                        std::numeric_limits<double>::infinity();

                    for (unsigned step = 1; step < 32; ++step) {
                        const auto share = iterations * step / 32;
                        const double ms = node.model.predict(
                            share, iterations - share);

                        if (ms < choice.compute_ms) {
                            choice.cpu = share;
                            choice.gpu = iterations - share;
                            choice.compute_ms = ms;
                        }
                    }
                } else {
                    choice.compute_ms =
                        node.model.predict(choice.cpu, choice.gpu);
                }

                const double optimistic_ms =
                    std::min(choice.compute_ms,
                             node.model.baseline(choice.cpu, choice.gpu)) +
                    node.learner.lowest_residual();

                if (optimistic_ms < best.predicted_makespan_ms) {
                    chosen = choice;
                    oldest = age;
                }
            }
        }

        if (!chosen) {
            return std::nullopt;
        }

        const bool remote = chosen->target.remote;
        HeterogeneousDecision decision;
        decision.total_iterations = iterations;
        decision.best_single_device_ms = best.best_single_device_ms;
        decision.predicted_makespan_ms = chosen->compute_ms +
            calculate_statistics(nodes_[remote]->model.residual_ms).mean;

        for (const auto& device : devices_) {
            DeviceAllocation allocation{device.device(), 0, 0.0, 0.0};

            if (device.remote() == remote) {
                allocation.iterations =
                    profile_backend(device) == ComputeBackend::CPU
                        ? chosen->cpu : chosen->gpu;
            }

            decision.active_devices += allocation.iterations > 0;
            decision.allocations.push_back(allocation);
        }

        return std::pair{chosen->target, decision};
    }

    // Only called for undisturbed runs: after a recovery the times of
    // several tasks are added together.
    void learn(const HeterogeneousMetrics& metrics) {
        auto observe = [&](bool remote, const NodeMetrics& node,
                           double wall_ms) {
            if (node.cpu_iterations + node.gpu_iterations > 0) {
                nodes_[remote]->learner.observe(nodes_[remote]->model,
                    {node.cpu_iterations, node.gpu_iterations,
                     node.cpu_ms, node.gpu_ms, wall_ms}, runs_);
            }
        };

        observe(false, metrics.local, metrics.local.node_ms);
        observe(true, metrics.remote, metrics.remote.round_trip_ms);
    }

    // Runs one plan and returns the ranges that still need executing.
    std::vector<HeterogeneousTask> run_plan(
        const NodePlan& plan,
        HeterogeneousMetrics& metrics
    ) {
        std::vector<HeterogeneousTask> lost;
        std::future<RemoteOutcome> pending;

        if (plan.remote) {
            pending = std::async(
                plan.local ? std::launch::async : std::launch::deferred,
                [this, task = *plan.remote] { return run_remote(task); });
        }

        if (plan.local) {
            try {
                auto result = execute_heterogeneous(
                    pool_, *plan.local, local_gpu_);
                metrics.result += result.result;
                metrics.local.add(*plan.local, result);
            } catch (const std::exception& error) {
                // With no GPU share there is no local fallback left.
                if (heterogeneous_gpu_iterations(*plan.local) == 0) {
                    throw;
                }

                disable_gpu(false, error.what());
                lost.push_back(*plan.local);
            }
        }

        if (plan.remote) {
            try {
                auto outcome = pending.get();
                metrics.result += outcome.result.result;
                metrics.remote.add(*plan.remote, outcome.result,
                                   outcome.round_trip_ms);
            } catch (const RemoteRejection& error) {
                if (heterogeneous_gpu_iterations(*plan.remote) > 0) {
                    disable_gpu(true, error.what());
                } else {
                    detach_worker(error.what());
                }

                lost.push_back(*plan.remote);
            } catch (const std::exception& error) {
                // A late reply could be mistaken for the next one, so the
                // connection is dropped rather than reused.
                detach_worker(error.what());
                lost.push_back(*plan.remote);
            }
        }

        return lost;
    }

public:
    HeterogeneousRuntime(
        ThreadPool& pool,
        WorkerGpu local_gpu,
        std::vector<DeviceProfile> devices
    )
        : pool_(pool),
          local_gpu_(std::move(local_gpu)),
          devices_(std::move(devices)) {

        std::set<std::pair<bool, bool>> seen;

        for (auto& device : devices_) {
            const bool gpu =
                profile_backend(device) != ComputeBackend::CPU;

            if (!seen.emplace(device.remote(), gpu).second) {
                throw std::invalid_argument("Duplicate device profile");
            }

            if (device.remote()) {
                device.set_available(false);
            }
        }

        if (!seen.count({false, false})) {
            throw std::invalid_argument(
                "A local CPU profile is required for fallback");
        }

        check_local_gpu();
    }

    ~HeterogeneousRuntime() {
        if (worker_fd_ >= 0) {
            close(worker_fd_);
        }
    }

    HeterogeneousRuntime(const HeterogeneousRuntime&) = delete;
    HeterogeneousRuntime& operator=(const HeterogeneousRuntime&) = delete;

    // Schedules from timings measured on the running nodes instead of the
    // isolated profiles. Later connections are measured as they attach.
    // With `learning`, every completed workload then refines them. Call this
    // before attaching a worker.
    void enable_contention(
        TimingMetric metric,
        std::optional<LearningOptions> learning = std::nullopt
    ) {
        if (worker_attached()) {
            throw std::logic_error(
                "Enable contention before attaching a worker");
        }

        learning_ = std::move(learning);

        if (learning_) {
            budget_ = OverheadBudget(learning_->overhead_share);
        }

        prepare_node(false, local_configuration());
        contention_metric_ = metric;
    }

    const NodeContentionModel* contention_model(bool remote) const {
        if (!contention_metric_ || !nodes_[remote] ||
            (remote && !remote_ready_)) {
            return nullptr;
        }

        return &nodes_[remote]->model;
    }

    const NodeLearner* learner(bool remote) const {
        return learning_ && nodes_[remote] ? &nodes_[remote]->learner
                                           : nullptr;
    }

    // Returns the time taken, or nothing when the checkpoint was put off
    // because it does not fit the overhead budget.
    std::optional<double> checkpoint(bool force = false) {
        if (!learning_ || (!force && !budget_.allows(checkpoint_ms_))) {
            return std::nullopt;
        }

        const auto start = Clock::now();

        for (const auto& node : nodes_) {
            if (node) {
                save_node_estimate(*node, learning_->directory);
            }
        }

        checkpoint_ms_ = elapsed(start);
        budget_.spend(checkpoint_ms_);
        return checkpoint_ms_;
    }

    // Takes ownership of the socket, including when discovery fails.
    NodeCapabilities attach_worker(int fd) {
        if (worker_fd_ >= 0) {
            detach_worker("replaced by a new connection");
        }

        worker_fd_ = fd;

        try {
            auto capabilities = request_node_capabilities(fd);

            std::vector<double> heartbeats;

            for (int i = 0; i < 10; ++i) {
                heartbeats.push_back(measure_heartbeat(fd));
            }

            const double overhead =
                calculate_statistics(heartbeats).median;

            for (auto& device : devices_) {
                if (!device.remote()) {
                    continue;
                }

                bool available = false;

                for (const auto& capability : capabilities.devices) {
                    if (capability.backend == profile_backend(device)) {
                        available = capability.available;
                    }
                }

                device.set_communication_ms(overhead);
                device.set_available(available);
            }

            if (contention_metric_ && (find_device(true, false) ||
                                       find_device(true, true))) {
                prepare_node(true, remote_configuration(capabilities));
                remote_ready_ = true;
            }

            return capabilities;
        } catch (const std::exception& error) {
            detach_worker(error.what());
            throw;
        }
    }

    void detach_worker(const char* reason) {
        std::cerr << "Worker detached: " << reason << '\n';

        if (worker_fd_ >= 0) {
            close(worker_fd_);
            worker_fd_ = -1;
        }

        remote_ready_ = false;

        for (auto& device : devices_) {
            if (device.remote()) {
                device.set_available(false);
            }
        }
    }

    bool worker_attached() const { return worker_fd_ >= 0; }

    const std::vector<DeviceProfile>& devices() const { return devices_; }

    const WorkerGpu& local_gpu() const { return local_gpu_; }

    // The session's scheduler. `devices` is this runtime's list, possibly
    // with some devices marked unavailable.
    HeterogeneousDecision schedule(
        std::uint64_t iterations,
        const std::vector<DeviceProfile>& devices,
        double minimum_gain = 0.05
    ) const {
        return contention_metric_
            ? schedule_contention_aware(
                iterations, devices, nodes_[0]->model,
                contention_model(true),
                *contention_metric_, minimum_gain)
            : schedule_heterogeneous(iterations, devices, minimum_gain);
    }

    HeterogeneousMetrics execute(std::uint64_t iterations) {
        return run_workload(iterations,
            [&](std::uint64_t n, const auto& devices) {
                return schedule(n, devices);
            }, true);
    }

    // `choose` makes the first decision. Recovery always uses the normal
    // scheduler, because the requested devices may be gone. Nothing is learned
    // from these runs, so a comparison does not train the scheduler with
    // choices it did not make.
    template <typename Choose>
    HeterogeneousMetrics execute(
        std::uint64_t iterations,
        Choose&& choose
    ) {
        return run_workload(iterations, choose, false);
    }

private:
    template <typename Choose>
    HeterogeneousMetrics run_workload(
        std::uint64_t iterations,
        Choose&& choose,
        bool adaptive
    ) {
        HeterogeneousMetrics metrics;

        const auto scheduling_start = Clock::now();
        HeterogeneousDecision decision = choose(iterations, devices_);
        const double expected_ms = decision.predicted_makespan_ms;
        std::optional<std::pair<Target, HeterogeneousDecision>> exploration;

        if (adaptive) {
            ++runs_;
            exploration = explore(iterations, decision);
        }

        if (exploration) {
            decision = exploration->second;
            metrics.explored = true;
        }

        auto plan = map_allocations(decision, devices_, 1, next_task_id_);

        metrics.scheduling_us = elapsed(scheduling_start) * 1000.0;
        metrics.predicted_ms = decision.predicted_makespan_ms;

        const auto start = Clock::now();
        auto lost = run_plan(plan, metrics);

        // Every failure removes a device from scheduling and the local CPU
        // is never removed, so this loop ends.
        while (!lost.empty()) {
            const auto range = lost.back();
            lost.pop_back();
            ++metrics.recoveries;

            decision = schedule(
                heterogeneous_iterations(range), devices_);
            plan = map_allocations(
                decision, devices_, range.start, next_task_id_);

            for (const auto& task : run_plan(plan, metrics)) {
                lost.push_back(task);
            }
        }

        metrics.total_ms = elapsed(start);

        if (metrics.result != iterations * (iterations + 1) / 2 ||
            metrics.local.cpu_iterations + metrics.local.gpu_iterations +
            metrics.remote.cpu_iterations + metrics.remote.gpu_iterations
                != iterations) {
            throw std::runtime_error("Workload verification failed");
        }

        if (learning_ && adaptive) {
            const auto learning_start = Clock::now();
            budget_.add_work(metrics.total_ms);

            if (metrics.recoveries == 0) {
                learn(metrics);
            }

            if (exploration) {
                budget_.spend(std::max(0.0, metrics.total_ms - expected_ms));
                promising_.reset();

                if (metrics.recoveries == 0 &&
                    metrics.total_ms < expected_ms) {
                    promising_ = exploration->first;
                }
            }

            metrics.learning_us = elapsed(learning_start) * 1000.0;
        }

        return metrics;
    }
};
