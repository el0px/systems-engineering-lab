// Drives the real runtime against a scripted worker over a socket pair. GPUs
// here are simulated: this checks control flow and correctness, not speed.
#include "configuration_comparison.hpp"
#include "heterogeneous_session.hpp"
#include "runtime_options.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <iostream>
#include <thread>

#include <sys/socket.h>

using B = ComputeBackend;
using M = MessageType;

enum class Fault { NONE, REJECT_GPU, REJECT_ALL, DISCONNECT, SILENT, CORRUPT };

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Calibration runs large sums, so a small pool makes this test slow.
std::size_t test_threads() {
    return std::clamp(std::thread::hardware_concurrency(), 2u, 8u);
}

WorkerGpu simulated_gpu(B backend) {
    return {{backend, "simulated", 1, 1, true}, [](const Task& t) {
        return GpuMeasurement{
            {t.id, (t.start + t.end) * (t.end - t.start + 1) / 2, 1}, 1};
    }};
}

class ScriptedWorker {
    int fds_[2]{-1, -1};
    std::thread thread_;

    static void serve(int fd, Fault fault, bool gpu_available) {
        ThreadPool pool(test_threads());
        auto gpu = simulated_gpu(B::OPENCL);
        gpu.capability.available = gpu_available;

        Message request{};
        while (recv_message(fd, request)) {
            Message reply{M::HEARTBEAT, {}};
            if (request.type == M::DEVICE_REQUEST) {
                NodeCapabilities node;
                node.hostname = "scripted";
                node.devices = {{B::CPU, "cpu", 2, 1, true}, gpu.capability};
                reply = {M::DEVICE_RESPONSE, serialize_node_capabilities(node)};
            } else if (request.type == M::HETEROGENEOUS_TASK_REQUEST) {
                auto task = deserialize_heterogeneous_task(request.payload);
                if (fault == Fault::DISCONNECT) break;
                if (fault == Fault::SILENT) continue;
                if (fault == Fault::REJECT_ALL ||
                    (fault == Fault::REJECT_GPU &&
                     heterogeneous_gpu_iterations(task) > 0)) {
                    reply = {M::ERROR, {}};
                } else {
                    auto result = execute_heterogeneous(pool, task, gpu);
                    if (fault == Fault::CORRUPT) ++result.result;
                    reply = {M::HETEROGENEOUS_TASK_RESULT,
                             serialize_heterogeneous_result(result)};
                }
            }
            if (!send_message(fd, reply.type, reply.payload)) break;
        }
        close(fd);
    }

public:
    explicit ScriptedWorker(Fault fault, bool gpu_available = true) {
        require(socketpair(AF_UNIX, SOCK_STREAM, 0, fds_) == 0, "socketpair");
        timeval timeout{0, 200000};
        require(setsockopt(fds_[0], SOL_SOCKET, SO_RCVTIMEO,
                           &timeout, sizeof timeout) == 0, "timeout");
        thread_ = std::thread(serve, fds_[1], fault, gpu_available);
    }
    int fd() const { return fds_[0]; }  // Owned by the runtime once attached.
    ~ScriptedWorker() { thread_.join(); }
};

// Equal, slow profiles make the scheduler use every available device.
std::vector<DeviceProfile> equal_profiles() {
    const std::vector<PerformancePoint> points = {
        {1000, 1000}, {1000000, 1000000}, {1000000000, 1000000000}};
    std::vector<DeviceProfile> devices;
    auto add = [&](const char* name, B backend, bool remote) {
        devices.emplace_back(
            DevicePerformanceModel(name, backend_name(backend), points),
            PredictionModel::PIECEWISE, remote);
    };
    add("local-cpu", B::CPU, false);
    add("remote-cpu", B::CPU, true);
    add("remote-gpu", B::OPENCL, true);
    add("local-gpu", B::CUDA, false);
    return devices;
}

void test_mapping() {
    auto devices = equal_profiles();
    for (int mask = 1; mask < 16; ++mask) {
        HeterogeneousDecision decision;
        decision.allocations.resize(4);
        for (int i = 0; i < 4; ++i) {
            if (mask & (1 << i)) decision.allocations[i].iterations = 10 + i;
            decision.total_iterations += decision.allocations[i].iterations;
        }
        uint64_t id = 5;
        auto plan = map_allocations(decision, devices, 100, id);
        uint64_t cursor = 100;
        for (const auto& task : {plan.local, plan.remote}) {
            if (!task) continue;
            require(task->start == cursor, "Gap or overlap in mapping");
            cursor = task->end + 1;
        }
        require(cursor == 100 + decision.total_iterations, "Lost iterations");
        require(plan.local.has_value() == ((mask & 9) != 0), "Local node");
        require(plan.remote.has_value() == ((mask & 6) != 0), "Remote node");
        if (plan.local)
            require(plan.local->cpu_iterations ==
                    decision.allocations[0].iterations, "Local CPU share");
        if (plan.remote)
            require(plan.remote->cpu_iterations ==
                    decision.allocations[1].iterations, "Remote CPU share");
    }
}

int main() try {
    constexpr uint64_t n = 4000000;
    ThreadPool pool(test_threads());
    test_mapping();

    {   // All four devices, then loss of the worker between workloads.
        ScriptedWorker worker(Fault::NONE);
        HeterogeneousRuntime runtime(
            pool, simulated_gpu(B::CUDA), equal_profiles());
        runtime.attach_worker(worker.fd());
        auto m = runtime.execute(n);
        require(m.local.cpu_iterations && m.local.gpu_iterations &&
                m.remote.cpu_iterations && m.remote.gpu_iterations,
                "Expected all four devices");
        require(m.recoveries == 0 && m.remote.round_trip_ms > 0 &&
                m.total_ms > 0, "Unexpected metrics");
        for (uint64_t small : {1, 2, 3, 4, 5, 999}) runtime.execute(small);
        runtime.detach_worker("test");
        m = runtime.execute(n);
        require(m.remote.cpu_iterations + m.remote.gpu_iterations == 0 &&
                m.recoveries == 0, "Detached worker was used");
        ScriptedWorker second(Fault::NONE);
        runtime.attach_worker(second.fd());
        require(runtime.execute(n).remote.cpu_iterations > 0, "Reattach");
        runtime.detach_worker("test");
    }

    {   // Worker without a GPU, controller without a GPU.
        ScriptedWorker worker(Fault::NONE, false);
        HeterogeneousRuntime runtime(pool,
            {{B::CUDA, "none", 0, 0, false}, {}}, equal_profiles());
        runtime.attach_worker(worker.fd());
        auto m = runtime.execute(n);
        require(m.local.gpu_iterations + m.remote.gpu_iterations == 0 &&
                m.remote.cpu_iterations > 0, "Unavailable GPU was used");
        runtime.detach_worker("test");
    }

    {   // Each compared configuration uses exactly the devices it names.
        ScriptedWorker worker(Fault::NONE);
        HeterogeneousRuntime runtime(
            pool, simulated_gpu(B::CUDA), equal_profiles());
        runtime.attach_worker(worker.fd());
        for (const auto& c : compared_configurations()) {
            if (c.devices == 0) continue;
            for (uint64_t size : {uint64_t{4}, uint64_t{999}, n}) {
                auto m = runtime.execute(size, [&](uint64_t count,
                                                   const auto& devices) {
                    return schedule_fixed(
                        runtime, count, devices, c.devices).decision;
                });
                const unsigned used =
                    (m.local.cpu_iterations ? LOCAL_CPU : 0u) |
                    (m.local.gpu_iterations ? LOCAL_GPU : 0u) |
                    (m.remote.cpu_iterations ? REMOTE_CPU : 0u) |
                    (m.remote.gpu_iterations ? REMOTE_GPU : 0u);
                require(used == c.devices, "Wrong devices for configuration");
            }
        }

        // A link too slow to be worth using must still be exercised.
        auto devices = equal_profiles();
        for (auto& device : devices)
            if (device.remote()) device.set_communication_ms(1e9);
        const auto fixed =
            schedule_fixed(
                runtime, n, devices, LOCAL_CPU | REMOTE_CPU);
        require(fixed.forced && fixed.decision.allocations[0].iterations +
                fixed.decision.allocations[1].iterations == n &&
                fixed.decision.allocations[1].iterations > 0,
                "Slow remote device was not forced");

        bool rejected = false;
        devices[1].set_available(false);
        try { schedule_fixed(runtime, n, devices, REMOTE_CPU); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "Unavailable configuration accepted");

        ControllerOptions options;
        options.iterations = n;
        options.runs = 3;
        options.mixed = true;
        const auto log = (std::filesystem::temp_directory_path() /
            ("dsched_comparison_" + std::to_string(getpid()))).string();
        run_configuration_comparison(
            runtime, options, [] { return false; }, log);
        std::ifstream input(log);
        std::string line;
        int lines = 0;
        while (std::getline(input, line)) ++lines;
        std::filesystem::remove(log);
        require(lines == 31, "Comparison log is incomplete");
        runtime.detach_worker("test");
    }

    for (auto fault : {Fault::REJECT_GPU, Fault::REJECT_ALL,
                       Fault::DISCONNECT, Fault::SILENT, Fault::CORRUPT}) {
        ScriptedWorker worker(fault);
        HeterogeneousRuntime runtime(
            pool, simulated_gpu(B::CUDA), equal_profiles());
        runtime.attach_worker(worker.fd());
        auto m = runtime.execute(n);
        require(m.recoveries > 0, "Failure was not recovered");
        // Only a GPU rejection leaves the rest of the node usable.
        require(runtime.worker_attached() == (fault == Fault::REJECT_GPU),
                "Wrong worker state after failure");
        require((m.remote.cpu_iterations > 0) == (fault == Fault::REJECT_GPU),
                "Wrong remote work after failure");
        require(runtime.execute(n).recoveries == 0, "Failed device retried");
        if (runtime.worker_attached()) runtime.detach_worker("test");
    }

    {   // Local GPU that works at startup and fails later.
        int calls = 0;
        auto gpu = simulated_gpu(B::CUDA);
        gpu.run = [&calls, run = gpu.run](const Task& t) {
            if (++calls > 10) throw std::runtime_error("simulated GPU loss");
            return run(t);
        };
        HeterogeneousRuntime runtime(pool, gpu, equal_profiles());
        auto m = runtime.execute(n);
        require(m.recoveries == 1 && m.local.cpu_iterations == n &&
                m.local.gpu_iterations == 0, "Local GPU fallback failed");
    }

    // Contention-aware scheduling, including a node that fails while it is
    // being measured and one that loses its GPU there.
    for (auto fault : {Fault::NONE, Fault::REJECT_GPU, Fault::DISCONNECT}) {
        ScriptedWorker worker(fault);
        HeterogeneousRuntime runtime(
            pool, simulated_gpu(B::CUDA), equal_profiles());
        runtime.enable_contention(TimingMetric::MEDIAN);
        require(runtime.contention_model(false), "Local node not measured");
        bool attached = true;
        try { runtime.attach_worker(worker.fd()); }
        catch (const std::exception&) { attached = false; }
        require(attached == (fault != Fault::DISCONNECT) &&
                attached == (runtime.contention_model(true) != nullptr),
                "Wrong worker state after calibration");
        if (attached)
            require(runtime.contention_model(true)->gpu.has_value() ==
                    (fault == Fault::NONE), "Rejected GPU was modelled");
        for (uint64_t work : {uint64_t{1}, uint64_t{7}, n})
            require(runtime.execute(work).recoveries == 0, "Recovery");
        if (attached) runtime.detach_worker("test");
        require(!runtime.contention_model(true), "Stale remote model");
        runtime.execute(n);
    }

    {   // Learning: saved calibration, corrections and a returning worker.
        const auto directory = std::filesystem::temp_directory_path() /
            ("dsched_runtime_" + std::to_string(::getpid()));
        LearningOptions options;
        options.directory = directory.string();

        auto session = [&](LearningOptions learning) {
            HeterogeneousRuntime runtime(
                pool, simulated_gpu(B::CUDA), equal_profiles());
            runtime.enable_contention(TimingMetric::MEDIAN, learning);
            ScriptedWorker first(Fault::NONE), second(Fault::NONE);
            runtime.attach_worker(first.fd());
            for (int i = 0; i < 30; ++i) runtime.execute(n);
            const auto* before = runtime.learner(true);
            runtime.detach_worker("test");
            require(runtime.execute(n).recoveries == 0, "Detached run");
            const auto seen = before->correction(false, false).observations();
            runtime.attach_worker(second.fd());
            require(runtime.learner(true)->correction(false, false)
                        .observations() > seen, "Reattach lost learning");
            runtime.execute(n);
            require(runtime.checkpoint(true).has_value(), "No checkpoint");
            runtime.detach_worker("test");
            return runtime.learner(false)->correction(false, false)
                .observations();
        };

        const auto first = session(options);
        const auto files = std::distance(
            std::filesystem::directory_iterator(directory), {});
        require(files == 2, "Expected one file per node");
        require(session(options) > first, "Saved learning not restored");
        options.reuse_corrections = false;
        require(session(options) <= first + 31, "Corrections not reset");
        std::filesystem::remove_all(directory);
    }

    for (auto fault : {Fault::REJECT_GPU, Fault::DISCONNECT}) {
        // A saved estimate must not hide a node that has since broken.
        const auto directory = std::filesystem::temp_directory_path() /
            ("dsched_fault_" + std::to_string(::getpid()));
        LearningOptions options;
        options.directory = directory.string();
        ScriptedWorker healthy(Fault::NONE), broken(fault);
        HeterogeneousRuntime runtime(
            pool, simulated_gpu(B::CUDA), equal_profiles());
        runtime.enable_contention(TimingMetric::MEDIAN, options);
        runtime.attach_worker(healthy.fd());
        runtime.detach_worker("test");
        bool attached = true;
        try { runtime.attach_worker(broken.fd()); }
        catch (const std::exception&) { attached = false; }
        require(attached == (fault == Fault::REJECT_GPU), "Attach result");
        if (attached)
            require(!runtime.contention_model(true)->gpu, "Broken GPU kept");
        runtime.execute(n);
        if (attached) runtime.detach_worker("test");
        std::filesystem::remove_all(directory);
    }

    {   // A local GPU that is busy for a while. The delay is real time.
        std::atomic<int> delay_us{300};
        auto gpu = simulated_gpu(B::CUDA);
        gpu.run = [&](const Task& t) {
            const auto start = std::chrono::steady_clock::now();
            std::this_thread::sleep_for(
                std::chrono::microseconds(delay_us.load()));
            const auto ns = std::chrono::nanoseconds(
                std::chrono::steady_clock::now() - start).count();
            return GpuMeasurement{{t.id,
                (t.start + t.end) * (t.end - t.start + 1) / 2,
                static_cast<uint64_t>(ns)}, static_cast<uint64_t>(ns)};
        };
        LearningOptions options;
        options.reuse_calibration = false;
        options.overhead_share = 0.2;
        HeterogeneousRuntime runtime(pool, gpu, equal_profiles());
        runtime.enable_contention(TimingMetric::MEDIAN, options);

        constexpr uint64_t work = 200000000;
        auto gpu_runs = [&](int runs) {
            int used = 0;
            for (int i = 0; i < runs; ++i) {
                const auto m = runtime.execute(work);
                used += m.local.gpu_iterations > work / 2;
            }
            return used;
        };
        require(gpu_runs(20) >= 18, "Fast GPU not used");
        delay_us = 60000;
        gpu_runs(20);
        require(gpu_runs(20) <= 4, "Busy GPU still used");
        delay_us = 300;
        gpu_runs(150);
        require(gpu_runs(20) >= 18, "Recovered GPU not rediscovered");
    }

    {   // Nominal profiles are replaced by measurements before any decision.
        const auto directory = std::filesystem::temp_directory_path() /
            ("dsched_nominal_" + std::to_string(::getpid()));
        LearningOptions options;
        options.directory = directory.string();
        HeterogeneousRuntime runtime(
            pool, simulated_gpu(B::CUDA), nominal_device_profiles());
        runtime.enable_contention(TimingMetric::MEDIAN, options);
        ScriptedWorker worker(Fault::NONE);
        runtime.attach_worker(worker.fd());
        for (const auto& device : runtime.devices())
            require(device.available() && device.points().size() == 7,
                    "Device not measured");
        runtime.execute(n);
        runtime.detach_worker("test");
        std::filesystem::remove_all(directory);
    }

    {   // Which runtime each set of flags selects.
        auto parse = [](std::vector<std::string> flags) {
            flags.insert(flags.begin(), "controller");
            std::vector<char*> argv;
            for (auto& flag : flags) argv.push_back(flag.data());
            return parse_options(static_cast<int>(argv.size()), argv.data());
        };
        auto rejects = [&](const std::vector<std::string>& flags) {
            try { parse(flags); }
            catch (const std::invalid_argument&) { return true; }
            return false;
        };
        auto mode = [&](const std::vector<std::string>& flags) {
            const auto o = parse(flags);
            require(o.cpu_only != o.heterogeneous, "Ambiguous runtime");
            return o.cpu_only ? 0 : o.learn ? 3 : o.contention_aware ? 2 : 1;
        };
        require(mode({}) == 3 && mode({"1000", "2", "--mixed"}) == 3 &&
                mode({"--learn"}) == 3 && mode({"--compare"}) == 3 &&
                mode({"--recalibrate"}) == 3 &&
                mode({"--reset-learning"}) == 3 &&
                mode({"--heterogeneous", "--learn"}) == 3, "Default mode");
        require(mode({"--contention-aware"}) == 2 &&
                mode({"--heterogeneous", "--contention-aware"}) == 2 &&
                mode({"--heterogeneous"}) == 1 &&
                mode({"--heterogeneous", "--compare"}) == 1, "Fixed modes");
        require(mode({"--cpu-only"}) == 0 && mode({"--static"}) == 0 &&
                mode({"--cpu-only", "--static"}) == 0 &&
                mode({"--cpu-only", "--recalibrate"}) == 0 &&
                mode({"--cpu-only", "--reset-learning"}) == 0, "CPU mode");
        require(rejects({"--cpu-only", "--heterogeneous"}) &&
                rejects({"--cpu-only", "--learn"}) &&
                rejects({"--cpu-only", "--compare"}) &&
                rejects({"--heterogeneous", "--static"}) &&
                rejects({"--learn", "--static"}) &&
                rejects({"--heterogeneous", "--reset-learning"}) &&
                rejects({"--contention-aware", "--recalibrate"}) &&
                rejects({"--compare", "--benchmark"}),
                "Conflicting options accepted");
    }

    std::cout << "Heterogeneous runtime checks passed (simulated GPUs)\n";
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
