// Synthetic timings only. This checks learning behavior, not real speed.
#include "heterogeneous_learning.hpp"

#include <iostream>
#include <random>

#include <unistd.h>

using B = ComputeBackend;
constexpr std::uint64_t M = 1000000;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Node {
    double cpu_rate, gpu_rate, wait, overhead;  // ms per million, share, ms
    double noise = 0.0;
    std::mt19937 random{7};

    NodeSample run(std::uint64_t c, std::uint64_t g) {
        std::normal_distribution<double> scale(1.0, noise);
        auto vary = [&] { return noise > 0.0 ? scale(random) : 1.0; };
        const double cpu =
            c ? (0.05 + cpu_rate * c / 1e6) * vary() : 0.0;
        const double gpu =
            g ? (0.1 + gpu_rate * g / 1e6) * vary() + wait * cpu : 0.0;
        return {c, g, cpu, gpu, std::max(cpu, gpu) + overhead * vary()};
    }

    NodeContentionModel fit(B gpu, bool remote) {
        return fit_node_contention(
            sample_node(true, true, [&](auto c, auto g) { return run(c, g); }),
            "cpu", "gpu \"x\"", gpu, remote);
    }
};

std::vector<DeviceProfile> devices() {
    std::vector<DeviceProfile> out;
    auto add = [&](B backend, bool remote) {
        out.emplace_back(DevicePerformanceModel("d", backend_name(backend),
            std::vector<PerformancePoint>{{1, 1}, {1000 * M, 2}}),
            PredictionModel::PIECEWISE, remote);
    };
    add(B::CPU, false);
    add(B::CPU, true);
    add(B::OPENCL, true);
    return out;
}

void test_correction() {
    const double sizes[] = {0.3, 0.4, 1.5, 3.4, 6.5, 12.8};
    DeviceCorrection learned;
    require(learned.predict(2.0) == 2.0, "Untrained is not the identity");

    // Faster than calibrated pushes the intercept against its limit, and one
    // repeated size says nothing about the other coefficient.
    for (int i = 0; i < 5000; ++i)
        require(learned.observe(sizes[i % 6],
                std::max(0.05, 0.5 * sizes[i % 6] - 0.1)), "Stuck");
    for (int i = 0; i < 5000; ++i)
        require(learned.observe(6.5, 3.0), "Constant workload stuck");
    require(std::abs(learned.predict(6.5) - 3.0) < 0.05, "Constrained fit");
    require(learned.predict(1.0) > 0.0 &&
            learned.predict(2.0) > learned.predict(1.0), "Not increasing");

    // One stall at 50 times the normal time.
    learned.observe(6.5, 150.0);
    require(learned.predict(6.5) < 3.0 * 1.6, "Outlier dominated");

    auto fresh = learned, stale = learned;
    stale.age(1.0);
    const double before = learned.predict(6.5);
    fresh.observe(6.5, before * 1.1);
    stale.observe(6.5, before * 1.1);
    require(stale.predict(6.5) >= fresh.predict(6.5), "Age has no effect");
}

void test_separation() {
    Node node{0.04, 0.007, 0.4, 4.0, 0.03};
    auto model = node.fit(B::OPENCL, true);
    NodeLearner learner;
    learner.adopt(model, 0);
    require(model.residual_ms.size() == 64, "Residuals not thinned");

    const double cpu_alone = model.cpu_time(300 * M);
    const double gpu_alone = model.gpu_time(0, 300 * M);

    // Only concurrent execution becomes slower.
    node.wait = 1.2;
    std::uint64_t run = 0;
    for (int i = 0; i < 200; ++i)
        learner.observe(model,
            node.run((50 + i % 5 * 50) * M, (200 + i % 7 * 50) * M), ++run);

    require(model.cpu_time(300 * M) == cpu_alone &&
            model.gpu_time(0, 300 * M) == gpu_alone,
            "Concurrent timing contaminated an isolated estimate");
    Node truth = node;
    truth.noise = 0.0;
    const double actual = truth.run(150 * M, 300 * M).gpu_ms;
    require(std::abs(model.gpu_time(150 * M, 300 * M) - actual) <
            0.1 * actual, "Concurrent slowdown not learned");

    // The reverse: isolated load leaves the concurrent estimate alone.
    const double both = model.predict(150 * M, 300 * M);
    node.gpu_rate *= 3.0;
    for (int i = 0; i < 60; ++i)
        learner.observe(model, node.run(0, (200 + i % 7 * 50) * M), ++run);
    require(model.predict(150 * M, 300 * M) == both,
            "Isolated timing contaminated the concurrent estimate");
    require(model.gpu_time(0, 300 * M) > gpu_alone * 2.5, "Load not learned");
    require(learner.last_run(NodeUse::BOTH) == 200 &&
            learner.last_run(NodeUse::GPU_ALONE) == 260 &&
            learner.last_run(NodeUse::CPU_ALONE) == 0, "Wrong run tracking");
}

void test_network() {
    Node node{0.04, 0.007, 0.4, 4.0};
    auto model = node.fit(B::OPENCL, true);
    NodeLearner learner;
    learner.adopt(model, 0);
    auto mean = [&] { return calculate_statistics(model.residual_ms).mean; };
    std::uint64_t run = 0;
    auto observe = [&](double overhead) {
        node.overhead = overhead;
        learner.observe(model, node.run(0, 500 * M), ++run);
    };

    observe(600.0);
    require(mean() < 4.5, "One stall priced the node out");
    observe(4.0);
    observe(600.0);
    observe(600.0);
    require(mean() > 12.0, "Congestion ignored");
    for (int i = 0; i < 64; ++i) observe(4.0);
    require(std::abs(mean() - 4.0) < 0.1, "Congestion not forgotten");
    require(std::abs(learner.lowest_residual() - 4.0) < 0.1, "Lowest cost");

    // Old samples expire when the node is rarely used.
    for (int i = 0; i < 64; ++i) observe(50.0);
    run += 1000;
    for (int i = 0; i < 16; ++i) observe(4.0);
    require(mean() < 5.0, "Stale network cost kept");
}

// The real scheduler against simulated nodes whose speed changes. The learned
// model must end close to a scheduler that is recalibrated after each change.
void test_closed_loop() {
    Node local{0.013, 1.0, 0.0, 0.05, 0.03}, remote{0.04, 0.007, 0.45, 4.0, 0.03};
    const auto all = devices();
    auto fit_local = [](Node& n) {
        auto model = n.fit(B::CUDA, false);
        model.gpu.reset();
        return model;
    };
    auto a = fit_local(local), b = remote.fit(B::OPENCL, true);
    const auto fixed_a = a, fixed_b = b;
    NodeLearner la, lb;
    la.adopt(a, 0);
    lb.adopt(b, 0);

    std::mt19937_64 sizes(3);
    std::uint64_t run = 0;

    auto phase = [&](const char* name) {
        const auto ideal_a = fit_local(local);
        const auto ideal_b = remote.fit(B::OPENCL, true);
        double learned = 0.0, fixed = 0.0, ideal = 0.0;

        for (int i = 0; i < 300; ++i) {
            const auto n = (300 + sizes() % 701) * M;
            auto cost = [&](const NodeContentionModel& x,
                            const NodeContentionModel& y, bool learn) {
                const auto d = schedule_contention_aware(n, all, x, &y);
                const auto& s = d.allocations;
                double total = 0.0;
                ++run;
                if (s[0].iterations) {
                    const auto t = local.run(s[0].iterations, 0);
                    total = t.wall_ms;
                    if (learn) la.observe(a, t, run);
                }
                if (s[1].iterations + s[2].iterations) {
                    const auto t =
                        remote.run(s[1].iterations, s[2].iterations);
                    total = std::max(total, t.wall_ms);
                    if (learn) lb.observe(b, t, run);
                }
                return total;
            };
            const double l = cost(a, b, true);
            const double f = cost(fixed_a, fixed_b, false);
            const double o = cost(ideal_a, ideal_b, false);
            if (i >= 60) { learned += l; fixed += f; ideal += o; }
        }

        std::cout << name << ": learned " << learned / 240 << " ms, fixed "
                  << fixed / 240 << " ms, recalibrated " << ideal / 240
                  << " ms (simulated means)\n";
        require(learned < ideal * 1.08, "Learned schedule far from ideal");
        return fixed / learned;
    };

    phase("Unchanged conditions");
    local.cpu_rate *= 2.0;
    require(phase("Local CPU at half speed") > 1.1, "No gain from learning");
    local.cpu_rate /= 2.0;
    remote.gpu_rate *= 2.5;
    require(phase("Remote GPU busy") > 1.1, "No gain from learning");
}

void test_persistence() {
    Node node{0.04, 0.007, 0.4, 4.0, 0.03};
    NodeEstimate saved;
    saved.configuration = "node \"a\" | 12 threads";
    saved.calibrated_at = current_timestamp();
    saved.model = node.fit(B::OPENCL, true);
    saved.learner.adopt(saved.model, 0);
    node.wait = 0.9;
    for (int i = 0; i < 50; ++i)
        saved.learner.observe(
            saved.model, node.run(100 * M, (200 + i * 10) * M), i + 1);

    const auto directory = (std::filesystem::temp_directory_path() /
        ("dsched_learning_" + std::to_string(::getpid()))).string();
    const auto path = node_estimate_path(directory, saved.configuration);
    save_node_estimate(saved, directory);

    auto loaded = load_node_estimate(saved.configuration, directory);
    require(loaded.has_value(), "Estimate not restored");
    loaded->learner.adopt(loaded->model, 0);
    for (std::uint64_t cpu : {0 * M, 80 * M})
        for (std::uint64_t gpu : {130 * M, 400 * M})
            require(loaded->model.predict(cpu, gpu) ==
                    saved.model.predict(cpu, gpu), "Restored model differs");
    require(loaded->model.residual_ms == saved.model.residual_ms &&
            loaded->model.gpu->device() == "gpu \"x\"", "Restored details");
    require(!load_node_estimate("other", directory), "Missing file accepted");

    std::string text;
    {
        std::ifstream in(path);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    auto rejects = [&](const std::string& contents) {
        std::ofstream(path) << contents;
        return !load_node_estimate(saved.configuration, directory);
    };
    require(!rejects(text), "Intact file rejected");
    require(rejects(text.substr(0, text.size() / 2)), "Truncated file");
    require(rejects(text + "1\n"), "Trailing data");
    auto changed = text;
    changed.replace(changed.find("12 threads"), 2, "16");
    require(rejects(changed), "Foreign configuration");
    auto expired = text;
    const auto line = expired.find('\n', expired.find('\n') + 1) + 1;
    expired.replace(line, expired.find('\n', line) - line, "1000");
    require(rejects(expired), "Expired calibration");
    std::filesystem::remove_all(directory);
}

int main() try {
    test_correction();
    test_separation();
    test_network();
    test_closed_loop();
    test_persistence();

    OverheadBudget budget(0.02);
    require(budget.allows(0.0) && !budget.allows(1.0), "Spent before earning");
    budget.add_work(100.0);
    require(budget.allows(2.0) && !budget.allows(2.1), "Budget size");
    budget.spend(5.0);
    require(!budget.allows(0.0), "Debt ignored");

    std::cout << "Heterogeneous learning checks passed (synthetic timings)\n";
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
