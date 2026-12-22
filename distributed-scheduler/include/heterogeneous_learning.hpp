#pragma once

#include "contention_model.hpp"
#include "online_model_store.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Tracks how far one device in one context departs from its baseline:
//
//     actual_ms = intercept + slope * baseline_ms
//
// The baseline is whatever the scheduler would predict without learning, so
// a new correction is the identity. Rows are divided by the baseline because
// timing noise grows with duration.
class DeviceCorrection {
public:
    struct State {
        OnlineModelState model{0.0, 1.0, 1.0, 0.0, 1.0, 0.95, 0};

        // Variance of the residual relative to the baseline.
        double variance = 0.0;
    };

private:
    static constexpr double kMaxCovariance = 1.0;
    static constexpr double kMinSlope = 0.01;
    static constexpr double kVarianceRate = 0.15;
    static constexpr double kMinimumBound = 0.25;

    State state_;

    // Sign of the last residual if it exceeded the bound, otherwise zero.
    int surprise_ = 0;

    // Forgetting without varied workloads would grow the covariance forever.
    static void limit_covariance(OnlineModelState& m) {
        const double largest = std::max(m.p00, m.p11);

        if (largest > kMaxCovariance) {
            const double scale = kMaxCovariance / largest;
            m.p00 *= scale;
            m.p01 *= scale;
            m.p11 *= scale;
        }
    }

    // Moves to the best point that keeps predictions positive and increasing.
    // The scheduler's capacity search relies on both.
    static void constrain(OnlineModelState& m) {
        if (m.intercept < 0.0) {
            m.slope -= m.intercept * m.p01 / m.p00;
            m.intercept = 0.0;
        }

        if (m.slope < kMinSlope) {
            m.intercept = std::max(
                0.0,
                m.intercept + (kMinSlope - m.slope) * m.p01 / m.p11);
            m.slope = kMinSlope;
        }
    }

public:
    DeviceCorrection() = default;

    explicit DeviceCorrection(const State& restored) : state_(restored) {
        OnlineLinearModel validated(restored.model);

        if (!std::isfinite(restored.variance) || restored.variance < 0.0) {
            throw std::invalid_argument("Invalid correction variance");
        }
    }

    TimingCorrection coefficients() const {
        return {state_.model.intercept, state_.model.slope};
    }

    double predict(double baseline_ms) const {
        return coefficients().apply(baseline_ms);
    }

    // Older knowledge counts for less against the next observation.
    void age(double amount) {
        if (state_.model.observations == 0 || amount <= 0.0) {
            return;
        }

        state_.model.p00 += amount;
        state_.model.p11 += amount;
        limit_covariance(state_.model);
    }

    bool observe(double baseline_ms, double actual_ms) {
        if (!std::isfinite(baseline_ms) || baseline_ms <= 0.0 ||
            !std::isfinite(actual_ms) || actual_ms <= 0.0) {
            throw std::invalid_argument("Invalid correction observation");
        }

        const double residual =
            (actual_ms - predict(baseline_ms)) / baseline_ms;

        // One stall must not move the model far. A second surprise in the
        // same direction is a change: it counts in full, and what was known
        // before counts for less.
        const double bound =
            std::max(kMinimumBound, 3.0 * relative_deviation());
        const int surprise =
            std::abs(residual) > bound ? (residual > 0.0 ? 1 : -1) : 0;
        const bool changed = surprise != 0 && surprise == surprise_;
        const double bounded =
            changed ? residual : std::clamp(residual, -bound, bound);

        surprise_ = surprise;

        if (changed) {
            age(kMaxCovariance);
        }

        auto next = rls_step(
            state_.model, 1.0 / baseline_ms, 1.0, bounded);

        if (!next) {
            return false;
        }

        limit_covariance(*next);
        constrain(*next);
        ++next->observations;

        const double spread = std::clamp(bounded, -1.0, 1.0);

        State candidate{*next, (1.0 - kVarianceRate) *
            (state_.variance + kVarianceRate * spread * spread)};

        try {
            state_ = DeviceCorrection(candidate).state_;
        } catch (const std::invalid_argument&) {
            return false;
        }

        return true;
    }

    double relative_deviation() const { return std::sqrt(state_.variance); }
    std::uint64_t observations() const { return state_.model.observations; }
    const State& state() const { return state_; }
};

// Keeps exploration and checkpoints to a share of the useful work done so far.
// Exploring may overdraw it once, and then waits until the debt is repaid.
class OverheadBudget {
private:
    double share_;
    double work_ms_ = 0.0;
    double spent_ms_ = 0.0;

public:
    explicit OverheadBudget(double share) : share_(share) {
        if (!std::isfinite(share) || share < 0.0 || share > 1.0) {
            throw std::invalid_argument("Invalid overhead budget");
        }
    }

    void add_work(double ms) { work_ms_ += ms; }
    void spend(double ms) { spent_ms_ += ms; }

    bool allows(double cost_ms) const {
        return spent_ms_ + cost_ms <= share_ * work_ms_;
    }

    double spent_ms() const { return spent_ms_; }
};

// Which devices of a node ran a task.
enum class NodeUse : std::size_t { CPU_ALONE, GPU_ALONE, BOTH };

inline NodeUse node_use(std::uint64_t cpu_n, std::uint64_t gpu_n) {
    if (cpu_n + gpu_n == 0) {
        throw std::invalid_argument("Idle node has no use");
    }

    return cpu_n && gpu_n ? NodeUse::BOTH
         : cpu_n ? NodeUse::CPU_ALONE : NodeUse::GPU_ALONE;
}

// Updates one node's contention model from the tasks it runs.
//
// Each device has one correction for running alone and another for running
// together with the node's other device, so contention never leaks into the
// isolated estimates. The residuals become a sliding window: they carry
// dispatch and network cost, which change fastest.
class NodeLearner {
private:
    static constexpr std::size_t kMaxResiduals = 64;
    static constexpr std::size_t kMinResiduals = 16;
    static constexpr std::uint64_t kResidualRuns = 200;
    static constexpr double kAgePerRun = 0.001;

    std::array<std::array<DeviceCorrection, 2>, 2> corrections_{};
    std::array<std::uint64_t, 3> last_run_{};
    std::vector<std::uint64_t> residual_runs_;
    double lowest_residual_ = 0.0;
    bool stalled_ = false;

    void observe_residual(
        NodeContentionModel& model, double value, std::uint64_t run
    ) {
        auto& window = model.residual_ms;
        lowest_residual_ = window.empty()
            ? value : std::min(lowest_residual_, value);

        // A single stall is limited so that it cannot price the node out.
        // A second one in a row is congestion and counts in full.
        if (window.size() >= 8) {
            const auto current = calculate_statistics(window);
            const double limit = current.mean +
                std::max(5.0, 3.0 * current.standard_deviation);
            const bool stalled = value > limit;

            if (stalled && !stalled_) {
                value = limit;
            }

            stalled_ = stalled;
        }

        window.push_back(value);
        residual_runs_.push_back(run);

        std::size_t drop = 0;

        while (window.size() - drop > kMaxResiduals ||
               (window.size() - drop > kMinResiduals &&
                run > residual_runs_[drop] + kResidualRuns)) {
            ++drop;
        }

        window.erase(window.begin(), window.begin() + drop);
        residual_runs_.erase(
            residual_runs_.begin(), residual_runs_.begin() + drop);
    }

public:
    // Starts from a calibrated model. Its residuals are thinned evenly,
    // because they cycle through the calibrated configurations.
    void adopt(NodeContentionModel& model, std::uint64_t run) {
        auto& window = model.residual_ms;

        if (window.empty()) {
            throw std::invalid_argument("Model has no residuals");
        }

        lowest_residual_ = *std::min_element(window.begin(), window.end());

        if (window.size() > kMaxResiduals) {
            std::vector<double> kept;

            for (std::size_t i = 0; i < kMaxResiduals; ++i) {
                kept.push_back(window[i * window.size() / kMaxResiduals]);
            }

            window = std::move(kept);
        }

        residual_runs_.assign(window.size(), run);
        last_run_.fill(run);
        stalled_ = false;
        apply(model);
    }

    // Forgets the network and dispatch cost, and trusts the corrections less.
    // For a node that was out of sight. Observe it before scheduling on it.
    void reopen(NodeContentionModel& model) {
        model.residual_ms.clear();
        residual_runs_.clear();
        stalled_ = false;

        for (auto& device : corrections_) {
            for (auto& correction : device) {
                correction.age(1.0);
            }
        }
    }

    void observe(NodeContentionModel& model, const NodeSample& sample,
                 std::uint64_t run) {
        const auto cpu_n = sample.cpu_iterations;
        const auto gpu_n = sample.gpu_iterations;
        auto& last_run =
            last_run_[static_cast<std::size_t>(node_use(cpu_n, gpu_n))];
        const bool shared = cpu_n && gpu_n;
        const double age = run > last_run
            ? kAgePerRun * static_cast<double>(run - last_run) : 0.0;

        auto learn = [&](DeviceCorrection& correction,
                         double baseline, double actual) {
            // A share too short for the clock carries no information.
            if (baseline > 0.0 && actual > 0.0) {
                correction.age(age);
                correction.observe(baseline, actual);
            }
        };

        if (cpu_n) {
            learn(corrections_[0][shared],
                  model.cpu_baseline(cpu_n), sample.cpu_ms);
        }
        if (gpu_n) {
            learn(corrections_[1][shared],
                  model.gpu_baseline(cpu_n, gpu_n), sample.gpu_ms);
        }

        last_run = std::max(last_run, run);
        apply(model);
        observe_residual(
            model, sample.wall_ms - model.predict(cpu_n, gpu_n), run);
    }

    void apply(NodeContentionModel& model) const {
        for (std::size_t gpu = 0; gpu < 2; ++gpu) {
            for (std::size_t shared = 0; shared < 2; ++shared) {
                model.corrections[gpu][shared] =
                    corrections_[gpu][shared].coefficients();
            }
        }
    }

    const DeviceCorrection& correction(bool gpu, bool shared) const {
        return corrections_[gpu][shared];
    }

    void restore(bool gpu, bool shared, const DeviceCorrection& correction) {
        corrections_[gpu][shared] = correction;
    }

    std::uint64_t last_run(NodeUse use) const {
        return last_run_[static_cast<std::size_t>(use)];
    }

    // Fastest dispatch and network cost seen, even if congested since.
    double lowest_residual() const { return lowest_residual_; }
};

// A node's calibration with everything learned since. Corrections only mean
// something against the calibration they were learned from, so both are
// stored in one file.
struct NodeEstimate {
    std::string configuration;
    std::uint64_t calibrated_at = 0;

    NodeContentionModel model;
    NodeLearner learner;
};

inline std::filesystem::path node_estimate_path(
    const std::string& directory, const std::string& configuration
) {
    std::ostringstream name;
    name << "heterogeneous_" << std::hex
         << hash_configuration(configuration) << ".node";
    return std::filesystem::path(directory) / name.str();
}

inline void save_node_estimate(
    const NodeEstimate& node, const std::string& directory
) {
    std::filesystem::create_directories(directory);

    const auto path = node_estimate_path(directory, node.configuration);
    const auto temporary = path.string() + ".tmp";
    std::ofstream out(temporary);

    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "DSCHED_NODE 1\n" << std::quoted(node.configuration) << '\n'
        << node.calibrated_at << '\n';

    for (const auto* device : {&node.model.cpu, &node.model.gpu}) {
        if (!*device) {
            out << "0\n";
            continue;
        }

        const auto& points = (*device)->points();
        out << points.size() << ' ' << std::quoted((*device)->device()) << ' '
            << (*device)->backend() << ' ' << (*device)->remote();

        for (const auto& point : points) {
            out << ' ' << point.iterations << ' ' << point.execution_ms;
        }

        out << '\n';
    }

    out << node.model.gpu_wait << '\n' << node.model.residual_ms.size();

    for (double value : node.model.residual_ms) {
        out << ' ' << value;
    }

    out << '\n';

    for (bool gpu : {false, true}) {
        for (bool shared : {false, true}) {
            const auto& state = node.learner.correction(gpu, shared).state();
            write_online_state(out, state.model);
            out << state.variance << '\n';
        }
    }

    out.close();

    if (!out) {
        throw std::runtime_error("Node estimate write failed");
    }

    std::filesystem::rename(temporary, path);
}

// Anything missing, unreadable, foreign or expired yields nothing, and the
// caller calibrates again.
inline std::optional<NodeEstimate> load_node_estimate(
    const std::string& configuration, const std::string& directory
) {
    try {
        std::ifstream in(node_estimate_path(directory, configuration));
        in.exceptions(std::ios::failbit | std::ios::badbit);

        NodeEstimate node;
        std::string magic;
        int version = 0;

        in >> magic >> version >> std::quoted(node.configuration)
           >> node.calibrated_at;

        ModelMetadata age{};
        age.trained_at = node.calibrated_at;

        if (magic != "DSCHED_NODE" || version != 1 ||
            node.configuration != configuration || !model_is_fresh(age)) {
            return std::nullopt;
        }

        for (auto* device : {&node.model.cpu, &node.model.gpu}) {
            std::size_t count = 0;
            in >> count;

            if (count == 0) {
                continue;
            }
            if (count > 1000) {
                return std::nullopt;
            }

            std::string name, backend;
            bool remote = false;
            in >> std::quoted(name) >> backend >> remote;

            std::vector<PerformancePoint> points(count);

            for (auto& point : points) {
                in >> point.iterations >> point.execution_ms;
            }

            device->emplace(DevicePerformanceModel(name, backend, points),
                            PredictionModel::PIECEWISE, remote);
        }

        std::size_t count = 0;
        in >> node.model.gpu_wait >> count;

        if (!std::isfinite(node.model.gpu_wait) || node.model.gpu_wait < 0 ||
            count == 0 || count > 100000) {
            return std::nullopt;
        }

        node.model.residual_ms.resize(count);

        for (auto& value : node.model.residual_ms) {
            in >> value;

            if (!std::isfinite(value)) {
                return std::nullopt;
            }
        }

        for (bool gpu : {false, true}) {
            for (bool shared : {false, true}) {
                DeviceCorrection::State state;
                state.model = read_online_state(in);
                in >> state.variance;
                node.learner.restore(gpu, shared, DeviceCorrection(state));
            }
        }

        in.exceptions(std::ios::goodbit);
        std::string trailing;

        if (in >> trailing) {
            return std::nullopt;
        }

        return node;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}
