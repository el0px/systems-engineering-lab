#pragma once

#include "model_scheduler.hpp"

#include <cstdint>
#include <string>
#include <stdexcept>

struct ControllerOptions {
    uint64_t iterations = 1000000000ULL;
    uint32_t local_threads = 16;

    uint64_t runs = 1;
    uint64_t checkpoint_every = 100;
    uint64_t probe_every = 25;

    bool static_mode = false;
    bool benchmark = false;
    bool recalibrate = false;
    bool reset_learning = false;
    bool mixed = false;
    // Neither set by the user: heterogeneous with learning.
    bool cpu_only = false;
    bool heterogeneous = false;
    bool compare = false;
    bool contention_aware = false;
    bool learn = false;

    LatencyPolicy policy =
        LatencyPolicy::MEDIAN;
};

inline uint64_t parse_unsigned(
    const std::string& value
) {
    if (value.empty() ||
        value.find_first_not_of("0123456789")
            != std::string::npos) {

        throw std::invalid_argument(
            "Invalid unsigned integer: " + value
        );
    }

    return std::stoull(value);
}

inline ControllerOptions parse_options(
    int argc,
    char* argv[]
) {
    ControllerOptions options;

    int index = 1;

    if (index < argc &&
        std::string(argv[index]).rfind("--", 0) != 0) {

        options.iterations =
            parse_unsigned(argv[index++]);
    }

    if (index < argc &&
        std::string(argv[index]).rfind("--", 0) != 0) {

        auto threads =
            parse_unsigned(argv[index++]);

        if (threads == 0 || threads > 256) {
            throw std::invalid_argument(
                "Invalid thread count"
            );
        }

        options.local_threads =
            static_cast<uint32_t>(threads);
    }

    auto next_value = [&](const std::string& flag) {
        if (index >= argc) {
            throw std::invalid_argument(
                "Missing value for " + flag
            );
        }

        return parse_unsigned(argv[index++]);
    };

    while (index < argc) {
        std::string flag = argv[index++];

        if (flag == "--runs") {
            options.runs = next_value(flag);

        } else if (flag == "--checkpoint-every") {
            options.checkpoint_every =
                next_value(flag);

        } else if (flag == "--probe-every") {
            options.probe_every =
                next_value(flag);

        } else if (flag == "--static") {
            options.static_mode = true;

        } else if (flag == "--benchmark") {
            options.benchmark = true;

        } else if (flag == "--recalibrate") {
            options.recalibrate = true;

        } else if (flag == "--reset-learning") {
            options.reset_learning = true;

        } else if (flag == "--mixed") {
            options.mixed = true;

        } else if (flag == "--cpu-only") {
            options.cpu_only = true;

        } else if (flag == "--heterogeneous") {
            options.heterogeneous = true;

        } else if (flag == "--compare") {
            options.compare = true;

        } else if (flag == "--contention-aware") {
            options.contention_aware = true;

        } else if (flag == "--learn") {
            // Learning corrects the contention model.
            options.learn = true;
            options.contention_aware = true;

        } else if (flag == "--p95") {
            options.policy = LatencyPolicy::P95;

        } else {
            throw std::invalid_argument(
                "Unknown option: " + flag
            );
        }
    }

    if (options.iterations == 0 ||
        options.iterations > 1000000000ULL) {

        throw std::invalid_argument(
            "Iterations must be between 1 and 1B"
        );
    }

    if (options.runs == 0 ||
        options.runs > 1000000ULL) {

        throw std::invalid_argument(
            "Runs must be between 1 and 1M"
        );
    }

    if (options.checkpoint_every == 0) {
        throw std::invalid_argument(
            "Checkpoint interval cannot be zero"
        );
    }

    if (options.static_mode &&
        options.reset_learning) {

        throw std::invalid_argument(
            "Cannot reset learning in static mode"
        );
    }

    if (options.cpu_only &&
        (options.heterogeneous ||
         options.contention_aware ||
         options.compare)) {

        throw std::invalid_argument(
            "--cpu-only cannot be combined with "
            "--heterogeneous, --contention-aware, "
            "--learn or --compare"
        );
    }

    // Static scheduling exists only in the CPU runtime.
    if (options.static_mode && !options.heterogeneous &&
        !options.contention_aware && !options.compare) {
        options.cpu_only = true;
    }

    // --heterogeneous or --contention-aware on their own
    // select the variants that do not learn.
    if (!options.cpu_only) {
        if (!options.heterogeneous &&
            !options.contention_aware) {
            options.learn = true;
            options.contention_aware = true;
        }

        options.heterogeneous = true;
    }

    // Without --learn, heterogeneous mode has no saved
    // calibration or learning state to discard.
    if (options.heterogeneous &&
        (options.static_mode ||
         (!options.learn &&
          (options.recalibrate ||
           options.reset_learning)))) {

        throw std::invalid_argument(
            "--static needs --cpu-only. --recalibrate and "
            "--reset-learning need --cpu-only or --learn"
        );
    }

    if (options.compare && options.benchmark) {
        throw std::invalid_argument(
            "--compare replaces --benchmark"
        );
    }

    return options;
}
