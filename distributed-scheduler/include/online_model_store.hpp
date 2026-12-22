#pragma once

#include "online_learning.hpp"
#include "online_latency.hpp"
#include "model_cache.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

struct ClusterLearningState {
    OnlineModelState local;
    OnlineModelState remote;

    OnlineLatencyState latency{
        4.5, 0.25, 0.15, 0
    };
};

inline void write_online_state(
    std::ostream& out,
    const OnlineModelState& state
) {
    out << state.intercept << ' '
        << state.slope << ' '
        << state.p00 << ' '
        << state.p01 << ' '
        << state.p11 << ' '
        << state.forgetting_factor << ' '
        << state.observations << '\n';
}

inline OnlineModelState read_online_state(
    std::istream& in
) {
    OnlineModelState state{};

    if (!(in
        >> state.intercept
        >> state.slope
        >> state.p00
        >> state.p01
        >> state.p11
        >> state.forgetting_factor
        >> state.observations)) {

        throw std::runtime_error(
            "Invalid online learning state"
        );
    }

    OnlineLinearModel validated(state);

    return validated.snapshot();
}

inline void write_latency_state(
    std::ostream& out,
    const OnlineLatencyState& state
) {
    out << state.mean_ms << ' '
        << state.variance_ms2 << ' '
        << state.alpha << ' '
        << state.observations << '\n';
}

inline OnlineLatencyState read_latency_state(
    std::istream& in
) {
    OnlineLatencyState state{};

    if (!(in
        >> state.mean_ms
        >> state.variance_ms2
        >> state.alpha
        >> state.observations)) {

        throw std::runtime_error(
            "Invalid latency learning state"
        );
    }

    OnlineLatencyModel validated(state);

    return validated.snapshot();
}

inline std::filesystem::path learning_state_path(
    const ModelMetadata& metadata,
    const std::string& directory = "models"
) {
    return cache_path(
        metadata,
        directory
    ).string() + ".rls";
}

inline void save_learning_state(
    const ClusterLearningState& state,
    const ModelMetadata& metadata,
    const std::string& directory = "models"
) {
    OnlineLinearModel local(state.local);
    OnlineLinearModel remote(state.remote);
    OnlineLatencyModel latency(state.latency);

    std::filesystem::create_directories(
        directory
    );

    auto path = learning_state_path(
        metadata,
        directory
    );

    auto temporary =
        path.string() + ".tmp";

    std::ofstream out(temporary);

    if (!out) {
        throw std::runtime_error(
            "Cannot create learning state file"
        );
    }

    out << std::setprecision(
        std::numeric_limits<double>::max_digits10
    );

    out << "DSCHED_RLS 2\n";

    out << std::quoted(
        configuration_key(metadata)
    ) << '\n';

    out << metadata.trained_at << '\n';

    write_online_state(
        out,
        local.snapshot()
    );

    write_online_state(
        out,
        remote.snapshot()
    );

    write_latency_state(
        out,
        latency.snapshot()
    );

    out.close();

    if (!out) {
        throw std::runtime_error(
            "Learning state write failed"
        );
    }

    std::filesystem::rename(
        temporary,
        path
    );
}

inline std::optional<ClusterLearningState>
load_learning_state(
    const ModelMetadata& metadata,
    const std::string& directory = "models"
) {
    try {
        auto path = learning_state_path(
            metadata,
            directory
        );

        std::ifstream in(path);

        if (!in) {
            return std::nullopt;
        }

        std::string magic;
        int version = 0;

        if (!(in >> magic >> version) ||
            magic != "DSCHED_RLS" ||
            version != 2) {

            return std::nullopt;
        }

        std::string stored_configuration;
        uint64_t trained_at = 0;

        if (!(in
            >> std::quoted(stored_configuration)
            >> trained_at)) {

            return std::nullopt;
        }

        if (stored_configuration !=
                configuration_key(metadata) ||
            trained_at != metadata.trained_at) {

            return std::nullopt;
        }

        ClusterLearningState state{
            read_online_state(in),
            read_online_state(in),
            read_latency_state(in)
        };

        std::string trailing;

        if (in >> trailing) {
            return std::nullopt;
        }

        return state;

    } catch (const std::exception&) {
        return std::nullopt;
    }
}
