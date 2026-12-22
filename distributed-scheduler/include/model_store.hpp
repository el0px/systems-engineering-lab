#pragma once

#include "performance_model.hpp"
#include "model_scheduler.hpp"

#include <fstream>
#include <iomanip>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <limits>

inline void write_linear_model(
    std::ostream& out,
    const LinearModel& model
) {
    out << model.slope << ' '
        << model.intercept << ' '
        << model.r_squared << ' '
        << model.rmse << ' '
        << model.sample_count << '\n';
}

inline LinearModel read_linear_model(
    std::istream& in
) {
    LinearModel model{};

    if (!(in >> model.slope
             >> model.intercept
             >> model.r_squared
             >> model.rmse
             >> model.sample_count)) {
        throw std::runtime_error(
            "Invalid stored linear model"
        );
    }

    validate_model(model);

    if (!std::isfinite(model.r_squared) ||
        !std::isfinite(model.rmse) ||
        model.rmse < 0.0 ||
        model.sample_count < 2) {
        throw std::runtime_error(
            "Invalid model statistics"
        );
    }

    return model;
}

inline void save_performance_model(
    const ClusterPerformanceModel& model,
    const std::string& filename
) {
    validate_model(model.local_model);
    validate_model(model.remote_model);

    std::filesystem::path path(filename);

    if (path.has_parent_path()) {
        std::filesystem::create_directories(
            path.parent_path()
        );
    }

    std::string temporary = filename + ".tmp";

    std::ofstream out(temporary);

    if (!out) {
        throw std::runtime_error(
            "Cannot create model file"
        );
    }

    out << std::setprecision(
        std::numeric_limits<double>::max_digits10
    );

    // File format identifier and version.
    out << "DSCHED_MODEL 1\n";

    write_linear_model(out, model.local_model);
    write_linear_model(out, model.remote_model);

    const auto& stats = model.overhead;

    out << stats.minimum << ' '
        << stats.maximum << ' '
        << stats.mean << ' '
        << stats.median << ' '
        << stats.p95 << ' '
        << stats.standard_deviation << ' '
        << stats.sample_count << '\n';

    out.close();

    if (!out) {
        throw std::runtime_error(
            "Failed to write model"
        );
    }

    std::filesystem::rename(
        temporary,
        filename
    );
}

inline ClusterPerformanceModel load_performance_model(
    const std::string& filename
) {
    std::ifstream in(filename);

    if (!in) {
        throw std::runtime_error(
            "Cannot open model file"
        );
    }

    std::string magic;
    int version = 0;

    if (!(in >> magic >> version) ||
        magic != "DSCHED_MODEL" ||
        version != 1) {
        throw std::runtime_error(
            "Unsupported model format"
        );
    }

    ClusterPerformanceModel model{};

    model.local_model = read_linear_model(in);
    model.remote_model = read_linear_model(in);

    auto& stats = model.overhead;

    if (!(in >> stats.minimum
             >> stats.maximum
             >> stats.mean
             >> stats.median
             >> stats.p95
             >> stats.standard_deviation
             >> stats.sample_count)) {
        throw std::runtime_error(
            "Invalid overhead statistics"
        );
    }

    for (double value : {
        stats.minimum,
        stats.maximum,
        stats.mean,
        stats.median,
        stats.p95,
        stats.standard_deviation
    }) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::runtime_error(
                "Invalid overhead value"
            );
        }
    }

    if (stats.sample_count == 0 ||
        stats.minimum > stats.median ||
        stats.median > stats.p95 ||
        stats.p95 > stats.maximum ||
        stats.mean < stats.minimum ||
        stats.mean > stats.maximum) {
        throw std::runtime_error(
            "Inconsistent overhead statistics"
        );
    }

    std::string trailing;

    if (in >> trailing) {
        throw std::runtime_error(
            "Unexpected model file contents"
        );
    }

    return model;
}
