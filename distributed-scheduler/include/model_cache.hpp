#pragma once

#include "model_metadata.hpp"
#include "model_store.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <cstdint>

inline std::string configuration_key(
    const ModelMetadata& metadata
) {
    std::ostringstream stream;

    stream
        << std::quoted(metadata.local_hostname) << ' '
        << std::quoted(metadata.remote_hostname) << ' '
        << std::quoted(metadata.local_cpu) << ' '
        << std::quoted(metadata.remote_cpu) << ' '
        << metadata.local_threads << ' '
        << metadata.remote_threads << ' '
        << metadata.task_type;

    return stream.str();
}

inline uint64_t hash_configuration(
    const std::string& configuration
) {
    // FNV-1a 64-bit hash.

    uint64_t hash = 14695981039346656037ULL;

    for (unsigned char byte : configuration) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }

    return hash;
}

inline std::filesystem::path cache_path(
    const ModelMetadata& metadata,
    const std::string& directory
) {
    std::ostringstream filename;

    filename << "model_"
             << std::hex
             << hash_configuration(
                 configuration_key(metadata)
             );

    return std::filesystem::path(directory)
        / filename.str();
}

inline void save_metadata(
    const ModelMetadata& metadata,
    const std::filesystem::path& filename
) {
    std::ofstream out(filename);

    if (!out) {
        throw std::runtime_error(
            "Cannot create metadata file"
        );
    }

    out << "DSCHED_METADATA 1\n";

    out << std::quoted(metadata.local_hostname)
        << '\n';

    out << std::quoted(metadata.remote_hostname)
        << '\n';

    out << std::quoted(metadata.local_cpu)
        << '\n';

    out << std::quoted(metadata.remote_cpu)
        << '\n';

    out << metadata.local_threads << ' '
        << metadata.remote_threads << ' '
        << metadata.task_type << ' '
        << metadata.trained_at << '\n';

    out.close();

    if (!out) {
        throw std::runtime_error(
            "Metadata write failed"
        );
    }
}

inline ModelMetadata load_metadata(
    const std::filesystem::path& filename
) {
    std::ifstream in(filename);

    if (!in) {
        throw std::runtime_error(
            "Cannot open metadata file"
        );
    }

    std::string magic;
    int version = 0;

    if (!(in >> magic >> version) ||
        magic != "DSCHED_METADATA" ||
        version != 1) {
        throw std::runtime_error(
            "Invalid metadata format"
        );
    }

    ModelMetadata metadata{};

    if (!(in
        >> std::quoted(metadata.local_hostname)
        >> std::quoted(metadata.remote_hostname)
        >> std::quoted(metadata.local_cpu)
        >> std::quoted(metadata.remote_cpu)
        >> metadata.local_threads
        >> metadata.remote_threads
        >> metadata.task_type
        >> metadata.trained_at)) {

        throw std::runtime_error(
            "Invalid metadata contents"
        );
    }

    std::string trailing;

    if (in >> trailing) {
        throw std::runtime_error(
            "Unexpected metadata contents"
        );
    }

    return metadata;
}

inline void save_cached_model(
    const ClusterPerformanceModel& model,
    const ModelMetadata& metadata,
    const std::string& directory = "models"
) {
    auto path = cache_path(
        metadata,
        directory
    );

    std::filesystem::create_directories(
        directory
    );

    std::string model_file =
        path.string() + ".dat";

    std::string metadata_file =
        path.string() + ".meta";

    // Invalidate the old cache before replacing it.
    std::filesystem::remove(metadata_file);

    save_performance_model(
        model,
        model_file
    );

    std::string temporary =
        metadata_file + ".tmp";

    save_metadata(metadata, temporary);

    std::filesystem::rename(
        temporary,
        metadata_file
    );
}

inline std::optional<ClusterPerformanceModel>
load_cached_model(
    const ModelMetadata& current,
    const std::string& directory = "models",
    uint64_t maximum_age_seconds = 86400
) {
    auto path = cache_path(
        current,
        directory
    );

    std::string model_file =
        path.string() + ".dat";

    std::string metadata_file =
        path.string() + ".meta";

    try {
        if (!std::filesystem::exists(model_file) ||
            !std::filesystem::exists(metadata_file)) {
            return std::nullopt;
        }

        auto stored =
            load_metadata(metadata_file);

        if (!cache_is_valid(
            stored,
            current,
            maximum_age_seconds
        )) {
            return std::nullopt;
        }

        return load_performance_model(
            model_file
        );

    } catch (const std::exception&) {
        return std::nullopt;
    }
}
