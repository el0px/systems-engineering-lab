#pragma once

#include "hardware.hpp"
#include "protocol.hpp"

#include <string>
#include <cstdint>
#include <chrono>

struct ModelMetadata {
    std::string local_hostname;
    std::string remote_hostname;

    std::string local_cpu;
    std::string remote_cpu;

    uint32_t local_threads;
    uint32_t remote_threads;

    uint32_t task_type;
    uint64_t trained_at;
};

inline uint64_t current_timestamp() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<
            std::chrono::seconds
        >(
            std::chrono::system_clock::now()
                .time_since_epoch()
        ).count()
    );
}

inline ModelMetadata create_model_metadata(
    const HardwareInfo& local,
    const HardwareInfo& remote,
    TaskType task_type
) {
    return ModelMetadata{
        local.hostname,
        remote.hostname,
        local.cpu_model,
        remote.cpu_model,
        local.pool_threads,
        remote.pool_threads,
        static_cast<uint32_t>(task_type),
        current_timestamp()
    };
}

inline bool configurations_match(
    const ModelMetadata& stored,
    const ModelMetadata& current
) {
    return
        stored.local_hostname ==
            current.local_hostname &&

        stored.remote_hostname ==
            current.remote_hostname &&

        stored.local_cpu ==
            current.local_cpu &&

        stored.remote_cpu ==
            current.remote_cpu &&

        stored.local_threads ==
            current.local_threads &&

        stored.remote_threads ==
            current.remote_threads &&

        stored.task_type ==
            current.task_type;
}

inline bool model_is_fresh(
    const ModelMetadata& metadata,
    uint64_t maximum_age_seconds = 86400
) {
    uint64_t now = current_timestamp();

    if (metadata.trained_at == 0 ||
        metadata.trained_at > now) {
        return false;
    }

    return now - metadata.trained_at
        <= maximum_age_seconds;
}

inline bool cache_is_valid(
    const ModelMetadata& stored,
    const ModelMetadata& current,
    uint64_t maximum_age_seconds = 86400
) {
    return configurations_match(
        stored,
        current
    ) && model_is_fresh(
        stored,
        maximum_age_seconds
    );
}
