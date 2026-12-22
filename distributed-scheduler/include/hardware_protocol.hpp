#pragma once

#include "hardware.hpp"
#include "protocol.hpp"

#include <vector>
#include <cstdint>
#include <stdexcept>

inline std::vector<uint8_t> serialize_hardware(
    const HardwareInfo& info
) {
    std::vector<uint8_t> buffer;

    write_string(buffer, info.hostname);
    write_string(buffer, info.cpu_model);

    write_u32(buffer, info.logical_threads);
    write_u32(buffer, info.pool_threads);

    write_u64(buffer, info.total_memory_bytes);
    write_u64(buffer, info.available_memory_bytes);

    return buffer;
}

inline HardwareInfo deserialize_hardware(
    const std::vector<uint8_t>& buffer
) {
    HardwareInfo info{};

    std::size_t offset = 0;

    info.hostname =
        read_string(buffer, offset);

    info.cpu_model =
        read_string(buffer, offset);

    info.logical_threads =
        read_u32(buffer, offset);

    info.pool_threads =
        read_u32(buffer, offset);

    info.total_memory_bytes =
        read_u64(buffer, offset);

    info.available_memory_bytes =
        read_u64(buffer, offset);

    if (offset != buffer.size()) {
        throw std::invalid_argument(
            "Unexpected hardware payload data"
        );
    }

    return info;
}
