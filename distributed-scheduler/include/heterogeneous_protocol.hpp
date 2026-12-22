#pragma once

#include "protocol.hpp"

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include <string>

constexpr uint32_t HETEROGENEOUS_PROTOCOL_VERSION = 1;

constexpr uint32_t MAX_DEVICE_CAPABILITIES = 16;

constexpr uint64_t MAX_HETEROGENEOUS_ITERATIONS =
    1000000000ULL;

constexpr std::size_t HETEROGENEOUS_TASK_SIZE = 40;
constexpr std::size_t HETEROGENEOUS_RESULT_SIZE = 48;

enum class ComputeBackend : uint32_t {
    CPU = 1,
    CUDA = 2,
    OPENCL = 3
};

enum class NodeExecutionMode : uint32_t {
    CPU_ONLY = 1,
    GPU_ONLY = 2,
    CONCURRENT = 3
};

struct DeviceCapability {
    ComputeBackend backend;
    std::string name;

    uint32_t compute_units;
    uint64_t memory_bytes;

    bool available;
};

struct NodeCapabilities {
    uint32_t protocol_version =
        HETEROGENEOUS_PROTOCOL_VERSION;

    std::string hostname;

    std::vector<DeviceCapability> devices;
};

struct HeterogeneousTask {
    uint64_t id;

    TaskType type;

    uint64_t start;
    uint64_t end;

    uint64_t cpu_iterations;

    ComputeBackend gpu_backend;
};

struct HeterogeneousTaskResult {
    uint64_t task_id;
    uint64_t result;

    uint64_t cpu_execution_ns;
    uint64_t gpu_execution_ns;
    uint64_t gpu_kernel_ns;

    uint64_t total_execution_ns;
};

inline bool valid_backend(ComputeBackend backend) {
    return backend == ComputeBackend::CPU ||
           backend == ComputeBackend::CUDA ||
           backend == ComputeBackend::OPENCL;
}

inline const char* backend_name(
    ComputeBackend backend
) {
    switch (backend) {
        case ComputeBackend::CPU:
            return "CPU";

        case ComputeBackend::CUDA:
            return "CUDA";

        case ComputeBackend::OPENCL:
            return "OpenCL";

        default:
            return "UNKNOWN";
    }
}

inline const char* node_execution_mode_name(
    NodeExecutionMode mode
) {
    switch (mode) {
        case NodeExecutionMode::CPU_ONLY:
            return "CPU_ONLY";

        case NodeExecutionMode::GPU_ONLY:
            return "GPU_ONLY";

        case NodeExecutionMode::CONCURRENT:
            return "CONCURRENT";

        default:
            return "UNKNOWN";
    }
}

inline void validate_device_capability(
    const DeviceCapability& device
) {
    if (!valid_backend(device.backend)) {
        throw std::invalid_argument(
            "Invalid device backend"
        );
    }

    if (device.name.empty() ||
        device.name.size() > MAX_STRING_SIZE) {
        throw std::invalid_argument(
            "Invalid device name"
        );
    }

    if (device.available &&
        device.compute_units == 0) {
        throw std::invalid_argument(
            "Available device has no compute units"
        );
    }
}

inline void validate_node_capabilities(
    const NodeCapabilities& capabilities
) {
    if (capabilities.protocol_version !=
        HETEROGENEOUS_PROTOCOL_VERSION) {
        throw std::invalid_argument(
            "Unsupported protocol version"
        );
    }

    if (capabilities.hostname.empty() ||
        capabilities.hostname.size() >
            MAX_STRING_SIZE) {
        throw std::invalid_argument(
            "Invalid hostname"
        );
    }

    if (capabilities.devices.empty() ||
        capabilities.devices.size() >
            MAX_DEVICE_CAPABILITIES) {
        throw std::invalid_argument(
            "Invalid device count"
        );
    }

    bool cpu_found = false;
    bool cuda_found = false;
    bool opencl_found = false;

    for (const auto& device :
         capabilities.devices) {

        validate_device_capability(device);

        bool* seen = nullptr;

        switch (device.backend) {
            case ComputeBackend::CPU:
                seen = &cpu_found;
                break;

            case ComputeBackend::CUDA:
                seen = &cuda_found;
                break;

            case ComputeBackend::OPENCL:
                seen = &opencl_found;
                break;

            default:
                throw std::invalid_argument(
                    "Unknown backend"
                );
        }

        if (*seen) {
            throw std::invalid_argument(
                "Duplicate backend capability"
            );
        }

        *seen = true;
    }

    if (!cpu_found) {
        throw std::invalid_argument(
            "Missing CPU capability"
        );
    }
}

inline std::vector<uint8_t>
serialize_node_capabilities(
    const NodeCapabilities& capabilities
) {
    validate_node_capabilities(capabilities);

    std::vector<uint8_t> buffer;

    write_u32(
        buffer,
        capabilities.protocol_version
    );

    write_string(
        buffer,
        capabilities.hostname
    );

    write_u32(
        buffer,
        static_cast<uint32_t>(
            capabilities.devices.size()
        )
    );

    for (const auto& device :
         capabilities.devices) {

        write_u32(
            buffer,
            static_cast<uint32_t>(
                device.backend
            )
        );

        write_string(buffer, device.name);

        write_u32(
            buffer,
            device.compute_units
        );

        write_u64(
            buffer,
            device.memory_bytes
        );

        write_u32(
            buffer,
            device.available ? 1U : 0U
        );
    }

    if (buffer.size() > MAX_PAYLOAD_SIZE) {
        throw std::invalid_argument(
            "Capability payload too large"
        );
    }

    return buffer;
}

inline NodeCapabilities
deserialize_node_capabilities(
    const std::vector<uint8_t>& buffer
) {
    if (buffer.size() > MAX_PAYLOAD_SIZE) {
        throw std::invalid_argument(
            "Capability payload too large"
        );
    }

    std::size_t offset = 0;

    NodeCapabilities capabilities{};

    capabilities.protocol_version =
        read_u32(buffer, offset);

    if (capabilities.protocol_version !=
        HETEROGENEOUS_PROTOCOL_VERSION) {
        throw std::invalid_argument(
            "Unsupported protocol version"
        );
    }

    capabilities.hostname =
        read_string(buffer, offset);

    uint32_t count =
        read_u32(buffer, offset);

    if (count == 0 ||
        count > MAX_DEVICE_CAPABILITIES) {
        throw std::invalid_argument(
            "Invalid device count"
        );
    }

    capabilities.devices.reserve(count);

    for (uint32_t i = 0; i < count; ++i) {
        DeviceCapability device{};

        device.backend =
            static_cast<ComputeBackend>(
                read_u32(buffer, offset)
            );

        device.name =
            read_string(buffer, offset);

        device.compute_units =
            read_u32(buffer, offset);

        device.memory_bytes =
            read_u64(buffer, offset);

        uint32_t availability =
            read_u32(buffer, offset);

        if (availability > 1) {
            throw std::invalid_argument(
                "Invalid availability flag"
            );
        }

        device.available =
            availability == 1;

        capabilities.devices.push_back(device);
    }

    if (offset != buffer.size()) {
        throw std::invalid_argument(
            "Trailing capability data"
        );
    }

    validate_node_capabilities(capabilities);

    return capabilities;
}

inline void validate_heterogeneous_task(
    const HeterogeneousTask& task
) {
    if (task.type != TaskType::SUM_RANGE) {
        throw std::invalid_argument(
            "Unsupported task type"
        );
    }

    if (task.start > task.end ||
        task.end > MAX_HETEROGENEOUS_ITERATIONS) {
        throw std::invalid_argument(
            "Invalid task range"
        );
    }

    uint64_t iterations =
        task.end - task.start + 1;

    if (iterations >
        MAX_HETEROGENEOUS_ITERATIONS) {
        throw std::invalid_argument(
            "Task exceeds iteration limit"
        );
    }

    if (task.cpu_iterations > iterations) {
        throw std::invalid_argument(
            "Invalid CPU allocation"
        );
    }

    if (!valid_backend(task.gpu_backend)) {
        throw std::invalid_argument(
            "Invalid GPU backend"
        );
    }

    if (task.cpu_iterations == iterations) {
        if (task.gpu_backend !=
            ComputeBackend::CPU) {
            throw std::invalid_argument(
                "CPU-only task must use CPU backend"
            );
        }
    } else {
        if (task.gpu_backend ==
            ComputeBackend::CPU) {
            throw std::invalid_argument(
                "GPU work requires GPU backend"
            );
        }
    }
}

inline uint64_t heterogeneous_iterations(
    const HeterogeneousTask& task
) {
    validate_heterogeneous_task(task);

    return task.end - task.start + 1;
}

inline uint64_t heterogeneous_gpu_iterations(
    const HeterogeneousTask& task
) {
    return heterogeneous_iterations(task)
        - task.cpu_iterations;
}

inline NodeExecutionMode execution_mode(
    const HeterogeneousTask& task
) {
    uint64_t iterations =
        heterogeneous_iterations(task);

    if (task.cpu_iterations == iterations) {
        return NodeExecutionMode::CPU_ONLY;
    }

    if (task.cpu_iterations == 0) {
        return NodeExecutionMode::GPU_ONLY;
    }

    return NodeExecutionMode::CONCURRENT;
}

inline std::vector<uint8_t>
serialize_heterogeneous_task(
    const HeterogeneousTask& task
) {
    validate_heterogeneous_task(task);

    std::vector<uint8_t> buffer;

    buffer.reserve(HETEROGENEOUS_TASK_SIZE);

    write_u64(buffer, task.id);

    write_u32(
        buffer,
        static_cast<uint32_t>(task.type)
    );

    write_u64(buffer, task.start);
    write_u64(buffer, task.end);
    write_u64(buffer, task.cpu_iterations);

    write_u32(
        buffer,
        static_cast<uint32_t>(
            task.gpu_backend
        )
    );

    return buffer;
}

inline HeterogeneousTask
deserialize_heterogeneous_task(
    const std::vector<uint8_t>& buffer
) {
    if (buffer.size() !=
        HETEROGENEOUS_TASK_SIZE) {
        throw std::invalid_argument(
            "Invalid heterogeneous task size"
        );
    }

    std::size_t offset = 0;

    HeterogeneousTask task{};

    task.id = read_u64(buffer, offset);

    task.type = static_cast<TaskType>(
        read_u32(buffer, offset)
    );

    task.start = read_u64(buffer, offset);
    task.end = read_u64(buffer, offset);

    task.cpu_iterations =
        read_u64(buffer, offset);

    task.gpu_backend =
        static_cast<ComputeBackend>(
            read_u32(buffer, offset)
        );

    validate_heterogeneous_task(task);

    return task;
}

inline void validate_heterogeneous_result(
    const HeterogeneousTaskResult& result
) {
    if (result.total_execution_ns == 0) {
        throw std::invalid_argument(
            "Invalid total execution time"
        );
    }

    if (result.gpu_kernel_ns >
        result.gpu_execution_ns) {
        throw std::invalid_argument(
            "GPU kernel exceeds execution time"
        );
    }

    if (result.cpu_execution_ns >
            result.total_execution_ns ||
        result.gpu_execution_ns >
            result.total_execution_ns) {
        throw std::invalid_argument(
            "Device time exceeds total time"
        );
    }
}

inline void validate_result_for_task(
    const HeterogeneousTask& task,
    const HeterogeneousTaskResult& result
) {
    validate_heterogeneous_task(task);
    validate_heterogeneous_result(result);

    if (result.task_id != task.id) {
        throw std::invalid_argument(
            "Task ID mismatch"
        );
    }

    uint64_t iterations =
        heterogeneous_iterations(task);

    uint64_t expected =
        iterations *
        (task.start + task.end) / 2;

    if (result.result != expected) {
        throw std::invalid_argument(
            "Incorrect task result"
        );
    }

    uint64_t gpu_iterations =
        heterogeneous_gpu_iterations(task);

    if (task.cpu_iterations == 0 &&
        result.cpu_execution_ns != 0) {
        throw std::invalid_argument(
            "Unexpected CPU execution time"
        );
    }

    if (task.cpu_iterations > 0 &&
        result.cpu_execution_ns == 0) {
        throw std::invalid_argument(
            "Missing CPU execution time"
        );
    }

    if (gpu_iterations == 0 &&
        (result.gpu_execution_ns != 0 ||
         result.gpu_kernel_ns != 0)) {
        throw std::invalid_argument(
            "Unexpected GPU execution time"
        );
    }

    if (gpu_iterations > 0 &&
        result.gpu_execution_ns == 0) {
        throw std::invalid_argument(
            "Missing GPU execution time"
        );
    }
}

inline std::vector<uint8_t>
serialize_heterogeneous_result(
    const HeterogeneousTaskResult& result
) {
    validate_heterogeneous_result(result);

    std::vector<uint8_t> buffer;

    buffer.reserve(HETEROGENEOUS_RESULT_SIZE);

    write_u64(buffer, result.task_id);
    write_u64(buffer, result.result);

    write_u64(
        buffer,
        result.cpu_execution_ns
    );

    write_u64(
        buffer,
        result.gpu_execution_ns
    );

    write_u64(
        buffer,
        result.gpu_kernel_ns
    );

    write_u64(
        buffer,
        result.total_execution_ns
    );

    return buffer;
}

inline HeterogeneousTaskResult
deserialize_heterogeneous_result(
    const std::vector<uint8_t>& buffer
) {
    if (buffer.size() !=
        HETEROGENEOUS_RESULT_SIZE) {
        throw std::invalid_argument(
            "Invalid heterogeneous result size"
        );
    }

    std::size_t offset = 0;

    HeterogeneousTaskResult result{};

    result.task_id =
        read_u64(buffer, offset);

    result.result =
        read_u64(buffer, offset);

    result.cpu_execution_ns =
        read_u64(buffer, offset);

    result.gpu_execution_ns =
        read_u64(buffer, offset);

    result.gpu_kernel_ns =
        read_u64(buffer, offset);

    result.total_execution_ns =
        read_u64(buffer, offset);

    validate_heterogeneous_result(result);

    return result;
}
