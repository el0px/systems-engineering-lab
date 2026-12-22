#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <string>

enum class TaskType : uint32_t {
    SUM_RANGE = 1
};

struct Task {
    uint64_t id;
    TaskType type;
    uint64_t start;
    uint64_t end;
};

struct TaskResult {
    uint64_t task_id;
    uint64_t result;
    uint64_t execution_time_ns;
};

inline void write_u64(
    std::vector<uint8_t>& buffer,
    uint64_t value
) {
    for (int i = 7; i >= 0; --i) {
        buffer.push_back(
            static_cast<uint8_t>(
                (value >> (i * 8)) & 0xFF
            )
        );
    }
}

inline void write_u32(
    std::vector<uint8_t>& buffer,
    uint32_t value
) {
    for (int i = 3; i >= 0; --i) {
        buffer.push_back(
            static_cast<uint8_t>(
                (value >> (i * 8)) & 0xFF
            )
        );
    }
}

inline uint64_t read_u64(
    const std::vector<uint8_t>& buffer,
    std::size_t& offset
) {
    if (offset > buffer.size() ||
        buffer.size() - offset < 8) {
        throw std::invalid_argument(
            "Truncated uint64"
        );
    }

    uint64_t value = 0;

    for (int i = 0; i < 8; ++i) {
        value = (value << 8) | buffer[offset++];
    }

    return value;
}

inline uint32_t read_u32(
    const std::vector<uint8_t>& buffer,
    std::size_t& offset
) {
    if (offset > buffer.size() ||
        buffer.size() - offset < 4) {
        throw std::invalid_argument(
            "Truncated uint32"
        );
    }

    uint32_t value = 0;

    for (int i = 0; i < 4; ++i) {
        value = (value << 8) | buffer[offset++];
    }

    return value;
}

inline std::vector<uint8_t> serialize_task(
    const Task& task
) {
    std::vector<uint8_t> buffer;
    buffer.reserve(28);

    write_u64(buffer, task.id);
    write_u32(
        buffer,
        static_cast<uint32_t>(task.type)
    );
    write_u64(buffer, task.start);
    write_u64(buffer, task.end);

    return buffer;
}

inline Task deserialize_task(
    const std::vector<uint8_t>& buffer
) {
    if (buffer.size() != 28) {
        throw std::invalid_argument(
            "Invalid task size"
        );
    }

    std::size_t offset = 0;
    Task task{};

    task.id = read_u64(buffer, offset);

    task.type = static_cast<TaskType>(
        read_u32(buffer, offset)
    );

    task.start = read_u64(buffer, offset);
    task.end = read_u64(buffer, offset);

    return task;
}

inline std::vector<uint8_t> serialize_result(
    const TaskResult& result
) {
    std::vector<uint8_t> buffer;
    buffer.reserve(24);

    write_u64(buffer, result.task_id);
    write_u64(buffer, result.result);
    write_u64(buffer, result.execution_time_ns);

    return buffer;
}

inline TaskResult deserialize_result(
    const std::vector<uint8_t>& buffer
) {
    if (buffer.size() != 24) {
        throw std::invalid_argument(
            "Invalid result size"
        );
    }

    std::size_t offset = 0;
    TaskResult result{};

    result.task_id = read_u64(buffer, offset);
    result.result = read_u64(buffer, offset);
    result.execution_time_ns =
        read_u64(buffer, offset);

    return result;
}

enum class MessageType : uint32_t {
    HARDWARE_REQUEST = 1,
    HARDWARE_RESPONSE = 2,
    TASK_REQUEST = 3,
    TASK_RESULT = 4,
    HEARTBEAT = 5,
    ERROR = 6,

    DEVICE_REQUEST = 7,
    DEVICE_RESPONSE = 8,
    HETEROGENEOUS_TASK_REQUEST = 9,
    HETEROGENEOUS_TASK_RESULT = 10
};

inline bool valid_message_type(MessageType type) {
    switch (type) {
        case MessageType::HARDWARE_REQUEST:
        case MessageType::HARDWARE_RESPONSE:
        case MessageType::TASK_REQUEST:
        case MessageType::TASK_RESULT:
        case MessageType::HEARTBEAT:
        case MessageType::ERROR:
        case MessageType::DEVICE_REQUEST:
        case MessageType::DEVICE_RESPONSE:
        case MessageType::HETEROGENEOUS_TASK_REQUEST:
        case MessageType::HETEROGENEOUS_TASK_RESULT:
            return true;

        default:
            return false;
    }
}

struct MessageHeader {
    MessageType type;
    uint32_t payload_size;
};

constexpr std::size_t HEADER_SIZE = 8;

constexpr uint32_t MAX_PAYLOAD_SIZE =
    1024 * 1024;

inline std::vector<uint8_t> serialize_header(
    const MessageHeader& header
) {
    if (!valid_message_type(header.type)) {
        throw std::invalid_argument(
            "Invalid message type"
        );
    }

    if (header.payload_size > MAX_PAYLOAD_SIZE) {
        throw std::invalid_argument(
            "Payload too large"
        );
    }

    std::vector<uint8_t> buffer;
    buffer.reserve(HEADER_SIZE);

    write_u32(
        buffer,
        static_cast<uint32_t>(header.type)
    );

    write_u32(buffer, header.payload_size);

    return buffer;
}

inline MessageHeader deserialize_header(
    const std::vector<uint8_t>& buffer
) {
    if (buffer.size() != HEADER_SIZE) {
        throw std::invalid_argument(
            "Invalid header size"
        );
    }

    std::size_t offset = 0;
    MessageHeader header{};

    header.type = static_cast<MessageType>(
        read_u32(buffer, offset)
    );

    header.payload_size =
        read_u32(buffer, offset);

    if (!valid_message_type(header.type)) {
        throw std::invalid_argument(
            "Invalid message type"
        );
    }

    if (header.payload_size > MAX_PAYLOAD_SIZE) {
        throw std::invalid_argument(
            "Payload too large"
        );
    }

    return header;
}

constexpr uint32_t MAX_STRING_SIZE = 4096;

inline void write_string(
    std::vector<uint8_t>& buffer,
    const std::string& value
) {
    if (value.size() > MAX_STRING_SIZE) {
        throw std::invalid_argument(
            "String too large"
        );
    }

    write_u32(
        buffer,
        static_cast<uint32_t>(value.size())
    );

    buffer.insert(
        buffer.end(),
        value.begin(),
        value.end()
    );
}

inline std::string read_string(
    const std::vector<uint8_t>& buffer,
    std::size_t& offset
) {
    uint32_t length = read_u32(buffer, offset);

    if (length > MAX_STRING_SIZE ||
        offset > buffer.size() ||
        length > buffer.size() - offset) {
        throw std::invalid_argument(
            "Invalid string length"
        );
    }

    std::string value(
        buffer.begin() + offset,
        buffer.begin() + offset + length
    );

    offset += length;

    return value;
}
