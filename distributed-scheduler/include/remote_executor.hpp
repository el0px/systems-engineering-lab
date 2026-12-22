#pragma once

#include "network.hpp"
#include "protocol.hpp"
#include "heterogeneous_protocol.hpp"
#include <stdexcept>

inline TaskResult execute_remote(
    int socket_fd,
    const Task& task
) {
    auto payload = serialize_task(task);

    if (!send_message(
        socket_fd,
        MessageType::TASK_REQUEST,
        payload
    )) {
        throw std::runtime_error(
            "Remote task dispatch failed"
        );
    }

    Message response{};

    if (!recv_message(socket_fd, response)) {
        throw std::runtime_error(
            "Remote response failed"
        );
    }

    if (response.type != MessageType::TASK_RESULT) {
        throw std::runtime_error(
            "Unexpected response type"
        );
    }

    TaskResult result =
        deserialize_result(response.payload);

    if (result.task_id != task.id) {
        throw std::runtime_error("Task ID mismatch");
    }

    return result;
}

// The worker answered with ERROR. The connection is still in step, unlike a
// transport failure, so the caller may keep using the node.
struct RemoteRejection : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline Message exchange_message(
    int socket_fd,
    MessageType request,
    const std::vector<uint8_t>& payload,
    MessageType expected
) {
    Message response{};

    if (!send_message(socket_fd, request, payload) ||
        !recv_message(socket_fd, response)) {
        throw std::runtime_error(
            "Worker connection lost or timed out"
        );
    }

    if (response.type == MessageType::ERROR) {
        throw RemoteRejection("Worker rejected the request");
    }

    if (response.type != expected) {
        throw std::runtime_error(
            "Unexpected response type"
        );
    }

    return response;
}

inline NodeCapabilities request_node_capabilities(
    int socket_fd
) {
    return deserialize_node_capabilities(
        exchange_message(
            socket_fd,
            MessageType::DEVICE_REQUEST,
            {},
            MessageType::DEVICE_RESPONSE
        ).payload
    );
}

inline HeterogeneousTaskResult execute_remote_heterogeneous(
    int socket_fd,
    const HeterogeneousTask& task
) {
    auto result = deserialize_heterogeneous_result(
        exchange_message(
            socket_fd,
            MessageType::HETEROGENEOUS_TASK_REQUEST,
            serialize_heterogeneous_task(task),
            MessageType::HETEROGENEOUS_TASK_RESULT
        ).payload
    );

    validate_result_for_task(task, result);

    return result;
}
