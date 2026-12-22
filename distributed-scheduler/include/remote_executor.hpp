#pragma once

#include "network.hpp"
#include "protocol.hpp"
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
