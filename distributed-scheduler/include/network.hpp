#pragma once

#include <cstdint>
#include <cstddef>
#include <sys/socket.h>
#include <cerrno>
#include <vector>
#include <netinet/in.h>
#include <netinet/tcp.h>

#include "protocol.hpp"

inline bool send_all(
    int fd,
    const uint8_t* data,
    std::size_t size
) {
    std::size_t total_sent = 0;

    while (total_sent < size) {
        ssize_t sent = send(
            fd,
            data + total_sent,
            size - total_sent,
            MSG_NOSIGNAL
        );

        if (sent < 0 && errno == EINTR) {
            continue;
        }

        if (sent <= 0) {
            return false;
        }

        total_sent += sent;
    }

    return true;
}

inline bool recv_all(
    int fd,
    uint8_t* buffer,
    std::size_t size
) {
    std::size_t total_received = 0;

    while (total_received < size) {
        ssize_t received = recv(
            fd,
            buffer + total_received,
            size - total_received,
            0
        );

        if (received < 0 && errno == EINTR) {
            continue;
        }

        if (received <= 0) {
            return false;
        }

        total_received += received;
    }

    return true;
}

struct Message {
    MessageType type;
    std::vector<uint8_t> payload;
};

inline bool send_message(
    int fd,
    MessageType type,
    const std::vector<uint8_t>& payload
) {
    if (payload.size() > MAX_PAYLOAD_SIZE) {
        return false;
    }

    MessageHeader header{
        type,
        static_cast<uint32_t>(payload.size())
    };

    auto header_bytes = serialize_header(header);

    if (!send_all(
        fd,
        header_bytes.data(),
        header_bytes.size()
    )) {
        return false;
    }

    return send_all(
        fd,
        payload.data(),
        payload.size()
    );
}

inline bool recv_message(
    int fd,
    Message& message
) {
    std::vector<uint8_t> header_bytes(HEADER_SIZE);

    if (!recv_all(
        fd,
        header_bytes.data(),
        header_bytes.size()
    )) {
        return false;
    }

    MessageHeader header =
        deserialize_header(header_bytes);

    message.type = header.type;
    message.payload.resize(header.payload_size);

    return recv_all(
        fd,
        message.payload.data(),
        message.payload.size()
    );
}

inline bool configure_tcp_socket(int fd) {
    int flag = 1;

    return setsockopt(
        fd,
        IPPROTO_TCP,
        TCP_NODELAY,
        &flag,
        sizeof(flag)
    ) == 0;
}
