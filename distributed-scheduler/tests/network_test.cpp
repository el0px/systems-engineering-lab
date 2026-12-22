#include "network.hpp"

#include <iostream>
#include <cassert>
#include <unistd.h>

int main() {
    int sockets[2];

    if (socketpair(
        AF_UNIX,
        SOCK_STREAM,
        0,
        sockets
    ) == -1) {
        perror("Socketpair failed");
        return 1;
    }

    Task original{
        42,
        TaskType::SUM_RANGE,
        1,
        1000000
    };

    auto payload = serialize_task(original);

    bool sent = send_message(
        sockets[0],
        MessageType::TASK_REQUEST,
        payload
    );

    assert(sent);

    Message received{};

    bool success = recv_message(
        sockets[1],
        received
    );

    assert(success);

    assert(received.type ==
           MessageType::TASK_REQUEST);

    assert(received.payload.size() == 28);

    Task decoded =
        deserialize_task(received.payload);

    assert(decoded.id == original.id);
    assert(decoded.type == original.type);
    assert(decoded.start == original.start);
    assert(decoded.end == original.end);

    std::cout << "Message type: "
              << static_cast<uint32_t>(received.type)
              << '\n';

    std::cout << "Payload size: "
              << received.payload.size()
              << " bytes\n";

    std::cout << "Decoded task ID: "
              << decoded.id << '\n';

    std::cout << "Network message test passed\n";

    close(sockets[0]);
    close(sockets[1]);

    return 0;
}
