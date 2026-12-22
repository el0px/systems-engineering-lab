#include "worker_address.hpp"

#include "hardware_protocol.hpp"
#include "network.hpp"

#include <iostream>
#include <stdexcept>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>

int main() {
    int fd = socket(AF_INET, SOCK_STREAM, 0);

    if (fd == -1) {
        std::cerr << "Socket creation failed\n";
        return 1;
    }

    try {
        sockaddr_in address{};

        address.sin_family = AF_INET;
        address.sin_port = htons(8080);

        if (inet_pton(
            AF_INET,
            worker_address(),
            &address.sin_addr
        ) != 1) {
            throw std::runtime_error("Invalid IP");
        }

        if (connect(
            fd,
            reinterpret_cast<sockaddr*>(&address),
            sizeof(address)
        ) == -1) {
            throw std::runtime_error(
                "Connection failed"
            );
        }

        if (!configure_tcp_socket(fd)) {
            throw std::runtime_error(
                "TCP configuration failed"
            );
        }

        if (!send_message(
            fd,
            MessageType::HARDWARE_REQUEST,
            {}
        )) {
            throw std::runtime_error(
                "Hardware request failed"
            );
        }

        Message response{};

        if (!recv_message(fd, response) ||
            response.type !=
                MessageType::HARDWARE_RESPONSE) {
            throw std::runtime_error(
                "Invalid hardware response"
            );
        }

        auto info =
            deserialize_hardware(response.payload);

        std::cout << "--- Worker Configuration ---\n";

        std::cout << "Hostname: "
                  << info.hostname << '\n';

        std::cout << "CPU: "
                  << info.cpu_model << '\n';

        std::cout << "Logical threads: "
                  << info.logical_threads << '\n';

        std::cout << "Actual pool threads: "
                  << info.pool_threads << '\n';

        std::cout << "Payload size: "
                  << response.payload.size()
                  << " bytes\n";

        if (info.pool_threads == 0 ||
            info.pool_threads > 256) {
            throw std::runtime_error(
                "Invalid pool configuration"
            );
        }

        std::cout << "\nALL TESTS PASSED\n";

    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';

        close(fd);
        return 1;
    }

    close(fd);

    return 0;
}
