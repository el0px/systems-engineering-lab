#include <iostream>
#include <iomanip>
#include <string>
#include <stdexcept>
#include <cerrno>

#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>

#include "protocol.hpp"
#include "network.hpp"
#include "hardware.hpp"
#include "hardware_protocol.hpp"
#include "thread_pool.hpp"
#include "parallel_executor.hpp"

#include "heterogeneous_executor.hpp"
#ifdef DSCHED_ENABLE_OPENCL
#include "opencl_executor.hpp"
#include <memory>
#include <cmath>
#endif

WorkerGpu initialize_gpu() {
#ifdef DSCHED_ENABLE_OPENCL
    try {
        auto gpu = std::make_shared<OpenCLExecutor>();
        return {{ComputeBackend::OPENCL, gpu->device_name(), gpu->compute_units(),
                 gpu->memory_bytes(), true},
                [gpu](const Task& task) {
                    auto r = gpu->execute(task);
                    if (!std::isfinite(r.kernel_ms) || r.kernel_ms < 0 ||
                        r.kernel_ms > 1e9)
                        throw std::runtime_error("Invalid kernel duration");
                    return GpuMeasurement{r.task_result,
                        static_cast<uint64_t>(std::llround(r.kernel_ms * 1e6))};
                }};
    } catch (const std::exception& e) {
        std::cerr << "OpenCL unavailable: " << e.what() << '\n';
    }
#endif
    return {};
}

Message dispatch(const Message& request, ThreadPool& pool, const WorkerGpu& gpu) {
    using M = MessageType;
    switch (request.type) {
        case M::HARDWARE_REQUEST:
        case M::DEVICE_REQUEST: {
            if (!request.payload.empty()) throw std::invalid_argument("Expected empty query");
            auto hw = discover_hardware();
            hw.pool_threads = static_cast<uint32_t>(pool.size());
            if (request.type == M::HARDWARE_REQUEST)
                return {M::HARDWARE_RESPONSE, serialize_hardware(hw)};
            NodeCapabilities caps;
            caps.hostname = hw.hostname;
            caps.devices.push_back({ComputeBackend::CPU, hw.cpu_model, hw.pool_threads,
                                    hw.total_memory_bytes, true});
            caps.devices.push_back(gpu.capability);
            return {M::DEVICE_RESPONSE, serialize_node_capabilities(caps)};
        }
        case M::TASK_REQUEST:
            return {M::TASK_RESULT, serialize_result(
                execute_parallel(pool, deserialize_task(request.payload)))};
        case M::HETEROGENEOUS_TASK_REQUEST:
            return {M::HETEROGENEOUS_TASK_RESULT, serialize_heterogeneous_result(
                execute_heterogeneous(pool, deserialize_heterogeneous_task(request.payload), gpu))};
        case M::HEARTBEAT:
            if (!request.payload.empty()) throw std::invalid_argument("Invalid heartbeat");
            return {M::HEARTBEAT, {}};
        default:
            throw std::invalid_argument("Unsupported request");
    }
}

void handle_client(int fd, ThreadPool& pool, const WorkerGpu& gpu) {
    try {
        Message request{};
        while (recv_message(fd, request)) {
            Message reply{};
            try {
                reply = dispatch(request, pool, gpu);
            } catch (const std::exception& e) {
                std::cerr << "Request failed: " << e.what() << '\n';
                reply.type = MessageType::ERROR;
                write_string(reply.payload, "Request rejected or execution failed");
            }
            if (!send_message(fd, reply.type, reply.payload)) break;
        }
    } catch (const std::exception& e) {
        std::cerr << "Connection error: " << e.what() << '\n';
    }
}

int main(int argc, char* argv[]) {
    int server_fd = -1;

    try {
        HardwareInfo info =
            discover_hardware();

        std::size_t thread_count =
            argc > 1
            ? std::stoull(argv[1])
            : info.logical_threads;

        if (thread_count == 0 ||
            thread_count > 256) {
            throw std::invalid_argument(
                "Invalid thread count"
            );
        }

        ThreadPool pool(thread_count);
        auto gpu = initialize_gpu();
        std::cout << "GPU: " << gpu.capability.name << std::endl;

        info.pool_threads =
            static_cast<uint32_t>(pool.size());

        server_fd =
            socket(AF_INET, SOCK_STREAM, 0);

        if (server_fd == -1) {
            throw std::runtime_error(
                "Socket creation failed"
            );
        }

        int reuse = 1;

        if (setsockopt(
            server_fd,
            SOL_SOCKET,
            SO_REUSEADDR,
            &reuse,
            sizeof(reuse)
        ) == -1) {
            throw std::runtime_error(
                "Socket configuration failed"
            );
        }

        sockaddr_in address{};

        address.sin_family = AF_INET;
        address.sin_addr.s_addr = INADDR_ANY;
        address.sin_port = htons(8080);

        if (bind(
            server_fd,
            reinterpret_cast<sockaddr*>(&address),
            sizeof(address)
        ) == -1) {
            throw std::runtime_error(
                "Bind failed"
            );
        }

        if (listen(server_fd, 10) == -1) {
            throw std::runtime_error(
                "Listen failed"
            );
        }

        std::cout << std::fixed
                  << std::setprecision(3);

        std::cout << "--- Worker Online ---\n";

        std::cout << "Hostname: "
                  << info.hostname << '\n';

        std::cout << "CPU: "
                  << info.cpu_model << '\n';

        std::cout << "Logical threads: "
                  << info.logical_threads << '\n';

        std::cout << "Pool threads: "
                  << info.pool_threads << '\n';

        std::cout << "Port: 8080\n";

        while (true) {
            int client_fd = accept(
                server_fd,
                nullptr,
                nullptr
            );

            if (client_fd == -1) {
                if (errno == EINTR) {
                    continue;
                }

                std::cerr << "Accept failed\n";
                continue;
            }

            if (!configure_tcp_socket(client_fd)) {
                close(client_fd);
                continue;
            }

            std::cout << "\nController connected\n";

            handle_client(client_fd, pool, gpu);

            close(client_fd);

            std::cout << "Controller disconnected\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "Worker error: "
                  << e.what() << '\n';

        if (server_fd != -1) {
            close(server_fd);
        }

        return 1;
    }
}
