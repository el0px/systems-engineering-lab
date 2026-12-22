#include "network.hpp"
#include "heterogeneous_protocol.hpp"
#include "hardware_protocol.hpp"
#include "worker_address.hpp"
#include <arpa/inet.h>
#include <unistd.h>
#include <iostream>
#include <algorithm>

int main(int argc, char** argv) try {
    using M = MessageType;
    using B = ComputeBackend;
    const bool require_gpu = argc == 2 && std::string(argv[1]) == "--require-opencl";
    if (argc != 1 && !require_gpu) throw std::runtime_error("Expected [--require-opencl]");
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(8080);
    timeval timeout{10,0};
    if (fd < 0 || inet_pton(AF_INET, worker_address(), &addr.sin_addr) != 1 ||
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout) ||
        connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) ||
        !configure_tcp_socket(fd)) throw std::runtime_error("Worker connection failed");
    auto exchange = [&](M request, const std::vector<uint8_t>& data, M expected) {
        Message reply{};
        if (!send_message(fd, request, data) || !recv_message(fd, reply) ||
            reply.type != expected) throw std::runtime_error("Unexpected worker response");
        return reply.payload;
    };
    auto hw = deserialize_hardware(exchange(M::HARDWARE_REQUEST, {}, M::HARDWARE_RESPONSE));
    auto caps = deserialize_node_capabilities(exchange(M::DEVICE_REQUEST, {}, M::DEVICE_RESPONSE));
    if (hw.hostname != caps.hostname || !hw.pool_threads)
        throw std::runtime_error("Inconsistent worker identity");
    bool available = false;
    for (auto& d : caps.devices) {
        std::cout << d.name << " available=" << d.available << '\n';
        if (d.backend == B::OPENCL) available = d.available;
    }
    auto legacy = deserialize_result(exchange(M::TASK_REQUEST,
        serialize_task({12, TaskType::SUM_RANGE, 1, 10}), M::TASK_RESULT));
    if (legacy.task_id != 12 || legacy.result != 55) throw std::runtime_error("Legacy failure");
    for (uint64_t cpu : {1000000, 0, 250000}) {
        HeterogeneousTask t{123, TaskType::SUM_RANGE, 17, 1000016, cpu,
                            cpu == 1000000 ? B::CPU : B::OPENCL};
        bool supported = cpu == 1000000 || available;
        auto bytes = exchange(M::HETEROGENEOUS_TASK_REQUEST, serialize_heterogeneous_task(t),
                              supported ? M::HETEROGENEOUS_TASK_RESULT : M::ERROR);
        if (supported) {
            auto result = deserialize_heterogeneous_result(bytes);
            validate_result_for_task(t, result);
            std::cout << node_execution_mode_name(execution_mode(t))
                      << " verified in " << result.total_execution_ns / 1e6 << " ms\n";
        }
    }
    exchange(M::HETEROGENEOUS_TASK_REQUEST, {0}, M::ERROR);
    exchange(M::HEARTBEAT, {}, M::HEARTBEAT);
    close(fd);
    if (require_gpu && !available) throw std::runtime_error("OpenCL required but unavailable");
    std::cout << "Worker checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
