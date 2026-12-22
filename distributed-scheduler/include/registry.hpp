#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <stdexcept>

#include "hardware.hpp"

enum class WorkerStatus {
    AVAILABLE,
    BUSY,
    OFFLINE
};

struct WorkerNode {
    uint32_t id;

    HardwareInfo hardware;

    std::string ip_address;
    uint16_t port;

    bool is_local;

    WorkerStatus status;

    double latency_ms;
    double cpu_utilization;
    double throughput;

    uint64_t completed_tasks;
};

class WorkerRegistry {
private:
    std::vector<WorkerNode> workers;

public:
    void register_worker(const WorkerNode& worker) {
        for (const auto& existing : workers) {
            if (existing.id == worker.id) {
                throw std::invalid_argument(
                    "Duplicate worker ID"
                );
            }
        }

        workers.push_back(worker);
    }

    WorkerNode& get_worker(uint32_t id) {
        for (auto& worker : workers) {
            if (worker.id == id) {
                return worker;
            }
        }

        throw std::runtime_error("Worker not found");
    }

    const std::vector<WorkerNode>& get_workers() const {
        return workers;
    }

    std::size_t size() const {
        return workers.size();
    }

    uint64_t total_threads() const {
        uint64_t total = 0;

        for (const auto& worker : workers) {
            if (worker.status != WorkerStatus::OFFLINE) {
                total += worker.hardware.logical_threads;
            }
        }

        return total;
    }

    uint64_t total_memory() const {
        uint64_t total = 0;

        for (const auto& worker : workers) {
            if (worker.status != WorkerStatus::OFFLINE) {
                total += worker.hardware.total_memory_bytes;
            }
        }

        return total;
    }
};
