#pragma once

#include <fstream>
#include <string>
#include <cstdint>
#include <chrono>
#include <thread>
#include <stdexcept>

struct CpuSnapshot {
    uint64_t idle;
    uint64_t total;
};

inline CpuSnapshot read_cpu_snapshot() {
    std::ifstream file("/proc/stat");

    std::string cpu;

    uint64_t user = 0;
    uint64_t nice = 0;
    uint64_t system = 0;
    uint64_t idle = 0;
    uint64_t iowait = 0;
    uint64_t irq = 0;
    uint64_t softirq = 0;
    uint64_t steal = 0;

    if (!(file >> cpu
          >> user
          >> nice
          >> system
          >> idle
          >> iowait
          >> irq
          >> softirq
          >> steal) || cpu != "cpu") {
        throw std::runtime_error("Failed to read CPU statistics");
    }

    uint64_t idle_time = idle + iowait;

    uint64_t total_time =
        user + nice + system +
        idle + iowait + irq +
        softirq + steal;

    return CpuSnapshot{
        idle_time,
        total_time
    };
}

inline double get_cpu_utilization(
    unsigned int interval_ms = 250
) {
    CpuSnapshot first = read_cpu_snapshot();

    std::this_thread::sleep_for(
        std::chrono::milliseconds(interval_ms)
    );

    CpuSnapshot second = read_cpu_snapshot();

    if (second.total <= first.total ||
        second.idle < first.idle) {
        throw std::runtime_error("Invalid CPU counter delta");
    }

    uint64_t total_delta =
        second.total - first.total;

    uint64_t idle_delta =
        second.idle - first.idle;

    if (idle_delta > total_delta) {
        throw std::runtime_error("Invalid CPU idle delta");
    }

    return 100.0 *
        (1.0 - static_cast<double>(idle_delta)
               / total_delta);
}
