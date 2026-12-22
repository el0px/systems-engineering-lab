#pragma once

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <cstdint>
#include <unistd.h>

struct HardwareInfo {
    std::string hostname;
    std::string cpu_model;

    uint32_t logical_threads;
    uint32_t pool_threads;

    uint64_t total_memory_bytes;
    uint64_t available_memory_bytes;
};

inline HardwareInfo discover_hardware() {
    HardwareInfo info{};

    char hostname[256]{};

    if (gethostname(
        hostname,
        sizeof(hostname) - 1
    ) == 0) {
        info.hostname = hostname;
    }

    info.logical_threads =
        std::thread::hardware_concurrency();

    // Unknown until an execution pool is assigned.
    info.pool_threads = 0;

    std::ifstream cpu_file("/proc/cpuinfo");

    std::string line;

    while (std::getline(cpu_file, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');

            if (pos != std::string::npos) {
                info.cpu_model =
                    line.substr(pos + 1);

                auto first =
                    info.cpu_model.find_first_not_of(
                        " \t"
                    );

                if (first != std::string::npos) {
                    info.cpu_model.erase(0, first);
                }
            }

            break;
        }
    }

    std::ifstream memory_file("/proc/meminfo");

    while (std::getline(memory_file, line)) {
        std::istringstream stream(line);

        std::string key;
        uint64_t value = 0;

        if (!(stream >> key >> value)) {
            continue;
        }

        if (key == "MemTotal:") {
            info.total_memory_bytes =
                value * 1024;
        }

        if (key == "MemAvailable:") {
            info.available_memory_bytes =
                value * 1024;
        }
    }

    return info;
}
