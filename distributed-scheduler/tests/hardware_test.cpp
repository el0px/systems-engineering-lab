#include "hardware.hpp"
#include <iostream>
#include <iomanip>

int main() {
    HardwareInfo info = discover_hardware();

    constexpr double GiB = 1024.0 * 1024 * 1024;

    std::cout << std::fixed << std::setprecision(2);

    std::cout << "--- Hardware Discovery ---\n";

    std::cout << "Hostname: "
              << info.hostname << '\n';

    std::cout << "CPU: "
              << info.cpu_model << '\n';

    std::cout << "Logical threads: "
              << info.logical_threads << '\n';

    std::cout << "Total memory: "
              << info.total_memory_bytes / GiB
              << " GiB\n";

    std::cout << "Available memory: "
              << info.available_memory_bytes / GiB
              << " GiB\n";

    return 0;
}
