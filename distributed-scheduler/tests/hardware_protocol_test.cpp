#include "hardware_protocol.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>

int main() {
    HardwareInfo original = discover_hardware();

    auto payload = serialize_hardware(original);

    HardwareInfo decoded = deserialize_hardware(payload);

    assert(original.hostname == decoded.hostname);
    assert(original.cpu_model == decoded.cpu_model);
    assert(original.logical_threads == decoded.logical_threads);

    assert(original.total_memory_bytes ==
           decoded.total_memory_bytes);

    assert(original.available_memory_bytes ==
           decoded.available_memory_bytes);

    constexpr double GiB = 1024.0 * 1024 * 1024;

    std::cout << std::fixed << std::setprecision(2);

    std::cout << "--- Decoded Hardware Information ---\n";

    std::cout << "Hostname: "
              << decoded.hostname << '\n';

    std::cout << "CPU: "
              << decoded.cpu_model << '\n';

    std::cout << "Logical threads: "
              << decoded.logical_threads << '\n';

    std::cout << "Total memory: "
              << decoded.total_memory_bytes / GiB
              << " GiB\n";

    std::cout << "Available memory: "
              << decoded.available_memory_bytes / GiB
              << " GiB\n";

    std::cout << "Serialized payload: "
              << payload.size() << " bytes\n";

    std::cout << "Hardware protocol test passed\n";

    return 0;
}
