#include "monitor.hpp"
#include <iostream>
#include <iomanip>

int main() {
    std::cout << std::fixed << std::setprecision(2);

    std::cout << "--- CPU Monitoring ---\n";

    for (int i = 0; i < 10; ++i) {
        double utilization = get_cpu_utilization(1000);

        std::cout << "CPU utilization: "
                  << utilization << "%\n";
    }

    return 0;
}
