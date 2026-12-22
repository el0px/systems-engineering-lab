#include "remote_probe.hpp"
#include "online_latency.hpp"

#include <iostream>
#include <iomanip>
#include <cassert>
#include <cmath>

int main() {
    std::cout << std::fixed
              << std::setprecision(6);

    std::cout
        << "--- Exploration Test ---\n";

    // Test exploration timing.

    RemoteProbe probe(25);

    assert(!probe.should_probe(24));
    assert(probe.should_probe(25));

    probe.record_remote_execution(20);

    assert(!probe.should_probe(44));
    assert(probe.should_probe(45));

    RemoteProbe disabled(0);

    assert(!disabled.should_probe(1000));

    std::cout
        << "Exploration timing: PASSED\n";

    // Test extreme latency handling.

    OnlineLatencyModel robust(
        5.0,
        0.5,
        0.15
    );

    robust.update(280.0);

    std::cout
        << "\nAfter extreme latency event: "
        << robust.mean()
        << " ms\n";

    assert(robust.mean() < 10.0);

    std::cout
        << "Bounded outlier influence: PASSED\n";

    // Restore actual stale latency state
    // from the physical cluster experiment.

    OnlineLatencyState stale{
        48.617602,
        98.362226 * 98.362226,
        0.15,
        4
    };

    OnlineLatencyModel recovering(stale);

    std::cout
        << "\n--- Recovery Simulation ---\n";

    std::cout
        << "Initial overhead: "
        << recovering.mean()
        << " ms\n";

    for (int i = 1; i <= 40; ++i) {
        double measured =
            4.0 + (i % 5) * 0.25;

        recovering.update(measured);

        if (i % 5 == 0) {
            std::cout
                << "Probe " << i
                << ": "
                << recovering.mean()
                << " ms\n";
        }
    }

    assert(recovering.mean() < 6.0);
    assert(recovering.observation_count() == 44);

    std::cout
        << "Stale latency recovery: PASSED\n";

    // Test sustained congestion adaptation.

    for (int i = 0; i < 100; ++i) {
        recovering.update(15.0);
    }

    std::cout
        << "\nSustained congestion estimate: "
        << recovering.mean()
        << " ms\n";

    assert(
        std::abs(recovering.mean() - 15.0)
        < 0.1
    );

    std::cout
        << "Sustained congestion adaptation: PASSED\n";

    std::cout
        << "\nALL TESTS PASSED\n";

    return 0;
}
