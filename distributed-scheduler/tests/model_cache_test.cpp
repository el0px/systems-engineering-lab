#include "model_cache.hpp"

#include <iostream>
#include <cassert>
#include <filesystem>

int main() {
    HardwareInfo local{};
    local.hostname = "local-node";
    local.cpu_model = "AMD Ryzen 9 9900X";
    local.logical_threads = 24;
    local.pool_threads = 16;

    HardwareInfo remote{};
    remote.hostname = "remote-node";
    remote.cpu_model = "AMD Ryzen 5 3600";
    remote.logical_threads = 12;
    remote.pool_threads = 12;

    auto metadata = create_model_metadata(
        local,
        remote,
        TaskType::SUM_RANGE
    );

    ClusterPerformanceModel model{};

    model.local_model = LinearModel{
        0.012447,
        0.329220,
        0.999934,
        0.037001,
        6
    };

    model.remote_model = LinearModel{
        0.033546,
        1.033323,
        0.988330,
        1.333350,
        6
    };

    model.overhead = calculate_statistics({
        3.9, 4.1, 4.2, 4.3, 4.4,
        4.5, 4.8, 5.1, 6.2, 9.7
    });

    const std::string directory =
        "benchmarks/cache_test";

    std::cout << "--- Model Cache Test ---\n";

    std::cout << "Configuration hash: "
              << std::hex
              << hash_configuration(
                  configuration_key(metadata)
              )
              << std::dec << '\n';

    save_cached_model(
        model,
        metadata,
        directory
    );

    auto cached = load_cached_model(
        metadata,
        directory
    );

    assert(cached.has_value());

    assert(
        cached->local_model.slope ==
        model.local_model.slope
    );

    std::cout << "Matching configuration: HIT\n";

    // Change remote thread count.

    auto changed = metadata;
    changed.remote_threads = 8;

    assert(!load_cached_model(
        changed,
        directory
    ).has_value());

    std::cout << "Changed remote threads: MISS\n";

    // Change local thread count.

    changed = metadata;
    changed.local_threads = 8;

    assert(!load_cached_model(
        changed,
        directory
    ).has_value());

    std::cout << "Changed local threads: MISS\n";

    // Change processor.

    changed = metadata;
    changed.remote_cpu = "Different CPU";

    assert(!load_cached_model(
        changed,
        directory
    ).has_value());

    std::cout << "Changed processor: MISS\n";

    // Change task type.

    changed = metadata;
    changed.task_type = 999;

    assert(!load_cached_model(
        changed,
        directory
    ).has_value());

    std::cout << "Changed task type: MISS\n";

    // Store a model trained two days ago.

    auto expired = metadata;
    expired.trained_at -= 172800;

    save_cached_model(
        model,
        expired,
        directory
    );

    assert(!load_cached_model(
        metadata,
        directory
    ).has_value());

    std::cout << "Expired model: MISS\n";

    // Restore fresh model.

    save_cached_model(
        model,
        metadata,
        directory
    );

    assert(load_cached_model(
        metadata,
        directory
    ).has_value());

    std::cout << "Refreshed model: HIT\n";

    // Corrupt stored metadata.

    auto path = cache_path(
        metadata,
        directory
    );

    {
        std::ofstream out(
            path.string() + ".meta"
        );

        out << "CORRUPTED";
    }

    assert(!load_cached_model(
        metadata,
        directory
    ).has_value());

    std::cout << "Corrupted metadata: MISS\n";

    save_cached_model(
        model,
        metadata,
        directory
    );

    std::cout << "\nALL TESTS PASSED\n";

    return 0;
}
