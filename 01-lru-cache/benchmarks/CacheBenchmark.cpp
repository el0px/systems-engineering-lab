#include "CacheUnderTest.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include <optional>
#include <stdexcept>
#include <string>

// ============================================
// VECTOR-BASED REFERENCE CACHE
// ============================================

class VectorCache {
private:
    std::size_t capacity;
    std::vector<std::pair<int, int>> entries;

    CacheUnderTest::Stats counters{0, 0, 0};

public:
    explicit VectorCache(std::size_t capacity)
        : capacity(capacity) {
        entries.reserve(capacity);
    }

    std::optional<int> get(int key) {
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->first == key) {
                auto entry = *it;

                entries.erase(it);
                entries.push_back(entry);

                counters.hits++;
                return entry.second;
            }
        }

        counters.misses++;
        return std::nullopt;
    }

    void put(int key, int value) {
        if (capacity == 0)
            return;

        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->first == key) {
                entries.erase(it);
                entries.push_back({key, value});
                return;
            }
        }

        if (entries.size() >= capacity) {
            entries.erase(entries.begin());
            counters.evictions++;
        }

        entries.push_back({key, value});
    }

    bool remove(int key) {
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->first == key) {
                entries.erase(it);
                return true;
            }
        }

        return false;
    }

    std::size_t size() const {
        return entries.size();
    }

    CacheUnderTest::Stats stats() const {
        return counters;
    }
};

// ============================================
// BENCHMARK DATA STRUCTURES
// ============================================

enum class OperationType {
    GET,
    PUT,
    REMOVE
};

struct Operation {
    OperationType type;
    int key;
    int value;
};

struct BenchmarkResult {
    double milliseconds;
    std::uint64_t checksum;
    std::size_t finalSize;
    CacheUnderTest::Stats stats;
};

// ============================================
// WORKLOAD GENERATION
// ============================================

std::vector<Operation> generateWorkload(
    const std::string& workload,
    int capacity,
    int operations
) {
    std::vector<Operation> tasks;
    tasks.reserve(operations);

    std::mt19937 rng(42);

    std::uniform_int_distribution<int> percentage(1, 100);
    std::uniform_int_distribution<int> existingKey(0, capacity - 1);
    std::uniform_int_distribution<int> randomKey(0, capacity * 2 - 1);
    std::uniform_int_distribution<int> hotKey(0, std::min(8, capacity) - 1);

    for (int i = 0; i < operations; i++) {

        if (workload == "Sequential") {
            tasks.push_back({
                OperationType::GET,
                i % capacity,
                0
            });
        }

        else if (workload == "Random Mixed") {
            int choice = percentage(rng);
            int key = randomKey(rng);

            if (choice <= 45) {
                tasks.push_back({
                    OperationType::PUT, key, i
                });
            }
            else if (choice <= 85) {
                tasks.push_back({
                    OperationType::GET, key, 0
                });
            }
            else {
                tasks.push_back({
                    OperationType::REMOVE, key, 0
                });
            }
        }

        else if (workload == "Hot Keys") {
            int key = percentage(rng) <= 90
                ? hotKey(rng)
                : existingKey(rng);

            tasks.push_back({
                OperationType::GET, key, 0
            });
        }

        else if (workload == "Continuous Eviction") {
            tasks.push_back({
                OperationType::PUT,
                capacity + i,
                i
            });
        }
    }

    return tasks;
}

// ============================================
// BENCHMARK EXECUTION
// ============================================

template<typename CacheType>
BenchmarkResult runBenchmark(
    int capacity,
    const std::vector<Operation>& operations
) {
    CacheType cache(capacity);

    // Prefill cache outside the timed region
    for (int i = 0; i < capacity; i++) {
        cache.put(i, i);
    }

    std::uint64_t checksum = 0;

    auto start = std::chrono::steady_clock::now();

    for (const auto& operation : operations) {

        switch (operation.type) {

            case OperationType::GET: {
                auto result = cache.get(operation.key);

                if (result.has_value()) {
                    checksum += result.value();
                }
                break;
            }

            case OperationType::PUT:
                cache.put(operation.key, operation.value);
                break;

            case OperationType::REMOVE:
                checksum += cache.remove(operation.key);
                break;
        }
    }

    auto end = std::chrono::steady_clock::now();

    double milliseconds =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();

    return {
        milliseconds,
        checksum,
        cache.size(),
        cache.stats()
    };
}

// ============================================
// RESULT VALIDATION
// ============================================

bool resultsMatch(
    const BenchmarkResult& a,
    const BenchmarkResult& b
) {
    return a.checksum == b.checksum &&
           a.finalSize == b.finalSize &&
           a.stats.hits == b.stats.hits &&
           a.stats.misses == b.stats.misses &&
           a.stats.evictions == b.stats.evictions;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// ============================================
// FORMATTED BENCHMARK REPORT
// ============================================

void compareCaches(
    const std::string& workload,
    int capacity,
    int operationCount
) {
    auto operations = generateWorkload(
        workload, capacity, operationCount
    );

    std::vector<double> lruTimes;
    std::vector<double> vectorTimes;

    BenchmarkResult lru{};
    BenchmarkResult reference{};

    constexpr int repetitions = 3;

    for (int i = 0; i < repetitions; i++) {

        // Alternate execution order to reduce timing bias
        if (i % 2 == 0) {
            lru = runBenchmark<CacheUnderTest>(capacity, operations);
            reference = runBenchmark<VectorCache>(capacity, operations);
        }
        else {
            reference = runBenchmark<VectorCache>(capacity, operations);
            lru = runBenchmark<CacheUnderTest>(capacity, operations);
        }

        if (!resultsMatch(lru, reference)) {
            throw std::runtime_error(
                "Benchmark implementations produced different results."
            );
        }

        lruTimes.push_back(lru.milliseconds);
        vectorTimes.push_back(reference.milliseconds);
    }

    double lruMs = median(lruTimes);
    double vectorMs = median(vectorTimes);

    double lruNs = lruMs * 1000000.0 / operationCount;
    double vectorNs = vectorMs * 1000000.0 / operationCount;

    double lruThroughput = operationCount / (lruMs / 1000.0);
    double vectorThroughput = operationCount / (vectorMs / 1000.0);

    double speedup = vectorMs / lruMs;

    std::uint64_t retrievals =
        lru.stats.hits + lru.stats.misses;

    double hitRate = retrievals == 0
        ? 0.0
        : 100.0 * lru.stats.hits / retrievals;

    std::cout << std::fixed << std::setprecision(2);

    std::cout << "\n============================================\n";
    std::cout << "WORKLOAD: " << workload << '\n';
    std::cout << "Capacity: " << capacity << '\n';
    std::cout << "Operations: " << operationCount << '\n';
    std::cout << "============================================\n";

    std::cout << std::left
              << std::setw(22) << "Metric"
              << std::right
              << std::setw(16) << "LRU Cache"
              << std::setw(16) << "Vector Cache"
              << '\n';

    std::cout << "------------------------------------------------------\n";

    auto row = [](const std::string& label, double a, double b) {
        std::cout << std::left << std::setw(22) << label
                  << std::right << std::setw(16) << a
                  << std::setw(16) << b << '\n';
    };

    row("Time (ms)", lruMs, vectorMs);
    row("ns/operation", lruNs, vectorNs);
    row("Million ops/sec",
        lruThroughput / 1000000.0,
        vectorThroughput / 1000000.0);

    std::cout << "------------------------------------------------------\n";

    if (retrievals > 0) {
        std::cout << "Hit rate:        " << hitRate << "%\n";
    } else {
        std::cout << "Hit rate:        N/A\n";
    }

    std::cout << "Evictions:       " << lru.stats.evictions << '\n';
    std::cout << "Checksum:        " << lru.checksum << '\n';
    std::cout << "Validation:      MATCH\n";

    if (speedup >= 1.0) {
        std::cout << "Winner:          LRU Cache\n";
        std::cout << "Speedup:         " << speedup << "x\n";
    }
    else {
        std::cout << "Winner:          Vector Cache\n";
        std::cout << "Speedup:         " << 1.0 / speedup << "x\n";
    }
}

// ============================================
// MAIN
// ============================================

int main() {
    std::cout << "============================================\n";
    std::cout << "      LRU CACHE PERFORMANCE BENCHMARK       \n";
    std::cout << "============================================\n";

    std::vector<int> capacities = {
        16, 256, 4096
    };

    for (int capacity : capacities) {
        compareCaches("Sequential", capacity, 100000);
        compareCaches("Random Mixed", capacity, 100000);
        compareCaches("Hot Keys", capacity, 1000000);
        compareCaches("Continuous Eviction", capacity, 1000000);
    }

    std::cout << "\n============================================\n";
    std::cout << "         BENCHMARKS COMPLETED               \n";
    std::cout << "============================================\n";

    return 0;
}