#include "CacheUnderTest.hpp"
#include <algorithm>
#include <iostream>
#include <vector>
#include <random>
#include <optional>
#include <cstdint>
#include <utility>

// ============================================
// REFERENCE IMPLEMENTATION
// ============================================

class ReferenceCache {
private:
    std::size_t capacity;
    std::vector<std::pair<int, int>> entries;

public:
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;

    explicit ReferenceCache(std::size_t capacity)
        : capacity(capacity) {}

    std::size_t size() const {
        return entries.size();
    }

    std::optional<int> get(int key) {
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->first == key) {
                auto entry = *it;

                entries.erase(it);
                entries.push_back(entry);

                hits++;
                return entry.second;
            }
        }

        misses++;
        return std::nullopt;
    }

    void put(int key, int value) {
        if (capacity == 0) {
            return;
        }

        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->first == key) {
                entries.erase(it);
                entries.push_back({key, value});
                return;
            }
        }

        if (entries.size() >= capacity) {
            entries.erase(entries.begin());
            evictions++;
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

    void clear() {
        entries.clear();
    }
};

// ============================================
// RANDOMIZED DIFFERENTIAL TEST
// ============================================

bool runRandomizedTest(std::size_t capacity, int operations) {
    CacheUnderTest actual(capacity);
    ReferenceCache expected(capacity);

    constexpr unsigned int seed = 42;

    std::mt19937 generator(seed);

    std::uniform_int_distribution<int> operationDist(1, 100);
    std::uniform_int_distribution<int> keyDist(
        0, std::max(4, static_cast<int>(capacity * 2)) - 1
    );
    std::uniform_int_distribution<int> valueDist(-10000, 10000);

    int puts = 0;
    int gets = 0;
    int removes = 0;
    int clears = 0;

    std::cout << "\n----------------------------------------\n";
    std::cout << "TESTING CAPACITY: " << capacity << '\n';
    std::cout << "----------------------------------------\n";

    for (int i = 0; i < operations; i++) {
        int operation = operationDist(generator);
        int key = keyDist(generator);
        int value = valueDist(generator);

        const char* operationName = "";
        bool resultMatches = true;

        // 45% probability: insertion/update
        if (operation <= 45) {
            operationName = "PUT";

            actual.put(key, value);
            expected.put(key, value);

            puts++;
        }

        // 40% probability: retrieval
        else if (operation <= 85) {
            operationName = "GET";

            resultMatches =
                actual.get(key) == expected.get(key);

            gets++;
        }

        // 14% probability: removal
        else if (operation <= 99) {
            operationName = "REMOVE";

            resultMatches =
                actual.remove(key) == expected.remove(key);

            removes++;
        }

        // 1% probability: clearing
        else {
            operationName = "CLEAR";

            actual.clear();
            expected.clear();

            clears++;
        }

        auto stats = actual.stats();

        bool sizeMatches =
            actual.size() == expected.size();

        bool statisticsMatch =
            stats.hits == expected.hits &&
            stats.misses == expected.misses &&
            stats.evictions == expected.evictions;

        // Stop immediately if implementations disagree
        if (!resultMatches || !sizeMatches || !statisticsMatch) {
            std::cout << "\n[FAIL] Mismatch detected!\n";
            std::cout << "  Seed:        " << seed << '\n';
            std::cout << "  Capacity:    " << capacity << '\n';
            std::cout << "  Iteration:   " << i + 1 << '\n';
            std::cout << "  Operation:   " << operationName << '\n';
            std::cout << "  Key:         " << key << '\n';
            std::cout << "  Value:       " << value << '\n';
            std::cout << std::boolalpha;
            std::cout << "  Result matches: " << resultMatches << '\n';
            std::cout << "  Size matches:   " << sizeMatches << '\n';
            std::cout << "  Stats match:    " << statisticsMatch << '\n';

            return false;
        }
    }

    auto stats = actual.stats();

    double hitRate = 0.0;

    if (stats.hits + stats.misses != 0) {
        hitRate = 100.0 * stats.hits /
                  (stats.hits + stats.misses);
    }

    std::cout << "\n  Operation Distribution\n";
    std::cout << "  ----------------------\n";
    std::cout << "  Insertions/Updates: " << puts << '\n';
    std::cout << "  Retrievals:         " << gets << '\n';
    std::cout << "  Removals:           " << removes << '\n';
    std::cout << "  Clears:             " << clears << '\n';

    std::cout << "\n  Cache Statistics\n";
    std::cout << "  ----------------------\n";
    std::cout << "  Hits:               " << stats.hits << '\n';
    std::cout << "  Misses:             " << stats.misses << '\n';
    std::cout << "  Evictions:          " << stats.evictions << '\n';
    std::cout << "  Hit rate:           " << hitRate << "%\n";

    std::cout << "\n  [PASS] " << operations
              << " operations matched the reference.\n";

    return true;
}

// ============================================
// MAIN
// ============================================

int main() {
    std::cout << "========================================\n";
    std::cout << "     LRU RANDOMIZED DIFFERENTIAL TEST   \n";
    std::cout << "========================================\n";

    constexpr int operationsPerTest = 100000;

    std::vector<std::size_t> capacities = {
        0, 1, 3, 16, 64
    };

    int passed = 0;
    int failed = 0;

    for (std::size_t capacity : capacities) {
        if (runRandomizedTest(capacity, operationsPerTest)) {
            passed++;
        } else {
            failed++;
        }
    }

    std::cout << "\n========================================\n";
    std::cout << "             FINAL RESULTS              \n";
    std::cout << "========================================\n";

    std::cout << "  Planned operations:    "
              << capacities.size() * operationsPerTest << '\n';

    std::cout << "  Fully verified runs:   " << passed << '\n';
    std::cout << "  Failed runs:           " << failed << '\n';

    std::cout << "  Operations in passing runs: "
              << passed * operationsPerTest << '\n';

    std::cout << "----------------------------------------\n";

    if (failed == 0) {
        std::cout << "  STATUS: ALL RANDOMIZED TESTS PASSED\n";
    } else {
        std::cout << "  STATUS: IMPLEMENTATION MISMATCH\n";
    }

    std::cout << "========================================\n";

    return failed == 0 ? 0 : 1;
}