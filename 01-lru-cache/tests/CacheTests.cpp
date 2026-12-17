#include "CacheUnderTest.hpp"
#include <iostream>
#include <string>

// Test counters
int passed = 0;
int failed = 0;

void check(bool condition, const std::string& description) {
    if (condition) {
        std::cout << "  [PASS] " << description << '\n';
        passed++;
    } else {
        std::cout << "  [FAIL] " << description << '\n';
        failed++;
    }
}

void section(const std::string& title) {
    std::cout << "\n----------------------------------------\n";
    std::cout << title << '\n';
    std::cout << "----------------------------------------\n";
}

int main() {
    std::cout << "========================================\n";
    std::cout << "       LRU CACHE ENGINE - TESTS         \n";
    std::cout << "========================================\n";

    // TEST 01: Basic insertion and retrieval
    {
        section("TEST 01: Insertion and Retrieval");

        CacheUnderTest cache(3);

        check(cache.size() == 0, "Cache starts empty");

        cache.put(1, 100);
        cache.put(2, 200);
        cache.put(3, 300);

        check(cache.size() == 3, "Cache contains 3 entries");
        check(cache.get(1) == 100, "Key 1 returns 100");
        check(cache.get(2) == 200, "Key 2 returns 200");
        check(cache.get(3) == 300, "Key 3 returns 300");
        check(cache.get(99) == std::nullopt, "Missing key returns nullopt");
    }

    // TEST 02: Updating existing entries
    {
        section("TEST 02: Duplicate Key Handling");

        CacheUnderTest cache(3);

        cache.put(1, 100);
        cache.put(2, 200);
        cache.put(3, 300);

        cache.put(1, 500);

        check(cache.size() == 3, "Duplicate key does not increase size");
        check(cache.stats().evictions == 0, "Update does not cause eviction");

        cache.put(4, 400);

        check(cache.get(2) == std::nullopt, "Updating key 1 refreshes recency");
        check(cache.get(1) == 500, "Existing value updated to 500");
        check(cache.get(4) == 400, "New entry inserted correctly");
    }

    // TEST 03: Capacity and eviction
    {
        section("TEST 03: LRU Eviction");

        CacheUnderTest cache(3);

        cache.put(1, 100);
        cache.put(2, 200);
        cache.put(3, 300);
        cache.put(4, 400);

        check(cache.size() == 3, "Capacity limit maintained");
        check(cache.get(1) == std::nullopt, "Least recently used key evicted");
        check(cache.get(2) == 200, "Key 2 remains");
        check(cache.get(3) == 300, "Key 3 remains");
        check(cache.get(4) == 400, "Key 4 inserted");
        check(cache.stats().evictions == 1, "Eviction counter equals 1");
    }

    // TEST 04: Access changes recency
    {
        section("TEST 04: Recency Management");

        CacheUnderTest cache(3);

        cache.put(1, 100);
        cache.put(2, 200);
        cache.put(3, 300);

        cache.get(1);
        cache.put(4, 400);

        check(cache.get(2) == std::nullopt, "Key 2 evicted instead of key 1");
        check(cache.get(1) == 100, "Recently accessed key protected");
        check(cache.get(3) == 300, "Key 3 remains");
        check(cache.get(4) == 400, "Key 4 remains");
    }

    // TEST 05: Removing entries
    {
        section("TEST 05: Node Removal");

        CacheUnderTest cache(4);

        cache.put(1, 100);
        cache.put(2, 200);
        cache.put(3, 300);
        cache.put(4, 400);

        check(cache.remove(2), "Remove middle node");
        check(cache.get(2) == std::nullopt, "Middle node no longer exists");
        check(cache.size() == 3, "Size decreases after removal");

        check(cache.remove(4), "Remove head node");
        check(cache.remove(1), "Remove tail node");

        check(cache.size() == 1, "One node remains");
        check(cache.get(3) == 300, "Remaining node is accessible");
        check(cache.remove(3), "Remove last remaining node");

        check(cache.size() == 0, "Cache is now empty");
        check(!cache.remove(99), "Removing nonexistent key returns false");
        check(cache.stats().evictions == 0, "Manual removals are not evictions");
    }

    // TEST 06: Zero capacity
    {
        section("TEST 06: Zero Capacity");

        CacheUnderTest cache(0);

        cache.put(1, 100);

        check(cache.size() == 0, "Insertion rejected");
        check(cache.get(1) == std::nullopt, "No entry was stored");
        check(cache.stats().evictions == 0, "No unnecessary evictions");
    }

    // TEST 07: Single-entry cache
    {
        section("TEST 07: Capacity of One");

        CacheUnderTest cache(1);

        cache.put(1, 100);
        cache.put(2, 200);

        check(cache.size() == 1, "Capacity maintained");
        check(cache.get(1) == std::nullopt, "Previous entry evicted");
        check(cache.get(2) == 200, "New entry accessible");
        check(cache.stats().evictions == 1, "Eviction recorded");
        check(cache.remove(2), "Single node removed successfully");
        check(cache.size() == 0, "Cache returns to empty state");
    }

    // TEST 08: Clearing and reusing cache
    {
        section("TEST 08: Cache Clearing");

        CacheUnderTest cache(3);

        cache.put(1, 100);
        cache.put(2, 200);
        cache.put(3, 300);

        cache.clear();

        check(cache.size() == 0, "All entries cleared");
        check(cache.get(1) == std::nullopt, "Cleared entry inaccessible");
        check(cache.stats().evictions == 0, "Clearing does not count as eviction");

        cache.clear();

        check(cache.size() == 0, "Clearing an empty cache is safe");

        cache.put(5, 500);

        check(cache.get(5) == 500, "Cache can be reused after clearing");
        check(cache.size() == 1, "Size correct after reuse");
    }

    // TEST 09: Statistics accuracy
    {
        section("TEST 09: Statistics");

        CacheUnderTest cache(2);

        cache.put(1, 100);
        cache.put(2, 200);

        cache.get(1);
        cache.get(2);
        cache.get(99);

        cache.put(3, 300);

        CacheUnderTest::Stats stats = cache.stats();

        check(stats.hits == 2, "Correct hit count");
        check(stats.misses == 1, "Correct miss count");
        check(stats.evictions == 1, "Correct eviction count");

        std::cout << "\n  Recorded Statistics:\n";
        std::cout << "    Hits:      " << stats.hits << '\n';
        std::cout << "    Misses:    " << stats.misses << '\n';
        std::cout << "    Evictions: " << stats.evictions << '\n';
    }

    // TEST 10: Repeated operations
    {
        section("TEST 10: Stress Test");

        CacheUnderTest cache(100);

        for (int i = 0; i < 100000; i++) {
            cache.put(i, i * 2);
        }

        check(cache.size() == 100, "Capacity maintained after 100,000 inserts");
        check(cache.get(99999) == 199998, "Most recent entry accessible");
        check(cache.get(0) == std::nullopt, "Oldest entry evicted");
        check(cache.stats().evictions == 99900, "Correct total eviction count");

        cache.clear();

        check(cache.size() == 0, "Cache cleared after stress test");
    }

    // FINAL REPORT
    std::cout << "\n========================================\n";
    std::cout << "             TEST SUMMARY               \n";
    std::cout << "========================================\n";

    std::cout << "  Total tests: " << passed + failed << '\n';
    std::cout << "  Passed:      " << passed << '\n';
    std::cout << "  Failed:      " << failed << '\n';

    double passRate =
        100.0 * passed / (passed + failed);

    std::cout << "  Pass rate:   " << passRate << "%\n";

    std::cout << "----------------------------------------\n";

    if (failed == 0) {
        std::cout << "  STATUS: ALL TESTS PASSED\n";
    } else {
        std::cout << "  STATUS: TEST FAILURE DETECTED\n";
    }

    std::cout << "========================================\n";

    return failed == 0 ? 0 : 1;
}