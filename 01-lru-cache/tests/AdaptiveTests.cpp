#include "AdaptiveLRUCache.hpp"
#include <iostream>
#include <random>
#include <stdexcept>

using Engine = AdaptiveLRUCache::Engine;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void compare(const AdaptiveLRUCache& actual, const AdaptiveVectorCache& reference) {
    auto a = actual.stats(), b = reference.stats();
    check(actual.size() == reference.size(), "Size mismatch");
    check(actual.snapshot() == reference.snapshot(), "LRU order or value mismatch");
    check(a.hits == b.hits && a.misses == b.misses && a.evictions == b.evictions,
          "Statistics mismatch");
}

void randomized(std::size_t capacity, unsigned seed) {
    AdaptiveLRUCache actual(capacity, false);
    AdaptiveVectorCache reference(capacity);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> op(0, 99), key(-40, 40), value(-1000, 1000);
    for (int i = 0; i < 100000; ++i) {
        int choice = op(rng), k = key(rng), v = value(rng);
        if (choice < 40) { actual.put(k, v); reference.put(k, v); }
        else if (choice < 79) check(actual.get(k) == reference.get(k), "Get mismatch");
        else if (choice < 96) check(actual.remove(k) == reference.remove(k), "Remove mismatch");
        else if (choice < 98) { actual.clear(); reference.clear(); }
        else actual.switchTo(actual.engine() == Engine::Hash ? Engine::Vector : Engine::Hash);
        compare(actual, reference);
    }
    std::cout << "[PASS] Capacity " << capacity << ", seed " << seed
              << ": 100,000 operations; " << actual.switches() << " forced migrations\n";
}

void automatic(std::size_t capacity) {
    AdaptiveLRUCache actual(capacity);
    AdaptiveVectorCache reference(capacity);
    for (int i = 0; i < 20000; ++i) {
        actual.put(i, i); reference.put(i, i);
        compare(actual, reference);
    }
    if (capacity == 16) check(actual.engine() == Engine::Vector, "Expected vector after write phase");
    for (int i = 0; i < 20000; ++i) {
        int key = 19999 - i % static_cast<int>(capacity);
        check(actual.get(key) == reference.get(key), "Read phase mismatch");
        compare(actual, reference);
    }
    check(actual.engine() == Engine::Hash, "Expected hash after read phase");
    check(actual.switches() == (capacity == 16 ? 2u : 0u), "Unexpected switch count");
    std::cout << "[PASS] Automatic policy capacity " << capacity << ": "
              << actual.switches() << " switches, 40,000 operations\n";
}

int main() {
    try {
        for (std::size_t c : {0u, 1u, 3u, 16u, 256u})
            for (unsigned seed : {42u, 2026u}) randomized(c, seed);
        automatic(16);
        automatic(256);
        std::cout << "ALL ADAPTIVE TESTS PASSED (1,080,000 operations)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
