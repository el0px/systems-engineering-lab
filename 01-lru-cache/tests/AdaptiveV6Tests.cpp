#include "AdaptiveLRUV6.hpp"
#include <type_traits>
#include <iostream>
#include <random>
#include <stdexcept>

using Engine = AdaptiveLRUV6::Engine;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void compare(const AdaptiveLRUV6& actual, const AdaptiveVectorCache& reference) {
    auto a = actual.stats(), b = reference.stats();
    check(actual.size() == reference.size(), "Size mismatch");
    check(actual.snapshot() == reference.snapshot(), "LRU order or value mismatch");
    check(a.hits == b.hits && a.misses == b.misses && a.evictions == b.evictions,
          "Statistics mismatch");
}

void randomized(std::size_t capacity, unsigned seed, bool autoPolicy = false) {
    AdaptiveLRUV6 actual(capacity, autoPolicy);
    AdaptiveVectorCache reference(capacity);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> op(0, 99), key(-40, 40), value(-1000, 1000);
    for (int i = 0; i < 100000; ++i) {
        int choice = op(rng), k = key(rng), v = value(rng);
        if (choice < 40) { actual.put(k, v); reference.put(k, v); }
        else if (choice < 79) check(actual.get(k) == reference.get(k), "Get mismatch");
        else if (choice < 96) check(actual.remove(k) == reference.remove(k), "Remove mismatch");
        else if (choice < 98) { actual.clear(); reference.clear(); }
        else if (!autoPolicy) actual.switchTo(actual.engine() == Engine::Hash ? Engine::Vector : Engine::Hash);
        else { actual.put(k,v); reference.put(k,v); }
        compare(actual, reference);
    }
    std::cout << "[PASS] Capacity " << capacity << ", seed " << seed
              << (autoPolicy ? " automatic" : " forced") << ": 100,000 operations; " << actual.switches() << " migrations\n";
}

void automatic(std::size_t capacity) {
    AdaptiveLRUV6 actual(capacity);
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
        randomized(16, 2027, true);
        randomized(8, 2028, true);
        automatic(16);
        automatic(256);
        check(withV6Cache(256, [](auto& cache) {
            cache.put(1, 2);
            return std::is_same_v<std::remove_reference_t<decltype(cache)>, AdaptiveHashCache>
                && cache.get(1) == 2;
        }), "Direct hash path failed");
        check(withV6Cache(16, [](auto& cache) {
            cache.put(1, 2);
            return std::is_same_v<std::remove_reference_t<decltype(cache)>, AdaptiveLRUV6>
                && cache.get(1) == 2;
        }), "Adaptive path failed");
        std::cout << "ALL V6 TESTS PASSED (1,280,000 operations plus direct-path checks)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
