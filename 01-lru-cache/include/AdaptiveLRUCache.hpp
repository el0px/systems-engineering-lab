#pragma once
#include "AdaptiveHashCache.hpp"
#include "AdaptiveVectorCache.hpp"
#include <chrono>
#include <memory>
#include <cstdint>

class AdaptiveLRUCache {
public:
    using Stats = AdaptiveHashCache::Stats;
    enum class Engine { Hash, Vector };

    explicit AdaptiveLRUCache(std::size_t capacity, bool automatic = true)
        : capacity(capacity), monitor(automatic && capacity > 0 && capacity <= 16),
          hash(std::make_unique<AdaptiveHashCache>(capacity)) {}

    std::size_t size() const { return hash ? hash->size() : vector->size(); }
    std::optional<int> get(int key) {
        auto result = hash ? hash->get(key) : vector->get(key);
        if (monitor) observe(true);
        return result;
    }
    void put(int key, int value) {
        if (hash) hash->put(key, value); else vector->put(key, value);
        if (monitor) observe(false);
    }
    bool remove(int key) {
        bool result = hash ? hash->remove(key) : vector->remove(key);
        if (monitor) observe(false);
        return result;
    }
    void clear() {
        if (hash) hash->clear(); else vector->clear();
        // Clear is not treated as a workload sample. Historical stats survive.
        samples = reads = confirmations = 0;
    }
    Stats stats() const {
        auto current = hash ? hash->stats() : vector->stats();
        return {history.hits + current.hits, history.misses + current.misses,
                history.evictions + current.evictions};
    }
    auto snapshot() const {
        return hash ? hash->snapshot() : vector->snapshot();
    }
    Engine engine() const { return hash ? Engine::Hash : Engine::Vector; }
    std::uint64_t switches() const { return switchCount; }
    double migrationNs() const { return migrationTime; }

    // Also used by tests and the phase-aware comparison policy.
    // Returns false when no switch was necessary.
    bool switchTo(Engine target) {
        if (target == engine()) return false;
        auto start = std::chrono::steady_clock::now();
        auto ordered = snapshot(); // LRU -> MRU; no get() calls.
        auto before = stats();

        // Construct and populate replacement before destroying the old engine.
        if (target == Engine::Hash) {
            auto replacement = std::make_unique<AdaptiveHashCache>(capacity);
            for (const auto& [key, value] : ordered) replacement->put(key, value);
            vector.reset();
            hash = std::move(replacement);
        } else {
            auto replacement = std::make_unique<AdaptiveVectorCache>(capacity);
            for (const auto& [key, value] : ordered) replacement->put(key, value);
            hash.reset();
            vector = std::move(replacement);
        }
        history = before; // The replacement starts with zero hits/misses/evictions.
        ++switchCount;
        samples = reads = confirmations = 0;
        migrationTime += std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - start).count();
        return true;
    }

private:
    static constexpr unsigned WINDOW = 4096;
    static constexpr unsigned REQUIRED_WINDOWS = 2;
    std::size_t capacity;
    bool monitor;
    std::unique_ptr<AdaptiveHashCache> hash;
    std::unique_ptr<AdaptiveVectorCache> vector;
    Stats history{0, 0, 0};
    unsigned samples = 0, reads = 0, confirmations = 0;
    std::uint64_t switchCount = 0;
    double migrationTime = 0;

    void observe(bool read) {
        reads += static_cast<unsigned>(read);
        if (++samples != WINDOW) return;

        // Hysteresis: below 45% reads favors vector; above 65% favors hash.
        // Integer arithmetic avoids division in the controller.
        bool favorOther = hash ? (100 * reads < 45 * WINDOW)
                               : (100 * reads > 65 * WINDOW);
        samples = reads = 0;
        if (!favorOther) {
            confirmations = 0;
            return;
        }
        if (++confirmations >= REQUIRED_WINDOWS) {
            confirmations = 0;
            switchTo(hash ? Engine::Vector : Engine::Hash);
        }
    }
};
