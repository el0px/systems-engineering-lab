#pragma once
#include "AdaptiveLRUCache.hpp"
#include <algorithm>
#include "AdaptiveVectorCache.hpp"
#include <chrono>
#include <memory>
#include <cstdint>

class AdaptiveLRUV6 {
public:
    using Stats = AdaptiveHashCache::Stats;
    using Engine = AdaptiveLRUCache::Engine;

    explicit AdaptiveLRUV6(std::size_t capacity, bool automatic = true)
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
        resetObservation();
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
        resetObservation();
        const double elapsed = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - start).count();
        migrationTime += elapsed;
        migrationEstimate = 0.75 * migrationEstimate + 0.25 * elapsed;
        return true;
    }

private:
    // Pilot model calibrated to previously measured capacity-16 workloads.
    // These are estimates, not per-operation timing measurements.
    static constexpr unsigned SAMPLE = 128;
    static constexpr unsigned MAX_GAP = 256;
    static constexpr double HORIZON = 1024.0;
    static constexpr double MARGIN_NS = 0.20;
    std::size_t capacity;
    bool monitor;
    std::unique_ptr<AdaptiveHashCache> hash;
    std::unique_ptr<AdaptiveVectorCache> vector;
    Stats history{0, 0, 0};
    unsigned samples = 0, reads = 0, gap = 0, skip = 0, candidateWindows = 0;
    std::uint64_t switchCount = 0;
    double migrationTime = 0;
    double migrationEstimate = 800.0;

    void resetObservation() {
        samples = reads = gap = skip = candidateWindows = 0;
    }

    // Interpolate between pure eviction, mixed (40% reads), and hot-read
    // anchors. The mixed anchor accounts approximately for lookup misses,
    // updates and removals. It is not a universal cost model.
    static double estimatedCost(bool useHash, double readRatio) {
        const double write = useHash ? 7.24 : 4.55;
        const double mixed = useHash ? 12.70 : 11.22;
        const double read = useHash ? 3.81 : 8.20;
        if (readRatio < 0.4)
            return write + (mixed - write) * (readRatio / 0.4);
        return mixed + (read - mixed) * ((readRatio - 0.4) / 0.6);
    }

    void observe(bool read) {
        // Stable periods sample fewer operations. The countdown still costs
        // a branch/decrement; benchmark measures this rather than assuming free.
        if (skip != 0) { --skip; return; }
        reads += static_cast<unsigned>(read);
        if (++samples != SAMPLE) return;
        double ratio = static_cast<double>(reads) / SAMPLE;
        samples = reads = 0;
        double savings = estimatedCost(bool(hash), ratio)
                       - estimatedCost(!hash, ratio);
        if (savings > MARGIN_NS) {
            candidateWindows = std::min(16u, candidateWindows + 1);
        } else {
            candidateWindows = 0;
        }
        if (savings > MARGIN_NS &&
            (savings - MARGIN_NS) * HORIZON * candidateWindows > migrationEstimate) {
            switchTo(hash ? Engine::Vector : Engine::Hash);
            return;
        }
        // If the other engine looks preferable but switching isn't justified,
        // collect evidence immediately instead of sleeping through a change.
        if (savings > MARGIN_NS) { gap = skip = 0; return; }
        gap = gap == 0 ? SAMPLE : std::min(MAX_GAP, gap * 2);
        skip = gap;
    }
};

// If capacity is known before a hot loop, select the direct path once.
// Callers that need a uniform object interface can use AdaptiveLRUV6 instead.
template<class Work>
auto withV6Cache(std::size_t capacity, Work&& work) {
    if (capacity == 0 || capacity > 16) {
        AdaptiveHashCache cache(capacity);
        return std::forward<Work>(work)(cache);
    }
    AdaptiveLRUV6 cache(capacity);
    return std::forward<Work>(work)(cache);
}
