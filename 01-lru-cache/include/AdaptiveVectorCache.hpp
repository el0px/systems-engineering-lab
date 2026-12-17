#pragma once
#include "AdaptiveHashCache.hpp"
#include <vector>
#include <utility>
#include <optional>

class AdaptiveVectorCache {
public:
    using Stats = AdaptiveHashCache::Stats;
    explicit AdaptiveVectorCache(std::size_t capacity) : capacity(capacity) {
        entries.reserve(capacity);
    }
    std::size_t size() const { return entries.size(); }
    Stats stats() const { return counters; }
    std::vector<std::pair<int, int>> snapshot() const { return entries; }

    std::optional<int> get(int key) {
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->first == key) {
                auto entry = *it;
                entries.erase(it);
                entries.push_back(entry);
                ++counters.hits;
                return entry.second;
            }
        }
        ++counters.misses;
        return std::nullopt;
    }
    void put(int key, int value) {
        if (capacity == 0) return;
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->first == key) {
                entries.erase(it);
                entries.push_back({key, value});
                return;
            }
        }
        if (entries.size() == capacity) {
            entries.erase(entries.begin());
            ++counters.evictions;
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
    void clear() { entries.clear(); }

private:
    std::size_t capacity;
    std::vector<std::pair<int, int>> entries; // LRU -> MRU
    Stats counters{0, 0, 0};
};
