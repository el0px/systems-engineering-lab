#pragma once

#include "LRUCache.hpp"
#include <vector>
#include <limits>

class IndexedLRUCache {
public:
    using Stats = LRUCache::Stats;

    explicit IndexedLRUCache(std::size_t capacity)
        : capacity(capacity) {
        nodes.reserve(capacity);
    }

    std::size_t size() const {
        return cache.size();
    }

    std::optional<int> get(int key) {
        if (!cache.contains(key)) {
            misses++;
            return std::nullopt;
        }

        hits++;

        Index index = cache.at(key);
        moveToFront(index);

        return nodes[index].value;
    }

    void put(int key, int value) {
        if (capacity == 0) {
            return;
        }

        // Update existing entry
        if (cache.contains(key)) {
            Index index = cache.at(key);

            nodes[index].value = value;
            moveToFront(index);
            return;
        }

        Index index;

        // Recycle the least recently used node
        if (cache.size() >= capacity) {
            index = tail;

            cache[key] = index;
            cache.erase(nodes[index].key);

            detach(index);

            evictions++;
        }

        // Reuse a previously removed storage slot
        else if (freeHead != NONE) {
            index = freeHead;

            cache[key] = index;
            freeHead = nodes[index].next;
        }

        // Create a new storage slot
        else {
            index = nodes.size();

            cache[key] = index;
            nodes.push_back(Node{});
        }

        nodes[index] = Node{key, value, NONE, NONE};

        attachToFront(index);
    }

    bool remove(int key) {
        if (!cache.contains(key)) {
            return false;
        }

        Index index = cache.at(key);

        detach(index);
        cache.erase(key);

        // Save the slot for future reuse
        nodes[index].next = freeHead;
        freeHead = index;

        return true;
    }

    void clear() {
        cache.clear();
        nodes.clear();

        head = NONE;
        tail = NONE;
        freeHead = NONE;
    }

    Stats stats() const {
        return Stats{hits, misses, evictions};
    }

private:
    using Index = std::size_t;

    static constexpr Index NONE =
        std::numeric_limits<Index>::max();

    struct Node {
        int key;
        int value;
        Index next;
        Index prev;
    };

    std::vector<Node> nodes;
    std::unordered_map<int, Index> cache;

    std::size_t capacity;

    Index head = NONE;
    Index tail = NONE;
    Index freeHead = NONE;

    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;

    void detach(Index index) {
        Node& node = nodes[index];

        if (node.prev != NONE) {
            nodes[node.prev].next = node.next;
        } else {
            head = node.next;
        }

        if (node.next != NONE) {
            nodes[node.next].prev = node.prev;
        } else {
            tail = node.prev;
        }
    }

    void attachToFront(Index index) {
        nodes[index].prev = NONE;
        nodes[index].next = head;

        if (head != NONE) {
            nodes[head].prev = index;
        } else {
            tail = index;
        }

        head = index;
    }

    void moveToFront(Index index) {
        if (index == head) {
            return;
        }

        detach(index);
        attachToFront(index);
    }
};