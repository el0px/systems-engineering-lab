#include <vector>
#include <utility>
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <optional>
#include <utility>

class AdaptiveHashCache {
public:
    struct Stats {
        std::uint64_t hits;
        std::uint64_t misses;
        std::uint64_t evictions;
        
    };
    Stats stats() const {
        return Stats{hits, misses, evictions};
    }
    
    AdaptiveHashCache(const AdaptiveHashCache&) = delete;
    AdaptiveHashCache& operator=(const AdaptiveHashCache&) = delete;
    AdaptiveHashCache(std::size_t capacity) : capacity(capacity){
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
        Node* node = cache.at(key);
        moveToFront(node);
        return node->value;
    }

    void put(int key, int value) {
        if(capacity == 0) {
            return;
        }

        if(cache.contains(key)) {
            Node* node = cache.at(key);
            node->value = value;
            moveToFront(node);
            return;
        }

        if (cache.size() >= capacity) {
            Node* recycledNode = tail;

            auto entry = cache.extract(recycledNode->key);

            entry.key() = key;
            cache.insert(std::move(entry));

            recycledNode->key = key;
            recycledNode->value = value;

            moveToFront(recycledNode);

            evictions++;
            return;
        }
        Node* newNode = new Node{key, value, nullptr, nullptr};
        cache[key] = newNode;
        
        if(head == nullptr) {
            head = newNode;
            tail = newNode;
        }
        else{
            newNode->next = head;
            head->prev = newNode;
            head = newNode;
        }
    }

    bool remove(int key) {
        if(!cache.contains(key)){
            return false;
        }

        Node* node = cache.at(key);

        if (node->prev != nullptr) {
            node->prev->next = node->next;
        } else {
            head = node->next;
        }
        if(node->next != nullptr) {
            node->next->prev = node->prev;
        } else {
            tail = node->prev;
        }

        cache.erase(key);
        delete node;
        return true;
    }

    void clear() {
        while(cache.size() != 0) {
            evictTail();
        }
    }
    ~AdaptiveHashCache() {
        clear();
    }

    // Export least-recent to most-recent without changing recency or statistics.
    std::vector<std::pair<int, int>> snapshot() const {
        std::vector<std::pair<int, int>> result;
        result.reserve(cache.size());
        for (const Node* node = tail; node != nullptr; node = node->prev) {
            result.emplace_back(node->key, node->value);
        }
        return result;
    }

private:
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    struct Node {
        int key;
        int value;
        Node* next;
        Node* prev;
    };

    std::unordered_map<int, Node*> cache;
    std::size_t capacity;
    Node* head = nullptr;
    Node* tail = nullptr;

    void moveToFront(Node* node) {
        if(node == head) {
            return;
        }

        // Change the pointers of next and prev nodes to point to each other
        // Also check to make sure the next isnt null if so set the tail to the prev
        node->prev->next = node->next;
        if(node->next == nullptr) {
            tail = node->prev;
        }
        else{
            node->next->prev = node->prev;
        }

        // Attach node to front
        node->prev = nullptr;
        node->next = head;
        head->prev = node;
        head = node;
    }

    void evictTail() {
        if(tail == nullptr) {
            return;
        }
        Node* oldTail = tail;
        tail = tail->prev;
        if (tail != nullptr) {
            tail->next = nullptr;
        } else {
            head = nullptr;
        }
        cache.erase(oldTail->key);
        delete oldTail;

        
    }


};