#pragma once

#include "LRUCache.hpp"

#if defined(USE_FULLY_RECYCLED_CACHE)
    #include "FullyRecycledLRUCache.hpp"
    using CacheUnderTest = FullyRecycledLRUCache;

#elif defined(USE_RECYCLED_CACHE)
    #include "RecycledLRUCache.hpp"
    using CacheUnderTest = RecycledLRUCache;

#elif defined(USE_INDEXED_CACHE)
    #include "IndexedLRUCache.hpp"
    using CacheUnderTest = IndexedLRUCache;

#else
    using CacheUnderTest = LRUCache;
#endif