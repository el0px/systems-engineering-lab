#include "AdaptiveLRUV6.hpp"
#include <cstdlib>
#include <new>
#include <limits>
#include <iostream>
#include <iomanip>

// Separate single-threaded allocation-counting executable, not a timer.
namespace meter {
struct alignas(std::max_align_t) Header { std::size_t bytes; bool tracked; };
struct Totals { std::size_t live=0, peak=0, allocations=0, frees=0, bytes=0; };
Totals totals;
bool active=false;
void* allocate(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max()-sizeof(Header)) throw std::bad_alloc();
    auto* raw = std::malloc(sizeof(Header) + (bytes ? bytes : 1));
    if (!raw) throw std::bad_alloc();
    auto* h = ::new(raw) Header{bytes,active};
    if (active) {
        totals.live += bytes; totals.bytes += bytes; ++totals.allocations;
        totals.peak = std::max(totals.peak,totals.live);
    }
    return h+1;
}
void release(void* p) noexcept {
    if (!p) return;
    auto* h = static_cast<Header*>(p)-1;
    if (h->tracked) { totals.live -= h->bytes; ++totals.frees; }
    std::free(h);
}
}
void* operator new(std::size_t n) { return meter::allocate(n); }
void* operator new[](std::size_t n) { return meter::allocate(n); }
void operator delete(void* p) noexcept { meter::release(p); }
void operator delete[](void* p) noexcept { meter::release(p); }
void operator delete(void* p, std::size_t) noexcept { meter::release(p); }
void operator delete[](void* p, std::size_t) noexcept { meter::release(p); }

struct Report {
    std::size_t objectBytes, prefill, finalBytes, peak, allocs, frees, remaining, requested;
    std::uint64_t switches;
};

template<class Cache>
Report workload(Cache& cache, int capacity) {
    for (int i=0;i<capacity;++i) cache.put(i,i);
    Report r{};
    r.objectBytes=sizeof(Cache);
    r.prefill=meter::totals.live;
    const auto before=meter::totals;
    for (int i=0;i<50000;++i) cache.get(i%capacity);
    for (int i=0;i<100000;++i) cache.put(capacity+i,i);
    for (int i=0;i<50000;++i) cache.get(100000+i%capacity);
    r.finalBytes=meter::totals.live;
    r.peak=meter::totals.peak;
    r.allocs=meter::totals.allocations-before.allocations;
    r.frees=meter::totals.frees-before.frees;
    r.requested=meter::totals.bytes-before.bytes;
    if constexpr (requires {cache.switches();}) r.switches=cache.switches();
    return r;
}

template<class Cache>
Report measure(int capacity) {
    meter::totals={}; meter::active=true;
    Report r{};
    { Cache cache(capacity); r=workload(cache,capacity); }
    meter::active=false; r.remaining=meter::totals.live;
    return r;
}
Report measureV6(int capacity) {
    meter::totals={}; meter::active=true;
    Report r=withV6Cache(capacity,[&](auto& cache){return workload(cache,capacity);});
    meter::active=false; r.remaining=meter::totals.live;
    return r;
}
void print(const char* name, const Report& r) {
    std::cout<<std::left<<std::setw(17)<<name<<std::right
        <<std::setw(9)<<r.objectBytes<<std::setw(12)<<r.prefill<<std::setw(12)<<r.finalBytes
        <<std::setw(12)<<r.peak<<std::setw(12)<<r.allocs<<std::setw(12)<<r.frees
        <<std::setw(14)<<r.requested<<std::setw(10)<<r.switches<<std::setw(10)<<r.remaining<<'\n';
    if(r.remaining!=0) throw std::runtime_error("Tracked heap bytes remain after destruction");
}
int main(){
    std::cout<<"=== CACHE MEMORY PROFILE (requested bytes; not RSS) ===\n"
             <<"Workload after prefill: 50k reads, 100k unique puts, 50k reads.\n"
             <<"All heap fields in bytes except allocation/free/switch counts.\n";
    for(int cap:{16,256,4096}){
        std::cout<<"\nCapacity "<<cap<<'\n'<<std::left<<std::setw(17)<<"Engine"<<std::right
            <<std::setw(9)<<"Object"<<std::setw(12)<<"Prefill"<<std::setw(12)<<"Final"<<std::setw(12)<<"Peak"
            <<std::setw(12)<<"Allocations"<<std::setw(12)<<"Frees"<<std::setw(14)<<"Bytes alloc."
            <<std::setw(10)<<"Switches"<<std::setw(10)<<"Remaining"<<'\n';
        print("Static V5",measure<AdaptiveHashCache>(cap));
        print("Static vector",measure<AdaptiveVectorCache>(cap));
        print("Adaptive V4",measure<AdaptiveLRUCache>(cap));
        print("Adaptive V6",measureV6(cap));
    }
}
