#include "AdaptiveLRUV6.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Engine = AdaptiveLRUCache::Engine;
using Stats = AdaptiveLRUCache::Stats;
enum class Kind { Read, Write, Mixed };
enum class Op { Get, Put, Remove };
struct Operation { Op type; int key; int value; };
struct Phase { Kind kind; std::vector<Operation> ops; };
struct Scenario { std::string name; std::vector<Phase> phases; };
struct Result {
    double ns;
    std::uint64_t checksum;
    Stats stats;
    std::vector<std::pair<int,int>> snapshot;
    std::uint64_t switches;
    double migrationNs;
};

// All workload generation is outside timed sections. The read-only phases
// target keys inserted by the most recent pure-write phase (or prefill).
Scenario generate(std::string name, int capacity,
                  const std::vector<std::pair<Kind,int>>& plan) {
    Scenario scenario{std::move(name), {}};
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> percent(0,99), slot(0, capacity-1),
                                       hot(0, std::min(capacity,8)-1), mixed(0, 2*capacity-1);
    int next = capacity, readBase = 0;
    for (auto [kind,count] : plan) {
        Phase phase{kind, {}};
        phase.ops.reserve(count);
        for (int i=0; i<count; ++i) {
            if (kind == Kind::Write) {
                phase.ops.push_back({Op::Put, next, next});
                ++next;
            } else if (kind == Kind::Read) {
                int offset = percent(rng) < 90 ? hot(rng) : slot(rng);
                phase.ops.push_back({Op::Get, readBase+offset, 0});
            } else {
                int p = percent(rng), key = readBase + mixed(rng);
                phase.ops.push_back({p<45 ? Op::Put : p<85 ? Op::Get : Op::Remove, key, i});
            }
        }
        if (kind == Kind::Write) readBase = next - capacity;
        scenario.phases.push_back(std::move(phase));
    }
    return scenario;
}

// 0=static hash, 1=static vector, 2=V4, 3=phase-aware, 4=V6.
template<class Cache>
Result run(Cache& cache, const Scenario& scenario, int capacity, bool phaseAware = false) {
    for (int i=0; i<capacity; ++i) cache.put(i,i);
    std::uint64_t checksum = 0;
    auto start = std::chrono::steady_clock::now();
    for (const auto& phase : scenario.phases) {
        if constexpr (requires { cache.switchTo(Engine::Hash); }) {
            if (phaseAware) {
                // This comparator knows the current phase, not future timings.
                cache.switchTo(capacity <= 16 && phase.kind != Kind::Read
                               ? Engine::Vector : Engine::Hash);
            }
        }
        for (const auto& op : phase.ops) {
            switch (op.type) {
                case Op::Get: {
                    auto v = cache.get(op.key);
                    checksum += v ? static_cast<std::uint64_t>(*v) + 1 : 0;
                    break;
                }
                case Op::Put: cache.put(op.key, op.value); break;
                case Op::Remove: checksum += cache.remove(op.key); break;
            }
        }
    }
    auto end = std::chrono::steady_clock::now();
    Result r{std::chrono::duration<double,std::nano>(end-start).count(),
             checksum, cache.stats(), cache.snapshot(), 0, 0};
    if constexpr (requires { cache.switches(); }) {
        r.switches = cache.switches();
        r.migrationNs = cache.migrationNs();
    }
    return r;
}

Result runVariant(int type, const Scenario& scenario, int capacity) {
    if (type == 0) { AdaptiveHashCache cache(capacity); return run(cache,scenario,capacity); }
    if (type == 1) { AdaptiveVectorCache cache(capacity); return run(cache,scenario,capacity); }
    if (type == 4) return withV6Cache(capacity, [&](auto& cache) { return run(cache,scenario,capacity); });
    AdaptiveLRUCache cache(capacity, type == 2);
    return run(cache,scenario,capacity,type == 3);
}

bool same(const Result& a, const Result& b) {
    return a.checksum == b.checksum && a.snapshot == b.snapshot &&
           a.stats.hits == b.stats.hits && a.stats.misses == b.stats.misses &&
           a.stats.evictions == b.stats.evictions;
}

void compare(const Scenario& scenario, int capacity) {
    std::size_t operations = 0;
    for (const auto& p : scenario.phases) operations += p.ops.size();
    constexpr int repetitions = 10;
    std::array<std::vector<Result>,5> runs;
    for (int rep=0; rep<repetitions; ++rep) {
        std::array<Result,5> round;
        // Rotate order so each engine occupies each timing position twice.
        for (int offset=0; offset<5; ++offset) {
            int type = (rep + offset) % 5;
            round[type] = runVariant(type,scenario,capacity);
        }
        for (int i=0; i<5; ++i) {
            if (!same(round[0],round[i])) throw std::runtime_error("Benchmark mismatch: " + scenario.name);
        }
        for (int i=0; i<5; ++i) runs[i].push_back(std::move(round[i]));
    }
    std::array<double,5> times{};
    std::cout << "\n" << scenario.name << " | capacity " << capacity << " | " << operations
              << " ops | " << repetitions << " repeats\n";
    std::cout << std::left << std::setw(17) << "Engine" << std::right << std::setw(12) << "ns/op"
              << std::setw(12) << "M ops/s" << std::setw(12) << "Switches"
              << std::setw(17) << "Migration us" << std::setw(15) << "Min ns/op" << std::setw(15) << "Max ns/op" << '\n';
    const std::array<const char*,5> names{"Static V5", "Static vector", "Adaptive V4", "Phase-aware", "Adaptive V6"};
    for (int i=0;i<5;++i) {
        auto& group = runs[i];
        std::sort(group.begin(),group.end(),[](const Result& a,const Result& b){return a.ns < b.ns;});
        const auto& lo=group[repetitions/2-1]; const auto& hi=group[repetitions/2];
        times[i] = (lo.ns+hi.ns)/2.0/operations;
        double migration = (lo.migrationNs+hi.migrationNs)/2000.0;
        std::cout << std::left << std::setw(17) << names[i] << std::right << std::fixed << std::setprecision(2)
                  << std::setw(12) << times[i] << std::setw(12) << 1000.0/times[i]
                  << std::setw(12) << hi.switches << std::setw(17) << migration
                  << std::setw(15) << group.front().ns/operations << std::setw(15) << group.back().ns/operations << '\n';
    }
    std::cout << "V6 speedup vs V4: " << times[2]/times[4] << "x | V6 vs fastest static: " << std::min(times[0],times[1])/times[4]
              << "x | validation: MATCH\n";
}

int main() {
    try {
        using K = Kind;
        std::cout << "=== V6 ADAPTIVE LRU BENCHMARK ===\n";
        std::cout << "All timing includes dispatch, monitoring and any migration.\n";
        for (int capacity : {16,256,8}) {
            constexpr int N = 262144;
            compare(generate("A: Read -> eviction",capacity,{{K::Read,N/2},{K::Write,N/2}}),capacity);
            compare(generate("B: Eviction -> read",capacity,{{K::Write,N/2},{K::Read,N/2}}),capacity);
            std::vector<std::pair<K,int>> alternating, rapid;
            for (int i=0;i<8;++i) alternating.push_back({i%2?K::Write:K::Read,N/8});
            for (int i=0;i<256;++i) rapid.push_back({i%2?K::Write:K::Read,N/256});
            compare(generate("C: Alternating long phases",capacity,alternating),capacity);
            compare(generate("D: Stable mixed",capacity,{{K::Mixed,N}}),capacity);
            compare(generate("E: Rapid changes",capacity,rapid),capacity);
            compare(generate("F: Stable reads",capacity,{{K::Read,N}}),capacity);
            // Holdout: irregular phase lengths and kinds, fixed seed independent of keys.
            std::mt19937 phaseRng(601);
            std::uniform_int_distribution<int> len(192,8192), kind(0,2);
            std::vector<std::pair<K,int>> irregular;
            for (int remaining=N; remaining>0;) {
                int count=std::min(remaining,len(phaseRng));
                irregular.push_back({static_cast<K>(kind(phaseRng)),count});
                remaining-=count;
            }
            compare(generate("G: Irregular holdout",capacity,irregular),capacity);
        }
        std::cout << "ALL BENCHMARK VALIDATIONS MATCHED\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
