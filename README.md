# Project 001 — LRU Cache Engine

A C++20 systems-engineering experiment exploring the practical costs of memory allocation, data layout, and runtime architecture selection. The project begins with a manually managed doubly linked list and hash table and evolves into a cost-aware adaptive cache. All implementations retain least-recently-used (LRU) eviction semantics.

## Results at a glance

- **55/55** deterministic checks and **500,000** differential operations passed on the original cache, with no sanitizer diagnostics reported.
- **1,280,000** V6 correctness operations plus direct-path checks passed, including **20,255** forced migrations. All **21** V6 benchmark scenarios matched their reference results.
- Fully recycled V5 reduced average continuous-eviction time from **13.07 to 7.32 ns/op** at capacity 4,096 (about **44% lower**, or **1.79× throughput**).
- V6 achieved lower median time than V4 in **19 of 21** scenarios, and beat the fastest static engine in the tested long-phase workloads at capacities 8 and 16. It did not consistently beat static engines on other workloads.
- V5 recorded **zero additional tracked heap allocations** during a prefilled, 200,000-operation read/unique-put/read workload. It still uses heap memory and can allocate when inserting into an unfilled cache.

These are local, synthetic, single-threaded measurements, not production latency guarantees or a claim of universal superiority.

## Architecture evolution

| Version | Design | Engineering question |
|---|---|---|
| V0 | `LRUCache.hpp`: hash table + custom pointer-linked list | Can lookup, recency changes and eviction avoid list traversal? |
| V1 | Vector reference in tests and benchmarks; `AdaptiveVectorCache.hpp` for migration | When does contiguous storage outweigh linear scans and shifting? |
| V2 | `RecycledLRUCache.hpp`: reuse the least-recent list node | How much does list-node allocation contribute to eviction costs? |
| V3 | `IndexedLRUCache.hpp`: vector-backed nodes, index links, free-slot chain | Can contiguous storage retain average constant-time operations? |
| V4 | `AdaptiveLRUCache.hpp`: fixed-window controller | Can switching between static engines offset its overhead? |
| V5 | `FullyRecycledLRUCache.hpp`: recycle list and hash-table nodes | Can steady-state eviction avoid per-entry allocation? |
| V6 | `AdaptiveLRUV6.hpp`: sampled, cost-aware controller | Can adaptation become more responsive and less expensive? |

### V0: the baseline

```text
unordered_map<int, Node*>
    key ──────► node in doubly linked list

MRU / head ◄── [key,value] ⇄ [key,value] ⇄ [key,value] ──► tail / LRU
```

Each node stores its key, value, and two neighbor pointers. The key is needed to remove the corresponding hash mapping during eviction. The hash table provides direct access to a node; the list provides constant-time detachment and attachment. Raw allocations are freed on removal, clearing and destruction; copying is disabled to prevent shared ownership and double frees.

The public operations are `get`, `put`, `remove`, `size`, `clear`, and `stats`. A missing `get` returns `std::nullopt`; an existing `put` updates recency without growing the cache. Zero capacity rejects insertions. Hits and misses count retrievals only; evictions count removals made for capacity, not explicit removal or clearing. Statistics survive clearing.

| Operation | Pointer/indexed cache | Vector reference |
|---|---|---|
| Lookup and recency update | O(1) average | O(n) |
| Insert/update | O(1) average, amortized | O(n) |
| Remove | O(1) average | O(n) |
| Size / stats | O(1) | O(1) |
| Clear | O(n) average for pointer baseline | At most O(n) |
| Space | O(capacity) | O(capacity) |

Hash operations have worst-case collision and resizing costs; average complexity is not a latency bound. Adaptive migration additionally costs O(n) average when it occurs.

### Recycling and adaptation

V2 reuses the least-recent linked-list node. V5 additionally extracts the corresponding C++17 `unordered_map` node handle, changes the key, and reinserts it without recreating that entry. V3 instead keeps list nodes in reserved contiguous storage with a free-slot chain.

V4 starts with the hash engine and monitors small caches (capacities 1–16). Two 4,096-operation windows below 45% reads favor the vector, and two above 65% favor the hash engine. V6 samples 128 operations and backs off by skipping up to 256 operations during stable periods. It uses pilot measurements to estimate the costs of both engines and considers migration only if:

```text
(estimated current ns/op − alternative ns/op − margin) × projected horizon
    > estimated migration cost
```

The horizon grows with sustained evidence; the cost estimate is updated after migrations. The policy is heuristic, not a proven optimal controller. The snapshot-enabled hash engine is generated from V5 by `prepare_adaptive.py`. Migration exports LRU-to-MRU order without accessing entries through `get`, reconstructs the destination, and retains cumulative statistics. `withV6Cache` selects the static hash path before entering a workload for capacity zero or above 16; the uniform wrapper still has dispatch overhead.

## Build and test

Requirements: a C++20 compiler, CMake 3.20+, and Python 3 (for generating the snapshot header if missing). Linux/WSL is the tested environment for sanitizers. Run these commands from `01-lru-cache`:

```bash
# Debug correctness build with ASan/UBSan and leak detection
cmake -S . -B /tmp/lru-debug -DCMAKE_BUILD_TYPE=Debug \
  -DLRU_ENABLE_SANITIZERS=ON -DLRU_BUILD_BENCHMARKS=OFF
cmake --build /tmp/lru-debug --parallel 2
ctest --test-dir /tmp/lru-debug --output-on-failure

# Optimized build for benchmarking
cmake -S . -B /tmp/lru-release -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/lru-release --parallel 2
ctest --test-dir /tmp/lru-release --output-on-failure
```

The CMake configuration registers ten test executables: deterministic and randomized suites for V0, V2, V3, V5, plus the V4 and V6 adaptive suites. The vector serves as a reference/comparator. The GitHub Actions workflow builds release and sanitizer configurations and runs CTest on Linux. Performance numbers are collected locally rather than asserted as CI thresholds.

```bash
# Reproduce timing and memory experiments (Bash/WSL)
set -o pipefail
mkdir -p results
/tmp/lru-release/CacheBenchmarkPointer       | tee results/benchmark_pointer_retest.txt
/tmp/lru-release/CacheBenchmarkRecycled      | tee results/benchmark_recycled.txt
/tmp/lru-release/CacheBenchmarkIndexed       | tee results/benchmark_indexed.txt
/tmp/lru-release/CacheBenchmarkFullyRecycled | tee results/benchmark_fully_recycled.txt
/tmp/lru-release/AdaptiveBenchmark           | tee results/benchmark_adaptive.txt
/tmp/lru-release/AdaptiveV6Benchmark         | tee results/benchmark_adaptive_v6.txt
/tmp/lru-release/AdaptiveMemoryProfile       | tee results/adaptive_memory_profile.txt
```

These commands overwrite the indicated reports; archive existing baseline results if retaining a separate rerun. The original scripts `run_adaptive.sh` and `run_adaptive_v6.sh` remain usable. For benchmark-only builds, `-DBUILD_TESTING=OFF` is supported; `-DLRU_BUILD_STATIC_EXPERIMENTS=OFF` skips the shared static suites.

## Performance experiments

### Static architecture comparison

Continuous eviction, average ns/op (lower is better). Each row uses the recorded median of three repetitions; the vector column is from the V5 run. Workload: one million unique insertions into a prefilled cache.

| Capacity | V0 pointer | V1 vector | V2 recycled | V3 indexed | V5 fully recycled |
|---:|---:|---:|---:|---:|---:|
| 16 | 12.97 | **4.55** | 10.95 | 10.88 | 7.24 |
| 256 | 13.08 | 91.20 | 11.18 | 11.00 | **7.25** |
| 4,096 | 13.07 | 1,185.97 | 11.08 | 11.08 | **7.32** |

At capacity 4,096, V5 achieved approximately **136.7 million evictions/second** versus 76.5 million for the pointer retest. V5 also led the hash-based variants in the measured mixed workloads. The vector remained faster for mixed operations and continuous eviction at capacity 16. V0 sequential retrieval stayed near 2.6–2.7 ns/op over the tested capacity range, consistent with its average constant-time design.

### Adaptive architecture comparison

Capacity 16; median average ns/op over ten repetitions, from the same V6 benchmark run. The phase-aware comparator has advance phase labels and predetermined engine choices; it is not an optimal oracle.

| Workload | Static V5 | Static vector | V4 | V6 | Phase-aware |
|---|---:|---:|---:|---:|---:|
| Read → eviction | 5.88 | 6.68 | 4.85 | **4.73** | 4.54 |
| Eviction → read | 5.98 | 6.86 | 5.04 | **4.80** | 4.53 |
| Alternating long phases | 5.96 | 6.51 | 5.82 | **4.80** | 4.63 |
| Stable mixed | 13.21 | **11.49** | 13.02 | 13.21 | 12.62 |
| Rapid changes | **6.07** | 6.58 | 6.59 | 6.26 | 4.93 |
| Stable reads | **3.81** | 8.30 | 4.21 | 4.02 | 3.90 |
| Irregular holdout | 9.69 | **8.13** | 10.10 | 9.06 | 8.38 |

Bold identifies the fastest of the two static engines and two online adaptive engines, excluding the phase-aware comparator. V6 beat the fastest static engine by approximately 1.24–1.25× on the three long-phase workloads at capacity 16. At capacity 8 it reacted to 255 rapid changes and improved throughput relative to V4 by about 27%, but the static vector still won. At capacity 256 the direct V6 path uses the same hash type as static V5; small timing differences are measurement variability, not a new algorithmic improvement.

### Memory and allocation results

Requested live heap bytes after prefill, from the separate allocation profiler:

| Capacity | Vector | V5 | V4 | V6 |
|---:|---:|---:|---:|---:|
| 16 | 128 | 1,000 | 1,104 | 1,104 |
| 256 | 2,048 | 14,344 | 14,448 | 14,344 |
| 4,096 | 32,768 | 237,304 | 237,408 | 237,304 |

At capacity 4,096, the vector requested 8 bytes per entry while V5/V6 requested about 57.94 bytes per entry: **7.24×** as much heap memory. V5 and the vector recorded no additional ordinary C++ heap allocations or frees after prefill during the profiler workload (50k reads, 100k unique puts, 50k reads). V4/V6 at capacity 16 each recorded 39 allocations and 39 frees over two migrations. All profiled engines reported zero remaining tracked bytes after destruction. The profiler measures requested bytes, **not** RSS or actual allocator footprint, and reports object sizes separately.

## Methodology and reproducibility

- Local environment: Windows host using WSL Ubuntu; GCC and C++20. Static timing used `-O3`, without sanitizers. The exact local CPU/compiler build and power settings were not captured in these report logs; record `lscpu`, `g++ --version`, `uname -a` and CMake build flags with future reruns.
- Static workload generation and prefill are excluded from timing; three repetitions compare identical traces. The static suite tests sequential access, mixed operations, hot keys and continuous eviction at capacities 16, 256 and 4,096.
- Adaptive timing includes dispatch, monitoring and migrations but excludes trace generation, prefill, final snapshots and destruction. Prefill contributes to the initial observation window. V6 uses ten repetitions with rotated order, reports median and min/max, and tests seven workload families at three capacities (8, 16, 256).
- Correctness: original tests check 55 conditions; the 500k randomized run compares return values, sizes and statistics. Adaptive tests additionally compare full state and recency order across forced and automatic switches. V6 benchmarks compare final state, statistics and checksum for every repetition.
- Allocation profiling uses a separate instrumented process, tracking ordinary `new`/`new[]` and matching deletes; its timings should not be compared with uninstrumented benchmarks.

Recorded local reports live in `results/`, including `benchmark_baseline.txt`, `benchmark_pointer_retest.txt`, `benchmark_indexed.txt`, `benchmark_recycled.txt`, `benchmark_fully_recycled.txt`, `benchmark_adaptive.txt`, `benchmark_adaptive_v6.txt`, `adaptive_v6_tests.txt` and `adaptive_memory_profile.txt`. See [V4 notes](ADAPTIVE_README.md) and [V6 notes](ADAPTIVE_V6_README.md) for implementation details. Separate sanitizer results for V2/V3/V5 were not supplied with the recorded benchmark logs; CTest is intended to verify them together.

## Limitations and conclusions

The benchmarks use synthetic traces, integer keys/values, a small number of seeds and capacities, and one local machine. The measured average ns/op is not a percentile or a production service latency. Static comparisons come from separate runs; small differences are not conclusive. V6's cost model uses capacity-16 pilot anchors, not a general model of locality, miss rate, occupancy, or future phase duration. The holdout covers only one irregular workload family. Exact allocation failure behavior was not tested, and raw-pointer variants retain exception-safety limitations. No concurrency guarantees are provided. Timing-based adaptive assertions may be sensitive to a heavily loaded or instrumented environment.

**Conclusion:** there is no universally fastest architecture in these experiments. V5 is a strong default for larger caches and stable read/eviction workloads. The vector offers excellent memory efficiency and wins certain small-cache workloads. V6 is useful when workload phases persist long enough to repay monitoring and migration costs. Better average-case complexity, allocation avoidance, and adaptive selection each address different costs.

See [REFLECTION.md](REFLECTION.md) for the technical retrospective. The next project is a custom memory allocator, motivated by the allocation overhead observed here.
