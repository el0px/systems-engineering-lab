# V4 — Adaptive LRU experiment

This experiment adds files to the existing `01-lru-cache` project. It does not replace your original cache, V5, or any previous benchmark. `prepare_adaptive.py` creates `include/AdaptiveHashCache.hpp` from the existing `include/FullyRecycledLRUCache.hpp`, adding a non-mutating snapshot method. The hash algorithm and cache operations are unchanged.

Run in WSL from the project directory:

```bash
bash run_adaptive.sh
```

The script runs sanitizer-enabled tests first and stops on failure. It then builds the optimized benchmark and saves both reports under `results/`. Set `CXX` to override `g++` if desired.

## Controller policy

Start on V5. For capacities 1–16, count get operations in windows of 4,096 cache operations (get/put/remove). Clear resets the monitoring window but preserves cumulative statistics. Two consecutive windows below 45% reads trigger a transition to the vector; two above 65% reads trigger a transition to V5. Other windows reset the confirmation counter. Larger capacities and capacity zero start and remain on V5 in automatic mode. Thresholds are hypotheses, not fitted cost estimates or proven crossover points. The controller does not time every operation.

Migration exports LRU-to-MRU order and inserts in that order into the replacement, preserving keys, values, recency, and historical statistics. A forced-switch API supports tests and the phase-aware comparator. The latter knows each phase label and uses the policy's predetermined engine choice; it is not an optimal oracle.

## Validation and benchmarking

- Ten 100,000-operation randomized trials (five capacities, two seeds) compare full snapshots, return values, and statistics after each operation, including forced migrations.
- Two 40,000-operation trials exercise automatic switching at capacity 16 and no switching at capacity 256.
- Six workloads at each of capacities 16 and 256, with 262,144 timed operations per scenario, eight repetitions per engine, and rotated execution order. Compare static V5, static vector, adaptive V4, and the phase-aware selector.
- Report median average ns/op, throughput, switch counts and cumulative migration time (from the middle timing runs), and speedup versus the fastest static engine. Timing includes dispatch, monitoring, and migrations. Prefill, workload generation, final snapshots, and destruction are outside the timer. Prefill does contribute to the controller's first observation window.
- All runs must agree on final LRU order, keys, values, statistics, and a checksum of operation results. Randomized tests independently compare individual operations and full state.

Limitations: single-threaded synthetic workloads, no direct heap-allocation or memory-footprint measurements, no injected allocation failures (V5 retains its existing exception-safety limitations). The adaptive wrapper has its own dispatch and bookkeeping costs even when automatic monitoring is disabled. The capacity threshold is deliberately conservative: intermediate sizes and different key distributions still need calibration. The benchmark evaluates whether the policy helps, not whether it is universally optimal.
