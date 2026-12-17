# V6 — Cost-aware adaptive controller

This is an additive experiment for the existing `01-lru-cache` directory. It requires the V4 files and V5 (or its generated `AdaptiveHashCache.hpp`). It does not replace existing headers, tests or reports. Run `bash run_adaptive_v6.sh` from WSL after extraction. The script stops on a failed correctness check and writes three new reports to `results/`.

## Policy

- The hash engine is the initial engine. The adaptive wrapper monitors capacities 1–16 only. A generic `withV6Cache(capacity, work)` entry point selects the plain hash engine once for capacity zero or greater than 16, outside the timed hot loop; a uniform `AdaptiveLRUV6` object still has a dispatch branch.
- Sample 128 consecutive operations, then back off by skipping 128, 256, and at most 256 operations while the current choice is favored. Resume continuous sampling when another engine looks preferable but the projected savings do not yet justify migration. The sample size stays fixed; the effective observation cadence changes. Skipped operations still incur a small countdown/branch cost.
- Interpolate estimated ns/op between the user's previously measured capacity-16 workloads: eviction (hash 7.24, vector 4.55), mixed at 40% reads (12.70, 11.22), and hot reads (3.81, 8.20). These are pilot anchors, not measured per-operation times or a general predictive model. Remove and put are both nonreads; miss rate and key distribution are not explicitly modeled.
- Switch when predicted savings minus a 0.20 ns/op margin, multiplied by a projected horizon of 1024 operations (increased up to 16x with consecutive evidence), exceeds estimated migration cost. Initial migration estimate is 800 ns, updated with a 25% weight on each observed migration. Sustained past evidence does not guarantee future phase length. Timing is never measured per cache operation.
- Migration preserves exact LRU ordering, values and historical statistics. Clear resets observation state, not historical stats. The original V4 remains the comparison policy.

## Validation

The sanitizer suite compares full state, returned values and counters after every operation in 10 forced-migration randomized runs, two automatic randomized runs, and two sustained-phase runs (1,280,000 total operations), plus direct-path checks. Automatic phase tests use the actual measured migration cost; a highly loaded or instrumented environment may affect switching decisions. The benchmark validates final exact state, counters and checksum on every repetition.

## Timing protocol

Compare static V5, static vector, V4, phase-aware selector and V6 on the same workload, in the same executable. Ten repetitions with rotated order; report median, min/max, throughput, migration counts and time, and speedup vs V4 and fastest static. Use the six earlier scenarios plus an irregular phase-length holdout; capacities 16 and 256 match the earlier study, capacity 8 is an extrapolation. The phase-aware selector uses phase labels, not an optimal oracle. Timing excludes prefill, final snapshot and destruction but includes dispatch, monitoring and migration. Prefill affects the first monitoring window. Capacity 256's V6 path uses the very same static hash type, so small differences between those timing rows reflect run variability, not an algorithmic advantage.

## Memory and allocation protocol

Separate instrumentation executable, not a performance timer. Count ordinary C++ `new`/`new[]` requests and deletes for V5, vector, V4 and V6, at capacities 16, 256 and 4096. Report `sizeof` the top-level object separately, heap bytes live after prefill and at the end, peak requested live bytes including construction, timed-workload-equivalent allocation/free counts and cumulative requested bytes after prefill, and outstanding tracked bytes after destruction. The workload is 50k reads, 100k unique puts, 50k reads. The allocation instrumentation changes runtime and can influence the migration-cost estimate; use the uninstrumented benchmark for timing.

These are requested heap bytes, not actual RSS or allocator footprint. They exclude malloc metadata, padding beyond requested allocation sizes, instrumentation headers, stack beyond the object, code, over-aligned allocations, and allocations not routed through ordinary operator new. Single-threaded only. No injected allocation failures; inherited V5 exception-safety limitations remain. No universal crossover or optimal sampling claim. The irregular holdout is one seed and one workload family; more traces and machines would be necessary for a general conclusion.
