# Project 001 — Technical Reflection

## From data structure to systems experiment

The original task was an LRU cache with constant-time average lookup, removal and eviction. A hash table alone can find an entry but does not represent recency; a linked list alone preserves recency but requires a linear search. Mapping each key to its list-node address combines these strengths. Storing the key in the node also allows eviction to remove the correct hash entry without another search.

The implementation exposed a distinction between understanding data structures and safely manipulating them in C++. Head, tail and the single-node case all require consistent pointer updates. Detaching a node changes its neighbors; attaching it changes its own links and the destination's links. A raw pointer is not an owning object by itself. Removing a hash mapping does not release the node, and default copying would share pointers and risk double deletion. The destructor and explicit copy restrictions therefore matter as much as the ordinary lookup path.

## What the measurements changed

Big-O analysis correctly suggested that the hash/list architecture would scale better than a linear vector, but it did not establish which was faster at a small capacity. The vector won continuous eviction at capacity 16. This motivated recycling instead of treating allocation and deallocation as invisible constant costs.

Recycling list nodes reduced continuous-eviction time by roughly 15% relative to the original pointer retest. The indexed variant achieved a similar reduction. Recycling hash-table nodes as well reduced continuous-eviction time at capacity 4,096 from 13.07 to 7.32 ns/op. The later allocation profiler recorded no additional ordinary heap allocations in the tested prefilled V5 workload. This supports the allocation-reduction hypothesis, while the separate benchmark runs and differences in operation ordering prevent attributing every nanosecond to allocation alone.

The memory results show the other side of the trade-off. At capacity 4,096, the vector requested 32,768 heap bytes while V5 requested 237,304. A fast operation is not necessarily a memory-efficient operation. The appropriate choice depends on the cost being optimized.

## Adaptive execution

The idea of using different architectures for different workloads became an experiment in runtime selection. V4 used fixed observation windows and V6 used sampling backoff and a migration-cost estimate. V6 improved median times in 19 of 21 measured scenarios relative to V4. It still lost to static engines in some stable and irregular workloads; responding to changes is not sufficient if the cost of responding exceeds the benefit.

The important design principle is to include the controller in the cost function. A system that optimizes an internal decision but ignores the computation spent making that decision may become less efficient overall. The useful quantity is total execution cost, including observation, dispatch, and migration, subject to maintaining correctness. No claim is made that the tested policy is optimal or that these results generalize to unrelated learning systems.

## Verification and failure modes

The original cache passed 55 deterministic checks and 500,000 differential operations. Adaptive verification expanded to exact state, order, statistics, forced migration, and automatic switching. V6 passed 1,280,000 operations plus direct-path checks, and all 21 benchmark scenarios matched their reference. Sanitizers and the memory profiler provide additional evidence, not a proof of safety for every execution.

Important failure cases include updating an existing key without returning (duplicate list nodes), dereferencing null at a list boundary, freeing a node while a mapping still references it, or migrating entries in the wrong order. Allocation failures and concurrent operations remain outside the validated scope. A future hardened version should test injected allocation failures, improve ownership and exception safety, and consider synchronization only after establishing the single-threaded invariants.

## Next experiment

The next project is a custom allocator. A fixed-size free-list or pool can make allocation and reclamation costs observable and testable without hiding them behind the cache interface. Its baseline should compare against ordinary `new`/`delete` under identical workloads, reporting time, requested and reserved memory, allocation counts, and fragmentation where relevant. Validate alignment, exhaustion, reuse, and boundary behavior before optimizing. Preserve the LRU project as a stable experimental baseline rather than endlessly retuning the controller on the same traces.

## Personal Reflection

I started this project to expand my knowledge of C++ and low-level systems engineering. My goal was not simply to implement an LRU cache, but to understand how architectural decisions affect computational performance and memory efficiency.

Throughout development, I explored pointers, dynamic memory allocation, memory recycling, contiguous storage, and runtime optimization. Rather than settling for a functional implementation, I questioned its limitations and investigated alternative architectures through systematic experimentation.

My interest in adaptive systems led me to explore whether different data structures could be utilized dynamically based on workload characteristics. This introduced a more challenging problem: determining whether the computational benefits of adaptation outweigh the resources required to make those decisions.

The experiments reinforced the importance of benchmarking before drawing conclusions. Theoretical complexity alone cannot fully represent practical performance, particularly when memory allocation, data locality, and architectural overhead are involved.

This project represents the beginning of my exploration into resource-efficient computing. My long-term goal is to design systems that maximize capability while minimizing computational and memory requirements, using experimental evidence to guide architectural decisions.