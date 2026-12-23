# Project state — 2026-12-22

The original 81-file snapshot is the baseline. The 89-file reviewed revision adds an optional OpenCL worker, explicit mixed execution, a TCP integration client, CSV overrides, LF normalization and a timing calibration fix. It was merged into `distributed-scheduler/`, the single canonical directory, and published to GitHub `main` in commit `d4ae6a2`.

## Evidence

- During review, GCC 14 Linux builds succeeded with OpenCL disabled and enabled. Release CTest passed the executor, protocol, network and regression targets. The worker TCP test is run explicitly because it needs a live listener.
- CPU loopback verified capability discovery, legacy requests, CPU tasks, GPU rejection, malformed payload handling and continued heartbeat service. The OpenCL build also handled startup without a GPU.
- A separate test-only build selected a PoCL CPU device to check the OpenCL kernel and split requests over TCP. The delivered worker selects GPU devices.
- The worker was later deployed to the remote node and checked over the network against its physical Ryzen 5 3600 and RX 580. The integration client, run with `--require-opencl`, verified CPU_ONLY, GPU_ONLY and CONCURRENT results. These checks establish correctness, not distributed speedup.
- After consolidation, the canonical directory built with GCC 15.2 in WSL without warnings and all 29 CPU test programs passed, using the measured CSVs and a loopback worker. The CUDA and OpenCL programs and the remote node were not rerun in that pass.
- A cold calibration originally yielded a negative local intercept and stopped controller startup. CPU timing fits now refit through zero when needed and recompute error metrics. Ordinary regression remains unconstrained. A Release controller completed three loopback workloads after the fix.
- Four CSV-dependent suites passed on generated inputs during review. Historical machine data was excluded. Supply the four original paths using README instructions to reproduce measured results.
- Earlier user measurements for one billion iterations gave warmed medians of 0.594 ms on CUDA, 7.665 ms on OpenCL, 12.837 ms on the local CPU and 23.588 ms on the remote CPU. These standalone times exclude network overhead. They are specific to this sum benchmark.

## Phase 135.4 evidence

Simulated: `heterogeneous_runtime_test` scripts a worker over a socket pair with stand-in GPUs. It covers range mapping, missing devices, rejected tasks, disconnects, timeouts, corrupt results, local GPU loss and reattachment.

Physical, on the RTX 5070, Ryzen 9 9900X, Ryzen 5 3600 and RX 580, with every sum verified:

- With measured profiles, 200 mixed workloads all went to the RTX 5070 alone, as predicted for this network. Median 0.419 ms, prediction MAPE 13.7%.
- With CUDA hidden, 100 one-billion workloads were split across the other three devices. Median 11.465 ms against 6.362 ms predicted. The local CPU baseline median was 12.739 ms, but the aggregate speedup was 0.969x because of slow outliers. The remote node took a median 7.142 ms with CPU and GPU running together, and the isolated profiles do not model that.
- Synthetic equal profiles forced 100 workloads across all four devices at once. This checks dispatch and aggregation only. It is not a performance result.
- A relay to the worker was killed during a 1,500-workload session and later restored. One range was recovered, the session continued locally, reconnected and finished.
- The default CPU runtime completed cold and cached 100-workload sessions. All 29 CPU test programs and the OpenCL worker integration test passed.

These short sessions validate the controller. They are not the phase 135.6 benchmark.

## Phase 135.5 evidence

Cause of the slow three-device split, from fixed splits sent to the physical worker:

- The OpenCL kernel took the same time with and without CPU work. Its host-side completion came later by roughly 30 to 45% of the CPU part's duration. Twelve pool threads on twelve logical cores leave none free for the GPU's host thread.
- The remote CPU alone took about 4.7 ms for 102 million iterations, against about 3 ms in its isolated profile. Idle time is not the reason, because queued back-to-back tasks were equally slow. The reason is not established.
- The network had a median near 4 ms and a long tail. During one check, ping to the worker rose above 600 ms and then recovered.

On four splits left out of an offline fit, node time error was 37.4% with the isolated profiles, 14.2% with remeasured profiles and 5.9% with the GPU wait added.

Simulated: `contention_model_test` covers fitting, availability and uncertainty on synthetic timings. `heterogeneous_runtime_test` covers calibration with a scripted worker that rejects GPU work or disconnects.

Physical, with CUDA hidden, 1,000 random workloads of 300 million to 1 billion iterations. Each strategy ran every workload in rotating order, in ten sessions that each calibrated once. Times include scheduling, every sum was verified and no session was dropped.

| Strategy | Mean ms, sessions 1-5 | Mean ms, sessions 6-10 |
|---|---|---|
| Local CPU, the fastest single device | 8.57 | 8.50 |
| Isolated profiles (135.4) | 9.72 | 8.82 |
| Remeasured profiles, 135.4 scheduler | 9.30 | 8.02 |
| Contention-aware | 7.69 | 7.14 |

- Contention-aware scheduling was 1.115x (95% interval 1.08 to 1.15) and 1.190x (1.16 to 1.22) as fast as the local CPU in total time. It was 1.264x and 1.235x as fast as the 135.4 scheduler, and beat remeasured profiles alone by 1.210x and 1.123x. The added model is worth its complexity in this case.
- It used the local CPU with the remote GPU, or the local CPU alone, and left the remote CPU idle.
- In session 1 the network was poor and it was 1% slower than the local CPU. The 135.4 scheduler was 57% slower.
- These totals exclude calibration, about three seconds per session. At roughly 1 ms saved per workload, that takes around three thousand workloads to recover.
- With the RTX 5070 available, 400 of 400 mixed workloads ran on it alone in both modes, with the same mean time. The option gives no benefit there and its predictions were worse (MAPE about 30% against 10%).

All 31 CPU test programs passed. Losing a physical worker was not repeated in this mode.

## Phase 135.6 evidence

Physical, with `--compare`: random workloads of 1 to 1 billion iterations, five sessions of 100 for each row group, the same workload sequence every time, configurations in shuffled order. Sessions with and without `--contention-aware` alternated, one at a time. Times are end to end in milliseconds and include scheduling and the network. Every sum was verified and no workload was discarded. Setup is excluded: about 0.3 s, or 3.2 to 3.8 s with contention calibration.

All four devices, isolated profiles:

| Configuration | Mean | Median | P95 | Speed against RTX 5070 alone |
|---|---|---|---|---|
| Local CPU | 6.509 | 6.665 | 11.446 | 0.071x |
| Remote CPU | 29.261 | 30.009 | 46.912 | 0.016x |
| Local CUDA (fastest single device) | 0.461 | 0.468 | 0.663 | 1.000x |
| Remote OpenCL | 9.501 | 8.855 | 15.272 | 0.049x |
| Local CPU and CUDA | 0.638 | 0.632 | 0.823 | 0.723x |
| Remote CPU and OpenCL | 11.703 | 11.051 | 19.649 | 0.039x |
| Distributed CPU | 10.309 | 8.989 | 20.796 | 0.045x |
| Distributed GPU | 5.535 | 4.080 | 12.699 | 0.083x |
| Distributed, all four | 6.160 | 4.163 | 13.506 | 0.075x |
| Adaptive | 0.472 | 0.481 | 0.679 | 0.978x |

- Distribution loses for this workload. One network round trip, about 4 ms, exceeds the RTX 5070's time for the largest workload, 0.68 ms.
- The adaptive scheduler chose the RTX 5070 alone for all 500 workloads. It was about 2% slower than using it directly, partly from roughly 15 us more scheduling time. With `--contention-aware` it made the same choice and measured 0.982x.
- Two hundred further workloads at fixed sizes of 1, 10, 100 and 1,000 million iterations gave the same result: no configuration using the remote node came close to the RTX 5070.
- At 1 billion iterations the remote CPU had a median of 46.6 ms, about twice its isolated profile. The cause is not established.

With CUDA hidden, 500 workloads per scheduler, where the local CPU is the fastest single device:

| Adaptive scheduler | Local CPU mean | Adaptive mean | Adaptive median | Adaptive P95 | Speed against local CPU | Range over sessions |
|---|---|---|---|---|---|---|
| Isolated profiles | 6.624 | 6.827 | 6.523 | 14.121 | 0.970x | 0.889x to 1.077x |
| Contention-aware | 6.651 | 7.009 | 6.219 | 11.470 | 0.949x | 0.618x to 1.172x |

- Neither scheduler beat the local CPU in total time. Contention-aware was 1.06x to 1.17x as fast in four sessions and 0.62x in the other, when the network stalled and single workloads took up to 98 ms.
- For workloads above 600 million iterations it won 150 of 200, with a median of 7.65 ms against 9.74 ms. The rare stalls cost more in total than those wins saved.
- Phase 135.5 measured a gain of 1.12x to 1.19x on larger workloads (300 million and up). Both results depend on the network at the time, so a gain from distribution is possible but not reliable on this link.

All 31 CPU test programs passed on the merged code. Ordinary desktop programs were running on the controller machine.

## Phase 135.7 evidence

The measurements below used `--heterogeneous --learn`, which has since become the default. Commands quoted for earlier phases still select the modes they used, except that the CPU runtime now needs `--cpu-only`.

Simulated: `heterogeneous_learning_test` checks separation of isolated and concurrent estimates, stalls, congestion, expiry and persistence on synthetic timings. In its closed loop, where the local CPU drops to half speed or the remote GPU becomes busy, the learned schedule stayed close to or ahead of one recalibrated for the new conditions. `heterogeneous_runtime_test` covers saved state, returning and broken workers, and a simulated GPU that becomes busy and recovers.

Physical, every sum verified. Speeds are the local CPU's total time divided by the scheduler's, on the same workloads, including scheduling and learning but not setup. In all but the RTX 5070 tests, CUDA was hidden.

Setup, five sessions each: 3.2 to 3.7 s with `--contention-aware`, 0.32 to 0.39 s with `--learn` once a calibration was saved.

Conditions left alone, five alternating pairs of 500 mixed workloads:

| Scheduler | Pooled speed | Range over sessions |
|---|---|---|
| Contention-aware | 1.041x | 0.965x to 1.150x |
| Learning | 1.018x | 0.940x to 1.118x |

- Learning did not improve steady conditions. Trials of idle devices cost 0.3% to 1.9% of the time, and the rest is within the variation between sessions. Eight further sessions through a local relay gave the same picture (0.964x to 1.043x against 0.965x to 1.013x).
- The network was the limit. Pings to the worker averaged 4 to 7 ms with peaks above 40 ms, and single stalls outweighed many small gains. Learning cannot predict a stall.

CPU load on the controller, 12 busy threads for 4 s in the middle of a session:

| During the load | Pair 1 | Pair 2 |
|---|---|---|
| Contention-aware | 0.981x | 1.098x |
| Learning | 1.095x | 1.221x |

- Learning moved work to the remote GPU while the local CPU was slow, and back afterwards. Two pairs show the behavior but are too few for a precise gain.
- In the rest of those sessions learning ran at 0.965x to 0.990x, against 0.985x to 0.997x without it.
- Extra network delay of 15 ms was also injected. The remote node was hardly in use at the time, so this did not test congestion. Physical adaptation to congestion is not demonstrated.

With the RTX 5070:

- 100 workloads with `--compare --learn`: adaptive averaged 0.562 ms and the RTX 5070 alone 0.572 ms. The scheduler used the RTX 5070 alone or with a small local CPU share, and never the remote node.
- While three other processes used the RTX 5070, it was still the fastest device. Learning kept using it and gave no benefit.
- In two 300-workload sessions the prediction MAPE was 12.3% and 8.6%, against about 30% for the fixed calibration in phase 135.5.

Worker loss: a relay cut the connection mid-session and accepted new ones again two seconds later. With `--contention-aware` a range in progress was lost and recovered. With `--learn` the remote node was idle at the time, so the loss was noticed about 400 workloads later, on its next use. That range was recovered, the worker reconnected, and it received work again. Both sessions finished all 700 workloads.

Default mode, checked with no options and no benchmark CSVs. With both machines it found all four devices, calibrated in 3.7 s and ran one billion iterations on the RTX 5070 in 0.72 ms. The next session started in 0.39 s. A build without CUDA and without a worker reported both, then finished on the local CPU.

All 32 CPU test programs passed, four of them also with address and undefined-behavior sanitizers. The OpenCL worker integration test and the CPU-only runtime passed against the physical worker.

## Review and next action

Static checks found no remaining original host labels, home paths, supplied LAN address or obvious credentials. This is a pattern-based review. Runtime discovery and logs can still contain machine details. Keep generated data private. The project ignore file is an allowlist. Explicitly allow any future new file types.

Phases 135.1 to 135.7 are complete. For this workload the RTX 5070 alone is the best choice, and a reliable gain from the remote node would need a steadier network or a workload with more computation per byte.
