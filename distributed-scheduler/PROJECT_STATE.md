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

## Review and next action

Static checks found no remaining original host labels, home paths, supplied LAN address or obvious credentials. This is a pattern-based review. Runtime discovery and logs can still contain machine details. Keep generated data private. The project ignore file is an allowlist. Explicitly allow any future new file types.

Phases 135.1 to 135.5 are complete. Phase 135.6 still has to compare against the fastest single device on identical workloads.
