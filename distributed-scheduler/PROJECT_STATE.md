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

## Review and next action

Static checks found no remaining original host labels, home paths, supplied LAN address or obvious credentials. This is a pattern-based review. Runtime discovery and logs can still contain machine details. Keep generated data private. The project ignore file is an allowlist. Explicitly allow any future new file types.

Phases 135.1 to 135.3 are complete. The controller still selects CPU work only. The next integration target, phase 135.4, is to consume DEVICE_RESPONSE and dispatch explicit allocations. Retain the legacy controller until measured end-to-end results and failure handling have been checked.
