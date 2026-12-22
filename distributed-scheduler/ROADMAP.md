# Integration milestones

1. Worker acceptance. Verify CPU, OpenCL and concurrent ranges on the physical worker with --require-opencl. Recheck CPU fallback when no GPU is available.
2. Controller integration (complete). Discover capabilities, map the scheduler's device shares to contiguous node ranges, launch local CUDA and remote work concurrently, and verify task IDs and the merged sum. Exercise unavailable devices and disconnects.
3. Contention (complete, opt-in). Compare observed node completion with isolated device estimates. Incorporate measured concurrency overhead only where held-out workloads improve.
4. Physical validation (complete). Compare the same workload sequence against the fastest single-device baseline. Include setup, probes, network, scheduling and checkpoint time. Report median and tail latency.
5. Online adaptation (complete, opt-in with --learn). Keep learning state separate by device and execution mode. Verify recovery under changing load without contaminating isolated measurements.
