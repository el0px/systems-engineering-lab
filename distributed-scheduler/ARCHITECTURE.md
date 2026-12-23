# Execution and scheduling

The existing controller discovers a worker, calibrates local and remote CPU performance or loads a cache, predicts completion costs and selects a split. The runtime tracks communication overhead independently of compute time, probes an idle worker and checkpoints learned state. CPU throughput and network conditions vary by session.

The heterogeneous scheduler uses per-device benchmark profiles and model validation. It estimates the slowest active device completion time, including modeled remote overhead. Predicted speedups require end-to-end validation. Same-node CPU/GPU contention and dispatch overhead can change the winning allocation.

## Heterogeneous controller

The controller hands scheduling and execution to `HeterogeneousRuntime` unless `--cpu-only` or `--static` selects the CPU runtime. Both share the connection code, thread pool, workload generator and session statistics.

1. A local GPU must return verified sums before it becomes schedulable. The worker's DEVICE_RESPONSE decides which remote devices are. The median of ten heartbeats becomes the remote communication cost until the next connection.
2. Device shares map to one contiguous range in the order local CPU, local GPU, remote CPU, remote GPU. Each node receives at most one task, in the form request 9 already defines.
3. The remote exchange runs on its own thread while the local node uses `execute_heterogeneous`, the same function the worker uses. Total time runs from first dispatch to verified sum and includes recovery.

| Failure | Response |
|---|---|
| Local GPU error | Disable that GPU, reschedule the local node's range |
| Worker rejects a task with GPU work | Disable the remote GPU, keep the remote CPU |
| Worker rejects CPU work, disconnects, times out after two seconds, or returns an invalid result | Close the connection, reschedule the remote range |
| Local CPU error | Stop with an error |

Completed ranges are kept and only lost ranges run again. A timed-out connection is never reused, because a late reply could be read as the answer to a later task. Reconnection attempts back off while the worker stays unreachable. A disabled local GPU stays disabled for the session.

## Contention-aware scheduling

`--contention-aware` replaces the isolated profiles with timings taken through the running system. `NodeContentionModel` describes one node, and `schedule_contention_aware` chooses the split. The default mode does the same and then keeps learning. With `--heterogeneous` alone, `schedule_heterogeneous` works from the isolated profiles.

At startup, and again whenever a worker attaches, each node runs CPU-only, GPU-only and concurrent tasks through the path real workloads take. Three things are fitted:

- CPU and GPU time curves for tasks run alone.
- `gpu_wait`, the share of the CPU part's duration by which the GPU part finishes late. The kernel itself does not slow down. Its host thread waits while the CPU pool occupies every core. A node takes `max(cpu, gpu + gpu_wait * cpu)`.
- The residual of every calibration task, wall time minus that estimate. It holds dispatch cost, network round trip and variability together.

The scheduler enumerates node and CPU/GPU splits, since the cost has more than one local minimum. It minimizes the mean completion time over the measured residuals, or their P95 with `--p95`. A slow network tail therefore lowers the remote share. The remote node is not considered when a local result is predicted sooner than the fastest observed round trip. The 5% minimum gain over the best single device still applies.

With `--contention-aware` alone, calibration is a snapshot. A network that changes mid-session leaves it stale.

## Online adaptation

This is the default, also available as `--learn`. It keeps the contention model current. It starts from nominal device profiles, which calibration replaces before the first decision, so no benchmark CSVs are read. `NodeLearner` updates one node's model after each workload the scheduler placed there.

- Each device has two corrections of the form `intercept + slope * calibrated time`: one for running alone, one for running with the node's other device. They are never mixed, so contention cannot distort the isolated estimates. Both use the recursive least squares step of the CPU runtime, with older observations fading.
- One outlier has limited influence. A second in the same direction is treated as a change and counts in full. This covers CPU load, GPU use by other programs and network congestion, which are observed through their effect on time. No utilization counters are read, and the worker protocol does not report any.
- The residuals become a window of the last 64 tasks, of which those older than 200 workloads expire down to 16. They carry the dispatch and network cost and its variability.
- A workload that needed recovery teaches nothing, because its times cover several tasks.

An estimate that is never used cannot improve. When a configuration has not run for `--probe-every` workloads, the next workload may run on it. This happens only if it would win at its calibrated speed and its lowest observed network cost. A remote node that can never beat the local GPU is therefore not tried at all. If the trial beats the prediction for the scheduler's choice, the next workload tries it again. The time lost to trials and checkpoints is held to 2% of workload time. A single costly trial can exceed that, and then no more follow until it is paid back.

`NodeEstimate` stores calibration and corrections together, since corrections mean nothing against another calibration. The file is tied to host, devices and thread count, and expires after 24 hours. A restored or reconnected node first runs up to 18 short tasks, because its load and network may have changed. If its devices no longer match, or one fails, it is calibrated again.

## Worker contract

TCP messages use an eight-byte big-endian type and length header with a 1 MiB payload cap. Legacy hardware, heartbeat and task exchanges remain supported. Device request 7 has an empty body. Response 8 reports a pool-sized CPU capability and OpenCL availability. GPU memory is the device-reported global capacity.

Request 9 is a 40-byte heterogeneous task. The CPU receives the first cpu_iterations items of the inclusive range. The GPU receives the remainder. The protocol caps the end and item count at one billion. A CPU-only task specifies CPU. A GPU allocation requires the matching available backend.

A persistent pool handles CPU partitions. The OpenCL executor retains the context, compiled kernel, queue and buffers. Mixed tasks launch a GPU future and submit CPU work to the pool. The caller joins both before validating the sum. Each mixed request incurs a host thread launch.

Response 10 contains six 64-bit fields in 48 bytes. They are task ID, sum, CPU time, GPU host time, GPU kernel time and worker wall time. Durations are nanoseconds. Overlapping times must not be added. Network and reply serialization are outside worker wall time.

A rejected framed request returns ERROR with a length-prefixed string. A malformed frame header closes the connection. GPU initialization failure leaves CPU service available. Explicit GPU requests never silently run on CPU. A later GPU failure returns an error and may require a worker restart.
