# Execution and scheduling

The existing controller discovers a worker, calibrates local and remote CPU performance or loads a cache, predicts completion costs and selects a split. The runtime tracks communication overhead independently of compute time, probes an idle worker and checkpoints learned state. CPU throughput and network conditions vary by session.

The heterogeneous scheduler uses per-device benchmark profiles and model validation. It estimates the slowest active device completion time, including modeled remote overhead. Predicted speedups require end-to-end validation. Same-node CPU/GPU contention and dispatch overhead can change the winning allocation.

## Heterogeneous controller

`controller --heterogeneous` reuses the controller's connection, thread pool, workload generator and session statistics, then hands scheduling and execution to `HeterogeneousRuntime`. The default CPU path does not change.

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

`--contention-aware` replaces the isolated profiles with timings taken through the running system. `NodeContentionModel` describes one node, and `schedule_contention_aware` chooses the split. Without the option, `schedule_heterogeneous` works as before.

At startup, and again whenever a worker attaches, each node runs CPU-only, GPU-only and concurrent tasks through the path real workloads take. Three things are fitted:

- CPU and GPU time curves for tasks run alone.
- `gpu_wait`, the share of the CPU part's duration by which the GPU part finishes late. The kernel itself does not slow down. Its host thread waits while the CPU pool occupies every core. A node takes `max(cpu, gpu + gpu_wait * cpu)`.
- The residual of every calibration task, wall time minus that estimate. It holds dispatch cost, network round trip and variability together.

The scheduler enumerates node and CPU/GPU splits, since the cost has more than one local minimum. It minimizes the mean completion time over the measured residuals, or their P95 with `--p95`. A slow network tail therefore lowers the remote share. The remote node is not considered when a local result is predicted sooner than the fastest observed round trip. The 5% minimum gain over the best single device still applies.

Calibration is a snapshot. It is not updated while the connection lasts, so a network that changes mid-session leaves it stale until phase 135.7.

## Worker contract

TCP messages use an eight-byte big-endian type and length header with a 1 MiB payload cap. Legacy hardware, heartbeat and task exchanges remain supported. Device request 7 has an empty body. Response 8 reports a pool-sized CPU capability and OpenCL availability. GPU memory is the device-reported global capacity.

Request 9 is a 40-byte heterogeneous task. The CPU receives the first cpu_iterations items of the inclusive range. The GPU receives the remainder. The protocol caps the end and item count at one billion. A CPU-only task specifies CPU. A GPU allocation requires the matching available backend.

A persistent pool handles CPU partitions. The OpenCL executor retains the context, compiled kernel, queue and buffers. Mixed tasks launch a GPU future and submit CPU work to the pool. The caller joins both before validating the sum. Each mixed request incurs a host thread launch.

Response 10 contains six 64-bit fields in 48 bytes. They are task ID, sum, CPU time, GPU host time, GPU kernel time and worker wall time. Durations are nanoseconds. Overlapping times must not be added. Network and reply serialization are outside worker wall time.

A rejected framed request returns ERROR with a length-prefixed string. A malformed frame header closes the connection. GPU initialization failure leaves CPU service available. Explicit GPU requests never silently run on CPU. A later GPU failure returns an error and may require a worker restart.
