# Execution and scheduling

The existing controller discovers a worker, calibrates local and remote CPU performance or loads a cache, predicts completion costs and selects a split. The runtime tracks communication overhead independently of compute time, probes an idle worker and checkpoints learned state. CPU throughput and network conditions vary by session.

The separate heterogeneous scheduler uses per-device benchmark profiles and model validation. It estimates the slowest active device completion time, including modeled remote overhead. Predicted speedups require end-to-end validation. Same-node CPU/GPU contention and dispatch overhead can change the winning allocation.

## Worker contract

TCP messages use an eight-byte big-endian type and length header with a 1 MiB payload cap. Legacy hardware, heartbeat and task exchanges remain supported. Device request 7 has an empty body. Response 8 reports a pool-sized CPU capability and OpenCL availability. GPU memory is the device-reported global capacity.

Request 9 is a 40-byte heterogeneous task. The CPU receives the first cpu_iterations items of the inclusive range. The GPU receives the remainder. The protocol caps the end and item count at one billion. A CPU-only task specifies CPU. A GPU allocation requires the matching available backend.

A persistent pool handles CPU partitions. The OpenCL executor retains the context, compiled kernel, queue and buffers. Mixed tasks launch a GPU future and submit CPU work to the pool. The caller joins both before validating the sum. Each mixed request incurs a host thread launch.

Response 10 contains six 64-bit fields in 48 bytes. They are task ID, sum, CPU time, GPU host time, GPU kernel time and worker wall time. Durations are nanoseconds. Overlapping times must not be added. Network and reply serialization are outside worker wall time.

A rejected framed request returns ERROR with a length-prefixed string. A malformed frame header closes the connection. GPU initialization failure leaves CPU service available. Explicit GPU requests never silently run on CPU. A later GPU failure returns an error and may require a worker restart.
