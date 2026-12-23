# Distributed scheduler

C++20 lab for scheduling inclusive integer sums across two Linux nodes. The controller finds the local CPU, a local CUDA GPU, the remote CPU and a remote OpenCL GPU, measures them, and splits each workload over the devices predicted to help. It verifies every result and learns from every run. `--cpu-only` selects the earlier runtime that uses the two CPUs.

## Build on Linux or WSL

Use CMake 3.20+, a C++20 compiler and pthreads. Run from the extracted project root.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

For a local check start the worker in a separate terminal with
`./build/worker 2`. Run `./build/heterogeneous_worker_test` in the first terminal.
Stop that worker before testing another build on the same port.

## Test a remote OpenCL worker

The worker binds all IPv4 interfaces on TCP 8080 and accepts one controller at a time.
Use a trusted, isolated network. There is no authentication, encryption or client idle timeout.
Keep the port off the public internet. Stop the old worker before starting this one.

On the remote machine with OpenCL development headers, loader and a working GPU driver, run

```bash
cmake -S . -B build-opencl -DCMAKE_BUILD_TYPE=Release -DDSCHED_ENABLE_OPENCL=ON
cmake --build build-opencl --target worker -j4
RUSTICL_ENABLE=radeonsi ./build-opencl/worker 12
```

On the controller machine supply the worker IPv4 address and check all execution modes.

```bash
read -rp 'Worker IPv4 address? ' DSCHED_WORKER_HOST
export DSCHED_WORKER_HOST
./build/heterogeneous_worker_test --require-opencl
```

The default address is 127.0.0.1. The flag fails the test if OpenCL fell back to CPU.
For the earlier CPU-only adaptive workload loop, which needs a running worker, run

```bash
./build/controller 1000000000 16 --cpu-only --runs 1000 --mixed --checkpoint-every 100 --probe-every 25
```

## Run workloads

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DDSCHED_ENABLE_CUDA=ON
cmake --build build-cuda --target controller -j4
./build-cuda/controller 1000000000
./build-cuda/controller 1000000000 16 --runs 200 --mixed --benchmark
```

The arguments are the workload size, up to one billion, and the number of local CPU threads. No benchmark files are needed. CUDA support needs nvcc on the PATH. Without a CUDA GPU use the plain build above.

| Missing | What happens |
|---|---|
| CUDA support or GPU | The GPU is listed as unavailable and the other devices are used |
| Worker, at the start or later | The session says so, continues on local devices and retries every `--probe-every` workloads |
| OpenCL on the worker | Its CPU is still used |

The first session calibrates each node, about three seconds with the lab's two machines. The calibration and everything learned are stored per node in `models/`, so later sessions start with a short refresh instead, for up to 24 hours. Files are relative to the current directory. Those in `models/` contain host names, so keep them private.

| Option | Effect |
|---|---|
| `--probe-every N` | A device configuration unused for N workloads may be tried on a real one. Also the retry interval for a lost worker. 0 disables both |
| `--checkpoint-every N` | Save every N workloads, later if saving would cost too much. Always saves at the end |
| `--reset-learning` | Keep the calibration, drop the learned corrections |
| `--recalibrate` | Ignore everything saved |
| `--p95` | Schedule for P95 instead of mean completion time |
| `--benchmark` | Also time the local CPU pool on each workload. This is not the fastest single device. For that use `--compare` |

Workloads are logged to `benchmarks/session_heterogeneous_learning_v1.csv`.

Other modes, mainly for comparison:

| Option | Scheduling |
|---|---|
| `--contention-aware` | Calibrates at every start and does not learn. Needs the device CSVs described under Benchmark data |
| `--heterogeneous` | Uses only the isolated timings in the device CSVs. Without `--learn` or `--contention-aware`, it neither calibrates nor learns |
| `--cpu-only` | Earlier runtime with the two CPUs. Learns, and requires a worker. `--static` turns its learning off |

The CSVs must match the hardware and thread counts in use. Only the local CPU file is mandatory, and a device without one is left out.

## Compare device configurations

`--compare` runs ten configurations on every workload of one sequence: each device alone, each node's CPU and GPU together, both CPUs, both GPUs, all four devices, and the scheduler's own choice.

```bash
./build-cuda/controller 1000000000 16 --compare --runs 500 --mixed
```

Configurations that need a missing device are skipped and named. The default scheduler also makes the splits. Add `--heterogeneous` or `--contention-aware` to compare with those modes instead. Learning only uses the adaptive runs. The order is reshuffled for each workload, and ten unrecorded warmup workloads come first. Reported times are end to end: the scheduling decision, dispatch, network and execution up to the verified sum, plus any model update. Startup is printed separately.

The multi-device configurations always use every device they name. The scheduler chooses the shares if its best split already does so. Otherwise shares follow predicted throughput, and the run is counted as forced. If a device or the worker fails, that workload is left out of the summary for every configuration and counted as discarded. Every run is appended to `benchmarks/comparison_v1.csv`.

To repeat the measurements in PROJECT_STATE.md:

1. Collect the four device CSVs as described under Benchmark data and set their variables.
2. Start the OpenCL worker on the remote machine and set `DSCHED_WORKER_HOST`.
3. Leave both machines otherwise idle and run one session at a time. Workloads come from a fixed seed, so every session gets the same sequence. Repeat sessions, because network conditions change within minutes.

```bash
for i in 1 2 3 4 5; do
    ./build-cuda/controller 1000000000 16 --heterogeneous --compare --mixed --runs 100
    ./build-cuda/controller 1000000000 16 --heterogeneous --compare --mixed --runs 100 --contention-aware
    CUDA_VISIBLE_DEVICES= ./build-cuda/controller 1000000000 16 --heterogeneous --compare --mixed --runs 100
    CUDA_VISIBLE_DEVICES= ./build-cuda/controller 1000000000 16 --heterogeneous --compare --mixed --runs 100 --contention-aware
done
```

An empty `CUDA_VISIBLE_DEVICES` hides the local GPU. Each session prints its own summary. To pool sessions, use the `session_id` column of the log.

## Benchmark data

Run benchmark programs from the project root. Each writes to benchmarks/. Use
`cpu_benchmark 16 local` and `cpu_benchmark 12 remote` on the respective machines.
The default role is local. GPU benchmark names are labels for the original lab hardware.
Check the printed device before interpreting them.

```bash
g++ -std=c++20 -O3 -pthread -Iinclude benchmarks/cpu_benchmark.cpp -o build/cpu_benchmark
nvcc -std=c++20 -O3 -arch=sm_120 -Iinclude -Xcompiler=-pthread benchmarks/cuda_benchmark.cu -o build/cuda_benchmark
g++ -std=c++20 -O3 -pthread -Iinclude benchmarks/opencl_benchmark.cpp -lOpenCL -o build/opencl_benchmark
```

Build only the programs for the hardware present. Substitute cuda_contention or opencl_contention for the corresponding benchmark name for concurrent measurements.
Collect the four device CSVs under benchmarks/heterogeneous_v1/. To read an old snapshot directly, export these variables to the paths of the original files. The files stay unchanged.

| Variable | Default filename |
|---|---|
| DSCHED_LOCAL_CPU_CSV | local-node_CPU_16T.csv |
| DSCHED_REMOTE_CPU_CSV | remote-node_CPU_12T.csv |
| DSCHED_OPENCL_CSV | remote-node_RX580.csv |
| DSCHED_CUDA_CSV | local-node_RTX5070.csv |

The dataset, performance-model, validation and heterogeneous scheduler tests require these four files. Compile each like this after building the project.

```bash
g++ -std=c++20 -O3 -pthread -Iinclude tests/heterogeneous_scheduler_test.cpp -o build/heterogeneous_scheduler_test
./build/heterogeneous_scheduler_test
```

See ARCHITECTURE.md for message flow, PROJECT_STATE.md for verification and ROADMAP.md for remaining integration.
