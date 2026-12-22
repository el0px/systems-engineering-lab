# Distributed scheduler

C++20 lab for scheduling inclusive integer sums across two Linux nodes. The adaptive controller currently dispatches CPU work. The worker also accepts explicit OpenCL and mixed allocations through the version 1 protocol. The integration client exercises those requests. CUDA remains a standalone benchmark backend.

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
For the earlier CPU-only adaptive workload loop run

```bash
./build/controller 1000000000 16 --runs 1000 --mixed --checkpoint-every 100 --probe-every 25
```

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
