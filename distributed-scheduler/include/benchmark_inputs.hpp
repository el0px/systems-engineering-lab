#pragma once
#include <cstdlib>
#include <string>
#include <vector>

// Override individual paths to reuse snapshots without rewriting their CSVs.
inline std::vector<std::string> benchmark_inputs() {
    auto path = [](const char* key, const char* file) {
        const char* value = std::getenv(key);
        return value && *value ? std::string(value)
            : std::string("benchmarks/heterogeneous_v1/") + file;
    };
    return {
        path("DSCHED_LOCAL_CPU_CSV", "local-node_CPU_16T.csv"),
        path("DSCHED_REMOTE_CPU_CSV", "remote-node_CPU_12T.csv"),
        path("DSCHED_OPENCL_CSV", "remote-node_RX580.csv"),
        path("DSCHED_CUDA_CSV", "local-node_RTX5070.csv")
    };
}
