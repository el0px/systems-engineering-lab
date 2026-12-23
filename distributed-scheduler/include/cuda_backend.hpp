#pragma once

#include "heterogeneous_executor.hpp"

#include <iostream>

#ifdef DSCHED_ENABLE_CUDA
// Defined in src/cuda_backend.cu so only that file needs nvcc.
WorkerGpu create_cuda_gpu();
#endif

// Never throws: a missing device or driver leaves the node CPU-only.
inline WorkerGpu initialize_local_gpu() {
#ifdef DSCHED_ENABLE_CUDA
    try {
        return create_cuda_gpu();
    } catch (const std::exception& error) {
        std::cerr << "CUDA unavailable: "
                  << error.what() << '\n';
    }
    return {{ComputeBackend::CUDA, "CUDA unavailable", 0, 0, false}, {}};
#else
    return {{ComputeBackend::CUDA,
             "none (built without DSCHED_ENABLE_CUDA)", 0, 0, false}, {}};
#endif
}
