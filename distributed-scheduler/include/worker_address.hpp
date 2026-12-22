#pragma once

#include <cstdlib>

inline const char* worker_address() {
    const char* address = std::getenv("DSCHED_WORKER_HOST");

    return (address && *address)
        ? address
        : "127.0.0.1";
}
