#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f include/AdaptiveHashCache.hpp ]]; then
    python3 prepare_adaptive.py
fi
mkdir -p results
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
cxx=${CXX:-g++}
"$cxx" -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined \
    -fno-omit-frame-pointer -I include tests/AdaptiveTests.cpp -o "$build_dir/AdaptiveTests"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
    "$build_dir/AdaptiveTests" | tee results/adaptive_tests.txt
"$cxx" -std=c++20 -O3 -Wall -Wextra -I include benchmarks/AdaptiveBenchmark.cpp \
    -o "$build_dir/AdaptiveBenchmark"
"$build_dir/AdaptiveBenchmark" | tee results/benchmark_adaptive.txt
