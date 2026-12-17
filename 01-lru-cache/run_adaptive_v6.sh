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
"$cxx" -std=c++20 -Wall -Wextra -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -I include tests/AdaptiveV6Tests.cpp -o "$build_dir/V6Tests"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 "$build_dir/V6Tests" | tee results/adaptive_v6_tests.txt
"$cxx" -std=c++20 -O3 -Wall -Wextra -I include benchmarks/AdaptiveV6Benchmark.cpp -o "$build_dir/V6Benchmark"
"$build_dir/V6Benchmark" | tee results/benchmark_adaptive_v6.txt
"$cxx" -std=c++20 -O2 -Wall -Wextra -I include benchmarks/AdaptiveMemoryProfile.cpp -o "$build_dir/MemoryProfile"
"$build_dir/MemoryProfile" | tee results/adaptive_memory_profile.txt
