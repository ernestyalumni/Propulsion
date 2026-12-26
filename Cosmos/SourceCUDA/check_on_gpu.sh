#!/usr/bin/env bash
#-------------------------------------------------------------------------------
# check_on_gpu.sh [build directory]
#
# Builds Cosmos/SourceCUDA and runs its tests on this machine's NVIDIA GPU. It
# needs nvcc 13.0, CMake 3.25.2 or later, a C++20 host compiler, and a network
# connection for GoogleTest on the first run.
#
# CUDA makes the fastest GPU device 0. To choose another one:
#   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<index> check_on_gpu.sh
# For a card that is not of compute capability 8.6, set CUDA_ARCH, for example
# CUDA_ARCH=89.
#-------------------------------------------------------------------------------
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build="${1:-$here/build}"

command -v nvcc > /dev/null || {
  echo "check_on_gpu: no nvcc on PATH (try /usr/local/cuda/bin)" >&2
  exit 2
}

cmake -S "$here" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}"
cmake --build "$build" --parallel
ctest --test-dir "$build" --output-on-failure
