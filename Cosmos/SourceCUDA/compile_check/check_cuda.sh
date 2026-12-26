#!/usr/bin/env bash
#-------------------------------------------------------------------------------
# check_cuda.sh <file.cu> [extra compiler flags]
#
# Compile-check one CUDA C++20 file on this Mac: for the device to PTX, and for
# the host. Nothing is linked, assembled or run. Exit status: 0 when both
# compile and the PTX passes the report below, 1 when something fails, 2 when
# the check could not start.
#
# Environment
#   COSMOS_SOURCE   required: the include path, <worktree>/Cosmos/Source
#   CUDA_ARCH       device architecture, default sm_86 (GeForce RTX 3060)
#   CHECK_CUDA_OUT  where the PTX and the object go; default a new directory
#                   under <this directory>/out
#   CHECK_CUDA_RELAXED=1
#                   for a project that gives nvcc --expt-relaxed-constexpr:
#                   constexpr host functions may be called from the device
#
# By default a constexpr function without COSMOS_HOST_DEVICE is a host function,
# std::min, std::max, std::array and std::numeric_limits<>::max() included. That
# is nvcc's rule (CUDA C++ Programming Guide 13.0.2, 18.5.22.4). Plain clang
# accepts such calls. cuda::std:: has device versions of all of these.
#
# A third step looks for what clang compiles and nvcc's documentation forbids:
# setup/nvcc-rules.clang-tidy lists the rules with their sections. A comment
# // NOLINT(custom-nvcc-...) on the line silences one finding.
#
# What a pass proves, and what it does not:
#   CUDA-NOTES.md
#-------------------------------------------------------------------------------
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clang="$here/llvm-23.1.5/bin/clang++"
cuda="$here/cuda-13.0"
sysroot="$here/sysroot-ubuntu-24.04"
tidy="$here/llvm-23.1.5/bin/clang-tidy"
report="$here/setup/ptx_report.awk"
rules="$here/setup/nvcc-rules.clang-tidy"
arch="${CUDA_ARCH:-sm_86}"

stop()
{
  echo "check_cuda: $*" >&2
  exit 2
}

[ $# -ge 1 ] || stop "usage: COSMOS_SOURCE=<worktree>/Cosmos/Source" \
  "check_cuda.sh <file.cu> [extra flags]"
source_file="$1"
shift
[ -f "$source_file" ] || stop "no such file: $source_file"
[ -n "${COSMOS_SOURCE:-}" ] || stop "set COSMOS_SOURCE to <worktree>/Cosmos/Source"
[ -f "$COSMOS_SOURCE/Utilities/HostDevice.h" ] ||
  stop "COSMOS_SOURCE=$COSMOS_SOURCE has no Utilities/HostDevice.h"
[ -x "$clang" ] || stop "no clang at $clang; see $here/setup"

name="$(basename "${source_file%.*}")"
if [ -n "${CHECK_CUDA_OUT:-}" ]; then
  out="$CHECK_CUDA_OUT"
  mkdir -p "$out" || stop "cannot make $out"
else
  mkdir -p "$here/out"
  out="$(mktemp -d "$here/out/$name.XXXXXX")" || stop "cannot make a directory"
fi

# The host is x86-64 Linux with libstdc++ 13 (Ubuntu 24.04 headers).
# nvcc itself puts include/cccl on the path (its nvcc.profile).
common=(
  --target=x86_64-unknown-linux-gnu --sysroot="$sysroot"
  -x cuda --cuda-path="$cuda" --offload-arch="$arch"
  -isystem "$cuda/include/cccl"
  -std=c++20 -O3 -Wall -Wextra -Werror=nvcc-compat -I"$COSMOS_SOURCE"
)
if [ "${CHECK_CUDA_RELAXED:-0}" = 1 ]; then
  rule="relaxed constexpr"
  common+=(-D__CUDACC_RELAXED_CONSTEXPR__)
else
  rule="nvcc's constexpr rule"
  common+=(-resource-dir="$here/nvcc-like-headers"
    -Xclang -fno-cuda-host-device-constexpr)
fi

failures=0
ptx="$out/$name.ptx"
echo "check_cuda: $source_file ($arch, $rule)"

if "$clang" "${common[@]}" --cuda-device-only -S "$source_file" -o "$ptx" "$@"
then
  findings="$(awk -f "$report" "$ptx")" || failures=1
  if [ "$failures" = 0 ]; then
    echo "  device  ok    PTX $(awk '/^\.version/ { print $2 }' "$ptx")"
  else
    echo "  device  FAIL  compiled, but the PTX is refused"
  fi
  printf '%s\n' "$findings" | c++filt -n | sed -E \
    -e 's/^entry (.*) ([0-9]+)$/          kernel \1, \2 bytes of parameters/' \
    -e 's/^stack 0$//' \
    -e 's/^stack ([0-9]+)$/          \1 bytes of local memory per thread/' \
    -e 's/^error /          error: /' | sed '/^$/d'
else
  echo "  device  FAIL"
  echo "  host    not run: it would repeat the errors above"
  exit 1
fi

if "$clang" "${common[@]}" --cuda-host-only -c "$source_file" \
  -o "$out/$name.o" "$@"
then
  echo "  host    ok    x86-64 Linux, libstdc++ 13"
else
  failures=1
  echo "  host    FAIL"
fi

# Notes about macro expansion are left out; the full text stays in the file.
if "$tidy" --experimental-custom-checks --config-file="$rules" --quiet \
  "$source_file" -- "${common[@]}" --cuda-device-only "$@" \
  > "$out/$name.rules.log" 2>&1
then
  echo "  rules   ok    nothing nvcc's documentation forbids was found"
else
  failures=1
  echo "  rules   FAIL"
  grep -E ': (error|note): ' "$out/$name.rules.log" |
    grep -v 'expanded from macro' | awk '!seen[$0]++'
fi

echo "  files   $out"
exit "$failures"
