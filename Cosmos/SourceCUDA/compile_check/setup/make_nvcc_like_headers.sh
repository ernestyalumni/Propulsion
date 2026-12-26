#!/usr/bin/env bash
# make_nvcc_like_headers.sh <clang resource dir> <new resource dir>
#
# Copies clang's builtin headers, changes three and adds two, so that clang gives
# device code what nvcc's documentation promises and no more. Changed:
#   cuda_wrappers/algorithm   clang adds device overloads of std::min and
#                             std::max. nvcc has none (they are constexpr host
#                             functions there).
#   cuda_wrappers/complex     clang forces std::complex to be host/device.
#   __clang_cuda_texture_intrinsics.h
#                             one unmarked constexpr helper needs its mark once
#                             constexpr no longer implies host/device.
# Added (CUDA C++ Programming Guide 13.0.2, 18.5.22.2 and 18.5.22.3):
#   cuda_wrappers/initializer_list
#                             nvcc makes its member functions host/device. Here
#                             std::begin and std::end of a list are, too.
#   cuda_wrappers/bits/move.h nvcc makes std::move and std::forward host/device,
#                             and nothing else in that header: std::swap,
#                             std::exchange and std::addressof stay on the host.
# The copies keep the upstream licence headers (MIT for the two wrappers,
# Apache-2.0 WITH LLVM-exception for the third).
set -euo pipefail
from="$1"; to="$2"
[ -e "$to" ] && { echo "$to exists already" >&2; exit 1; }
mkdir -p "$to"
cp -R "$from/include" "$to/include"

for header in algorithm complex; do
  file="$to/include/cuda_wrappers/$header"
  # Keep the leading licence comment, then pass straight through.
  awk '{ print } /^ \*\// { exit }' "$from/include/cuda_wrappers/$header" > "$file"
  printf '\n// Changed copy: no clang additions, as with nvcc.\n#include_next <%s>\n' \
    "$header" >> "$file"
done

texture="$to/include/__clang_cuda_texture_intrinsics.h"
sed 's/^constexpr int __tex_op_hash(const char \*str) {/__host__ __device__ &/' \
  "$from/include/__clang_cuda_texture_intrinsics.h" > "$texture"
grep -q '^__host__ __device__ constexpr int __tex_op_hash' "$texture" ||
  { echo "texture header changed upstream: patch did not apply" >&2; exit 1; }

cat > "$to/include/cuda_wrappers/initializer_list" <<'HEADER'
// Added: host/device member functions, as nvcc gives by default.
#pragma clang force_cuda_host_device begin
#include_next <initializer_list>
#pragma clang force_cuda_host_device end
HEADER

cat > "$to/include/cuda_wrappers/bits/move.h" <<'HEADER'
// Added: std::move and std::forward on the device, as nvcc gives by default.
#include_next <bits/move.h>
#ifndef NVCC_LIKE_BITS_MOVE_H
#define NVCC_LIKE_BITS_MOVE_H
namespace std
{

template <class T>
__attribute__((device)) constexpr T&& forward(
  typename remove_reference<T>::type& x) noexcept
{
  return static_cast<T&&>(x);
}

template <class T>
__attribute__((device)) constexpr T&& forward(
  typename remove_reference<T>::type&& x) noexcept
{
  return static_cast<T&&>(x);
}

template <class T>
__attribute__((device)) constexpr typename remove_reference<T>::type&& move(
  T&& x) noexcept
{
  return static_cast<typename remove_reference<T>::type&&>(x);
}

} // namespace std
#endif
HEADER
