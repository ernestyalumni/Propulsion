#!/usr/bin/env bash
#-------------------------------------------------------------------------------
# setup.sh <directory> [directory with archives already downloaded]
#
# Rebuilds the toolchain of check_cuda.sh in <directory>: clang 23.1.5 for this
# Mac, the headers and bitcode of CUDA 13.0.2, and the C++ headers of Ubuntu
# 24.04. About 1 GB is downloaded, from the publishers, and every file must have
# the SHA-256 written here. No Linux program is unpacked, nothing is installed.
# Needs curl, shasum, tar and zstd. The licences are kept beside the files:
# Apache-2.0 WITH LLVM-exception, the CUDA Toolkit EULA, and those of glibc, GCC
# and Linux. Nothing here may be committed to a repository.
#-------------------------------------------------------------------------------
set -euo pipefail

setup="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
to="${1:?usage: setup.sh <directory> [archives]}"
archives="${2:-$to/downloads}"
for part in llvm-23.1.5 cuda-13.0 sysroot-ubuntu-24.04 nvcc-like-headers; do
  [ ! -e "$to/$part" ] || { echo "$to/$part exists already" >&2; exit 1; }
done
mkdir -p "$to" "$archives"

# Prints the path of the archive, downloading it when it is not there yet.
fetch()  # <url> <sha256>
{
  local name file
  name="$(basename "$1")"
  name="${name//%7E/~}"
  file="$(find "$archives" -name "$name" -type f | head -n 1)"
  if [ -z "$file" ]; then
    file="$archives/$name"
    curl --fail --location --silent --show-error --retry 3 -o "$file" "$1"
  fi
  if [ "$(shasum -a 256 "$file" | cut -d ' ' -f 1)" != "$2" ]; then
    echo "wrong SHA-256: $file" >&2
    exit 1
  fi
  echo "$file"
}

# LLVM, https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.5
llvm=LLVM-23.1.5-macOS-ARM64
file="$(fetch \
  "https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.5/$llvm.tar.zst" \
  503de30ef90311e0b143623801b19af2250adac6d69faed65ad0051170202e3b)"
mkdir "$to/llvm-23.1.5"
zstd --long=30 -dc "$file" | tar -xf - -C "$to/llvm-23.1.5" \
  --strip-components 1 "$llvm/bin/clang-23" "$llvm/bin/clang" \
  "$llvm/bin/clang++" "$llvm/bin/clang-tidy" "$llvm/lib/clang/23" \
  "$llvm/include/llvm/Support/LICENSE.TXT"

# CUDA 13.0.2: redistrib_13.0.2.json of the same server lists these hashes.
cuda="$to/cuda-13.0"
mkdir -p "$cuda/bin" "$cuda/licenses"
nvidia()  # <component> <version> <sha256> <path to unpack>
{
  local name="$1-linux-x86_64-$2-archive" file
  file="$(fetch "https://developer.download.nvidia.com/compute/cuda/redist/$1/linux-x86_64/$name.tar.xz" "$3")"
  tar -xf "$file" -C "$cuda" --strip-components 1 "$name/$4" "$name/LICENSE"
  mv "$cuda/LICENSE" "$cuda/licenses/$1.LICENSE"
}
nvidia cuda_crt 13.0.88 \
  5a3279a049ffc1cdb951c44cb95206acfdde9e9ae5e87825fc18d7e4a6878bb0 include
nvidia cuda_cudart 13.0.96 \
  25b8071951baba827be1580b841d363464f6ee6c39f48d33a81646f90cc95ed1 include
nvidia cuda_nvcc 13.0.88 \
  48e35be3cfbf4b4fbc16828eaec8a7048ee789403049dc409f7b643d6259cf7a include
nvidia libnvvm 13.0.88 \
  17ef1665b63670887eeba7d908da5669fa8c66bb73b5b4c1367f49929c086353 nvvm/libdevice
# clang's CUDA wrapper includes curand_mtgp32_kernel.h.
nvidia libcurand 10.4.0.35 \
  ee0dbf473998050bda876cb945634bec87d44b90b05a5550e9c2499ab7c1a5c3 include
nvidia cuda_cccl 13.0.85 \
  ed845eae8c1767706b6ee91e40c608a03f6f633551a849b63f7346d32d73ee60 include

# Ubuntu 24.04: the headers a CUDA host with g++ 13 compiles against.
sysroot="$to/sysroot-ubuntu-24.04"
mkdir -p "$sysroot/licenses"
ubuntu()  # <path under pool/main> <sha256> <path to unpack, or -> [licence name]
{
  local file
  file="$(fetch "https://mirrors.edge.kernel.org/ubuntu/pool/main/$1" "$2")"
  if [ "$3" != - ]; then
    tar -xOf "$file" data.tar.zst | zstd -dc |
      tar -xf - -C "$sysroot" "./$3"
  fi
  if [ $# -ge 4 ]; then
    tar -xOf "$file" data.tar.zst | zstd -dc |
      tar -xOf - "./usr/share/doc/$4/copyright" \
        > "$sysroot/licenses/$4.copyright"
  fi
}
ubuntu g/glibc/libc6-dev_2.39-0ubuntu8.14_amd64.deb \
  1ee6a7cef6d2ee9afb84dad70f68723ec749110503d0ea70485beec2d1487d54 \
  usr/include libc6-dev
ubuntu l/linux/linux-libc-dev_6.8.0-163.163_amd64.deb \
  6d0ad16587ae547de7a777b27e41ad0f90e981c36e6cf9b5b99da8714d032834 \
  usr/include linux-libc-dev
ubuntu g/gcc-13/libstdc++-13-dev_13.3.0-6ubuntu2%7E24.04.2_amd64.deb \
  5e1ad07b7381a525c63f02bf0132ca4d57d496f1500812dbf0ef2d16ba584f59 usr/include
# crtbegin.o only tells clang where GCC 13 is.
ubuntu g/gcc-13/libgcc-13-dev_13.3.0-6ubuntu2%7E24.04.2_amd64.deb \
  577669ab6c521d0b874575d0a680b716cbc8bbdcd03840551c61fe249a4b7b4c \
  usr/lib/gcc/x86_64-linux-gnu/13/crtbegin.o
ubuntu g/gcc-13/gcc-13-base_13.3.0-6ubuntu2%7E24.04.2_amd64.deb \
  caa8801348b2db39a319bc4dcbe979aa1974b61de5a4cd7adc806501168917b6 \
  - gcc-13-base

"$setup/make_nvcc_like_headers.sh" "$to/llvm-23.1.5/lib/clang/23" \
  "$to/nvcc-like-headers"
echo "Done. check_cuda.sh, setup/ and tests/ belong in $to as well."
