//------------------------------------------------------------------------------
/// \file BatchOnDevice.h
/// \brief The one kernel of this library: work(index) for every index.
///
/// The physics is in the work object, which the host runs too: see
/// Cosmos/Source/Utilities/Batch.h. Only a .cu file may include this header.
//------------------------------------------------------------------------------
#ifndef COSMOS_CUDA_UTILITIES_BATCH_ON_DEVICE_H
#define COSMOS_CUDA_UTILITIES_BATCH_ON_DEVICE_H

#include "DeviceArray.h"
#include "Utilities/Batch.h"

#include <cstddef>
#include <stdexcept>

namespace CosmosCUDA
{

/// One item per thread, no shared memory, no barriers.
template <Utilities::BatchWork Work>
__global__ void batch_kernel(const Work work, const int count)
{
  const int index {static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
  // The last block is partly empty when its size does not divide the count.
  if (index < count)
  {
    work(index);
  }
}

/// What the compiler made of a kernel. Local memory above zero means that some
/// data did not fit in registers.
struct KernelResources
{
  int registers;
  std::size_t local_bytes_per_thread;
  int largest_block;
};

template <Utilities::BatchWork Work>
KernelResources batch_kernel_resources()
{
  cudaFuncAttributes attributes {};
  require_success(
    cudaFuncGetAttributes(&attributes, batch_kernel<Work>),
    "cudaFuncGetAttributes");
  return KernelResources {
    attributes.numRegs,
    attributes.localSizeBytes,
    attributes.maxThreadsPerBlock};
}

/// Runs the batch and returns when it is finished. The pointers in `work` must
/// be device addresses.
///
/// 128 threads per block fit whatever the kernel needs: a multiprocessor of a
/// GeForce RTX 3060 has 65536 registers and a thread uses at most 255 (CUDA C++
/// Programming Guide 13.0.2, Table 27).
template <Utilities::BatchWork Work>
void run_batch_on_device(
  const Work& work,
  const int count,
  const int threads_per_block = 128)
{
  if (threads_per_block < 1)
  {
    throw std::invalid_argument("a block needs at least one thread");
  }
  if (count < 1)
  {
    return;
  }
  const int blocks {(count - 1) / threads_per_block + 1};
  // A launch returns no code. What was wrong before it, with it, and while it
  // ran comes out of three separate calls.
  require_success(cudaGetLastError(), "before the launch");
  batch_kernel<Work><<<blocks, threads_per_block>>>(work, count);
  require_success(cudaGetLastError(), "launch of a batch");
  require_success(cudaDeviceSynchronize(), "run of a batch");
}

} // namespace CosmosCUDA

#endif // COSMOS_CUDA_UTILITIES_BATCH_ON_DEVICE_H
