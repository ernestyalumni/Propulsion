//------------------------------------------------------------------------------
/// \file DeviceArray.h
/// \brief Memory on the GPU that frees itself, and errors that are not lost.
///
/// Every call of the CUDA runtime returns an error code; require_success()
/// turns a failure into an exception that says which call failed.
//------------------------------------------------------------------------------
#ifndef COSMOS_CUDA_UTILITIES_DEVICE_ARRAY_H
#define COSMOS_CUDA_UTILITIES_DEVICE_ARRAY_H

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace CosmosCUDA
{

inline void require_success(const cudaError_t status, const char* const call)
{
  if (status != cudaSuccess)
  {
    throw std::runtime_error(
      std::string {call} + ": " + cudaGetErrorName(status) + ", " +
      cudaGetErrorString(status));
  }
}

struct FreeOnDevice
{
  void operator()(void* const pointer) const
  {
    cudaFree(pointer);
  }
};

/// Owns device memory. get() is a device address: only a kernel may follow it.
template <typename T>
using DeviceArray = std::unique_ptr<T[], FreeOnDevice>;

/// `count` elements with undefined contents.
template <typename T>
DeviceArray<T> make_device_array(const std::size_t count)
{
  static_assert(std::is_trivially_copyable_v<T>, "copied as bytes");
  T* pointer {nullptr};
  require_success(cudaMalloc(&pointer, count * sizeof(T)), "cudaMalloc");
  return DeviceArray<T> {pointer};
}

template <typename T>
DeviceArray<T> copy_to_device(const std::vector<T>& host)
{
  DeviceArray<T> device {make_device_array<T>(host.size())};
  require_success(
    cudaMemcpy(
      device.get(),
      host.data(),
      host.size() * sizeof(T),
      cudaMemcpyHostToDevice),
    "cudaMemcpy to the device");
  return device;
}

/// Fills `host`; its size says how much to copy.
template <typename T>
void copy_to_host(const DeviceArray<T>& device, std::vector<T>& host)
{
  require_success(
    cudaMemcpy(
      host.data(),
      device.get(),
      host.size() * sizeof(T),
      cudaMemcpyDeviceToHost),
    "cudaMemcpy to the host");
}

} // namespace CosmosCUDA

#endif // COSMOS_CUDA_UTILITIES_DEVICE_ARRAY_H
