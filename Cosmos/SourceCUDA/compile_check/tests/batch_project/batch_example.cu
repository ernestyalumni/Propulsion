//------------------------------------------------------------------------------
/// \file batch_example.cu
/// \brief One batch on the GPU, from allocation to comparison with the CPU.
///
/// The example of CUDA-NOTES.md. check_cuda.sh compiles it; nobody has run it.
/// Each thread rotates one vector from the body to the inertial frame with the
/// function the CPU also runs.
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using Algebra::FixedSize::Quaternion;
using Algebra::FixedSize::Vector3;

template <std::floating_point F>
COSMOS_HOST_DEVICE Vector3<F> body_to_inertial(
  const Quaternion<F>& attitude,
  const Vector3<F>& body)
{
  return Algebra::FixedSize::matrix_vector_product(
    Algebra::FixedSize::rotation_matrix(attitude), body);
}

template <std::floating_point F>
__global__ void body_to_inertial_batch(
  const Quaternion<F>* const attitude,
  const Vector3<F>* const body,
  Vector3<F>* const inertial,
  const int count)
{
  const int i {static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
  // The last block is partly empty when count is no multiple of its size.
  if (i < count)
  {
    inertial[i] = body_to_inertial(attitude[i], body[i]);
  }
}

void require(const cudaError_t status, const char* const what)
{
  if (status != cudaSuccess)
  {
    throw std::runtime_error {std::string {what} + ": " +
      cudaGetErrorName(status) + ", " + cudaGetErrorString(status)};
  }
}

struct DeviceFree
{
  void operator()(void* const pointer) const { cudaFree(pointer); }
};

template <class T>
using DeviceArray = std::unique_ptr<T[], DeviceFree>;

template <class T>
DeviceArray<T> make_device_array(const std::size_t count)
{
  static_assert(std::is_trivially_copyable_v<T>);
  T* pointer {nullptr};
  require(cudaMalloc(&pointer, count * sizeof(T)), "cudaMalloc");
  return DeviceArray<T> {pointer};
}

template <class T>
DeviceArray<T> copy_to_device(const std::vector<T>& host)
{
  DeviceArray<T> device {make_device_array<T>(host.size())};
  require(
    cudaMemcpy(device.get(), host.data(), host.size() * sizeof(T),
      cudaMemcpyHostToDevice),
    "cudaMemcpy to the device");
  return device;
}

template <std::floating_point F>
std::vector<Vector3<F>> rotate_on_device(
  const std::vector<Quaternion<F>>& attitude,
  const std::vector<Vector3<F>>& body)
{
  constexpr int threads_per_block {128};
  const int count {static_cast<int>(body.size())};
  const int blocks {(count + threads_per_block - 1) / threads_per_block};
  std::vector<Vector3<F>> inertial(body.size());
  if (count == 0)
  {
    return inertial;
  }

  const DeviceArray<Quaternion<F>> device_attitude {copy_to_device(attitude)};
  const DeviceArray<Vector3<F>> device_body {copy_to_device(body)};
  const DeviceArray<Vector3<F>> device_inertial {
    make_device_array<Vector3<F>>(body.size())};

  // Errors of the launch itself: a bad configuration, for example.
  require(cudaGetLastError(), "before the launch");
  body_to_inertial_batch<F><<<blocks, threads_per_block>>>(
    device_attitude.get(), device_body.get(), device_inertial.get(), count);
  require(cudaGetLastError(), "launch of body_to_inertial_batch");
  // Errors while it ran, a bad address for example, come out here.
  require(cudaDeviceSynchronize(), "run of body_to_inertial_batch");

  require(
    cudaMemcpy(inertial.data(), device_inertial.get(),
      inertial.size() * sizeof(Vector3<F>), cudaMemcpyDeviceToHost),
    "cudaMemcpy to the host");
  return inertial;
}

// Largest difference between GPU and CPU in units of the body vector's length.
template <std::floating_point F>
F largest_difference(const std::size_t count)
{
  std::vector<Quaternion<F>> attitude(count);
  std::vector<Vector3<F>> body(count);
  for (std::size_t i {0}; i < count; ++i)
  {
    const F angle {static_cast<F>(i) * F{0.001}};
    attitude[i] = Algebra::FixedSize::normalized_quaternion(
      Quaternion<F> {{std::cos(angle), std::sin(angle), F{0.25}, F{-0.5}}});
    body[i] = Vector3<F> {{F{1}, F{-2}, std::sin(F{3} * angle)}};
  }
  const std::vector<Vector3<F>> device {rotate_on_device(attitude, body)};
  F largest {0};
  for (std::size_t i {0}; i < count; ++i)
  {
    const Vector3<F> host {body_to_inertial(attitude[i], body[i])};
    const F difference {Algebra::FixedSize::norm(
      Algebra::FixedSize::subtract(device[i], host)) /
      Algebra::FixedSize::norm(body[i])};
    // A NaN loses every comparison, so it is counted as an infinite difference.
    largest = std::max(largest, std::isnan(difference) ?
      std::numeric_limits<F>::infinity() : difference);
  }
  return largest;
}

int main()
{
  try
  {
    cudaDeviceProp properties {};
    require(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    std::printf("device 0: %s, compute capability %d.%d\n", properties.name,
      properties.major, properties.minor);

    // What the compiler made of the kernel: registers decide how many threads
    // fit on a multiprocessor, local memory means the registers ran out.
    cudaFuncAttributes kernel {};
    require(cudaFuncGetAttributes(&kernel, body_to_inertial_batch<double>),
      "cudaFuncGetAttributes");
    std::printf("registers %d, local memory %zu B, threads per block <= %d\n",
      kernel.numRegs, kernel.localSizeBytes, kernel.maxThreadsPerBlock);

    // Rounding only: the two sides contract to fused operations differently.
    const double difference {largest_difference<double>(1000003)};
    const double allowed {32.0 * std::numeric_limits<double>::epsilon()};
    std::printf("largest difference %.3g, allowed %.3g\n", difference, allowed);
    return difference <= allowed ? 0 : 1;
  }
  catch (const std::exception& error)
  {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
