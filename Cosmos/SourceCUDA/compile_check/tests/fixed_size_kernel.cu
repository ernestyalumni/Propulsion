//------------------------------------------------------------------------------
/// \file fixed_size_kernel.cu
/// \brief Positive control for check_cuda.sh: a small, correct kernel.
///
/// Each thread composes two attitudes with hamilton_product, turns the result
/// into a rotation matrix and rotates one vector. Everything it calls comes
/// from Cosmos/Source/Algebra/FixedSize/FixedSize.h.
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"

#include <cuda_runtime.h>

using Algebra::FixedSize::Matrix3;
using Algebra::FixedSize::Quaternion;
using Algebra::FixedSize::Vector3;

__global__ void rotate_vectors(
  const Quaternion<double>* const first,
  const Quaternion<double>* const second,
  const Vector3<double>* const body_vectors,
  Vector3<double>* const inertial_vectors,
  const int number_of_elements)
{
  const int i {
    static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
  if (i < number_of_elements)
  {
    const Quaternion<double> attitude {
      Algebra::FixedSize::hamilton_product(second[i], first[i])};
    const Matrix3<double> rotation {
      Algebra::FixedSize::rotation_matrix(attitude)};
    inertial_vectors[i] = Algebra::FixedSize::matrix_vector_product(
      rotation, body_vectors[i]);
  }
}
