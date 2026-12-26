//------------------------------------------------------------------------------
/// \file RotationBatch.h
/// \brief A small batch that tests the launcher, not the physics.
//------------------------------------------------------------------------------
#ifndef COSMOS_CUDA_UNIT_TESTS_ROTATION_BATCH_H
#define COSMOS_CUDA_UNIT_TESTS_ROTATION_BATCH_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <vector>

namespace CosmosCUDA
{
namespace UnitTests
{

/// Turns vector `index` by quaternion `index` and counts its own visits.
struct RotationWork
{
  const Algebra::FixedSize::Quaternion<double>* attitudes;
  const Algebra::FixedSize::Vector3<double>* vectors;
  Algebra::FixedSize::Vector3<double>* turned;
  int* visits;

  COSMOS_HOST_DEVICE void operator()(const int index) const
  {
    turned[index] = Algebra::FixedSize::matrix_vector_product(
      Algebra::FixedSize::rotation_matrix(attitudes[index]), vectors[index]);
    ++visits[index];
  }
};

/// Defined in RotationBatch.cu. `visits` goes to the device and comes back.
std::vector<Algebra::FixedSize::Vector3<double>> rotate_on_device(
  const std::vector<Algebra::FixedSize::Quaternion<double>>& attitudes,
  const std::vector<Algebra::FixedSize::Vector3<double>>& vectors,
  std::vector<int>& visits,
  int threads_per_block);

} // namespace UnitTests
} // namespace CosmosCUDA

#endif // COSMOS_CUDA_UNIT_TESTS_ROTATION_BATCH_H
