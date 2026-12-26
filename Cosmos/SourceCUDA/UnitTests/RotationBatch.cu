#include "RotationBatch.h"

#include "../Utilities/BatchOnDevice.h"
#include "../Utilities/DeviceArray.h"

#include <vector>

namespace CosmosCUDA
{
namespace UnitTests
{

using Algebra::FixedSize::Quaternion;
using Algebra::FixedSize::Vector3;

std::vector<Vector3<double>> rotate_on_device(
  const std::vector<Quaternion<double>>& attitudes,
  const std::vector<Vector3<double>>& vectors,
  std::vector<int>& visits,
  const int threads_per_block)
{
  const DeviceArray<Quaternion<double>> device_attitudes {
    copy_to_device(attitudes)};
  const DeviceArray<Vector3<double>> device_vectors {copy_to_device(vectors)};
  const DeviceArray<Vector3<double>> device_turned {
    make_device_array<Vector3<double>>(vectors.size())};
  const DeviceArray<int> device_visits {copy_to_device(visits)};

  run_batch_on_device(
    RotationWork {
      device_attitudes.get(),
      device_vectors.get(),
      device_turned.get(),
      device_visits.get()},
    static_cast<int>(vectors.size()),
    threads_per_block);

  std::vector<Vector3<double>> turned(vectors.size());
  copy_to_host(device_turned, turned);
  copy_to_host(device_visits, visits);
  return turned;
}

} // namespace UnitTests
} // namespace CosmosCUDA
