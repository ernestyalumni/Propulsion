#include "RotationBatch.h"

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/Batch.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

namespace GoogleUnitTests
{
namespace BatchOnDevice
{

using namespace Algebra::FixedSize;
using CosmosCUDA::UnitTests::RotationWork;
using CosmosCUDA::UnitTests::rotate_on_device;

/// Whole blocks, a partly empty last block, one item, and none.
TEST(BatchOnDeviceTests, TheDeviceVisitsEveryIndexOnceAndAgreesWithTheHost)
{
  for (const int count : {0, 1, 127, 128, 129, 1000003})
  {
    const auto size = static_cast<std::size_t>(count);
    std::vector<Quaternion<double>> attitudes(size);
    std::vector<Vector3<double>> vectors(size);
    for (std::size_t i {0}; i < size; ++i)
    {
      const double angle {0.001 * static_cast<double>(i)};
      attitudes[i] = normalized_quaternion(Quaternion<double> {
        {std::cos(angle), std::sin(angle), 0.25, -0.5}});
      vectors[i] = Vector3<double> {{1.0, -2.0, std::sin(3.0 * angle)}};
    }

    std::vector<Vector3<double>> on_host(size);
    std::vector<int> host_visits(size, 0);
    Utilities::run_batch(
      RotationWork {
        attitudes.data(), vectors.data(), on_host.data(), host_visits.data()},
      count);
    std::vector<int> device_visits(size, 0);
    const std::vector<Vector3<double>> on_device {
      rotate_on_device(attitudes, vectors, device_visits, 128)};

    // The device fuses a * b + c into one rounding and the host may not. Each
    // component is a sum of a few products no larger than |v|.
    const double allowed {16.0 * Utilities::MACHINE_EPSILON<double>};
    for (std::size_t i {0}; i < size; ++i)
    {
      ASSERT_EQ(device_visits[i], 1) << "index " << i << " of " << count;
      ASSERT_LE(
        norm(subtract(on_device[i], on_host[i])), allowed * norm(vectors[i]))
        << "index " << i << " of " << count;
    }
  }
}

} // namespace BatchOnDevice
} // namespace GoogleUnitTests
