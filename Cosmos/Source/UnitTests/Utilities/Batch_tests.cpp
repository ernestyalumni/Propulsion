#include "Utilities/Batch.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace GoogleUnitTests
{
namespace Batch
{

struct CountVisits
{
  int* visits;

  COSMOS_HOST_DEVICE void operator()(const int index) const
  {
    ++visits[index];
  }
};

/// A sum whose value depends on the order of its terms, and whose length
/// depends on the index.
struct LogisticMap
{
  const double* start;
  double* sum;

  COSMOS_HOST_DEVICE void operator()(const int index) const
  {
    double x {start[index]};
    double total {0.0};
    for (int k {0}; k < 100 * (index % 17); ++k)
    {
      x = 3.9 * x * (1.0 - x);
      total += std::sin(x);
    }
    sum[index] = total;
  }
};

TEST(BatchTests, EveryIndexRunsExactlyOnce)
{
  for (const int count : {0, 1, 7, 1000})
  {
    for (const int threads : {1, 2, 3, 8, 32})
    {
      std::vector<int> visits(static_cast<std::size_t>(count), 0);
      Utilities::run_batch_on_threads(
        CountVisits {visits.data()}, count, threads);
      Utilities::run_batch(CountVisits {visits.data()}, count);
      for (const int seen : visits)
      {
        ASSERT_EQ(seen, 2) << count << " items on " << threads << " threads";
      }
    }
  }
}

TEST(BatchTests, TheNumberOfThreadsDoesNotChangeOneBit)
{
  constexpr int count {500};
  std::vector<double> start(count);
  for (int i {0}; i < count; ++i)
  {
    start[static_cast<std::size_t>(i)] = (i + 0.5) / count;
  }
  std::vector<double> loop(count);
  Utilities::run_batch(LogisticMap {start.data(), loop.data()}, count);
  for (const int threads : {1, 3, 8})
  {
    std::vector<double> threaded(
      count, std::numeric_limits<double>::quiet_NaN());
    Utilities::run_batch_on_threads(
      LogisticMap {start.data(), threaded.data()}, count, threads);
    EXPECT_EQ(
      std::memcmp(loop.data(), threaded.data(), count * sizeof(double)), 0)
      << threads << " threads";
  }
}

TEST(BatchTests, ABatchWithoutThreadsIsRefused)
{
  int visits {0};
  EXPECT_THROW(
    Utilities::run_batch_on_threads(CountVisits {&visits}, 1, 0),
    std::invalid_argument);
  EXPECT_EQ(visits, 0);
}

} // namespace Batch
} // namespace GoogleUnitTests
