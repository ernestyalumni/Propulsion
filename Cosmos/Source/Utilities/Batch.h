//------------------------------------------------------------------------------
/// \file Batch.h
/// \brief Independent pieces of work, run on the host in a loop or on threads.
///
/// A work object is plain data with a host/device operator()(int index). It
/// computes one item and writes only what belongs to that index. The loop and
/// the threads here, and the kernel in Cosmos/SourceCUDA/Utilities/
/// BatchOnDevice.h, call the same operator. So a test on the host tests what a
/// kernel runs, and a speedup compares two runs of the same work.
///
/// Because no item reads what another one writes, the results do not depend on
/// the number of threads or on their timing, to the last bit.
//------------------------------------------------------------------------------
#ifndef UTILITIES_BATCH_H
#define UTILITIES_BATCH_H

#include <atomic>
#include <concepts>
#include <cstddef>
#include <future>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace Utilities
{

/// Trivially copyable, because a kernel receives it as bytes.
template <typename Work>
concept BatchWork = std::is_trivially_copyable_v<Work> &&
  requires(const Work& work, const int index)
  {
    { work(index) } -> std::same_as<void>;
  };

/// Calls work(0), ..., work(count - 1) on the calling thread.
template <BatchWork Work>
void run_batch(const Work& work, const int count)
{
  for (int index {0}; index < count; ++index)
  {
    work(index);
  }
}

/// The same on `threads` host threads, the calling one included. Each takes the
/// next index when it is free, because items may differ in length. Throws
/// std::invalid_argument when there is no thread to run on.
template <BatchWork Work>
void run_batch_on_threads(const Work& work, const int count, const int threads)
{
  if (threads < 1)
  {
    throw std::invalid_argument("a batch needs at least one thread");
  }
  std::atomic<int> next {0};
  const auto run = [&work, &next, count]()
  {
    for (int index {next++}; index < count; index = next++)
    {
      work(index);
    }
  };
  // The destructor of a future from std::async waits for its thread.
  std::vector<std::future<void>> others;
  others.reserve(static_cast<std::size_t>(threads - 1));
  for (int i {1}; i < threads; ++i)
  {
    others.push_back(std::async(std::launch::async, run));
  }
  run();
}

} // namespace Utilities

#endif // UTILITIES_BATCH_H
