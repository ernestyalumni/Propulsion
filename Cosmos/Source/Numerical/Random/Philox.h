//------------------------------------------------------------------------------
/// \file Philox.h
/// \brief Random numbers that are a function of a counter: Philox4x32, uniform
///   and normal numbers from it, and the counter this library uses.
///
/// Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as easy as 1, 2,
/// 3", SC 2011, section 4.3. Derivation:
/// documents/derivations/WindAndFlightCondition.md, section 2.
///
/// The draw of (seed, trajectory, step, channel) is the same words on every
/// machine, whatever was drawn before it. There is no state to store, so a CPU
/// and a GPU may compute the steps and the trajectories in any order.
///
/// Rust twin: cosmos_numerical::random and cosmos_numerical::random::philox.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_RANDOM_PHILOX_H
#define NUMERICAL_RANDOM_PHILOX_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstdint>
#include <numbers>

namespace Numerical
{
namespace Random
{

/// The multipliers of words 2 and 0. Both odd, so a round can be undone.
inline constexpr std::uint32_t philox_multiplier_of_word_2 {0xCD9E8D57u};
inline constexpr std::uint32_t philox_multiplier_of_word_0 {0xD2511F53u};
/// Weyl increments of the two words of the key: the upper halves of the paper's
/// 64-bit constants for the golden ratio and sqrt(3) - 1.
inline constexpr std::uint32_t philox_first_key_increment {0x9E3779B9u};
inline constexpr std::uint32_t philox_second_key_increment {0xBB67AE85u};
/// The rounds of the generator that this library draws from.
inline constexpr int philox_rounds {10};

/// Four 32-bit words: a counter, or what the generator makes of it.
struct RandomWords
{
  std::uint32_t entries[4];

  COSMOS_HOST_DEVICE std::uint32_t& operator[](const int i)
  {
    return entries[i];
  }

  COSMOS_HOST_DEVICE const std::uint32_t& operator[](const int i) const
  {
    return entries[i];
  }
};

/// The two words of a key.
struct RandomKey
{
  std::uint32_t entries[2];
};

/// COUNT numbers, one draw.
template <std::floating_point Field, int COUNT>
struct RandomNumbers
{
  Field entries[COUNT];

  COSMOS_HOST_DEVICE Field& operator[](const int i)
  {
    return entries[i];
  }

  COSMOS_HOST_DEVICE const Field& operator[](const int i) const
  {
    return entries[i];
  }
};

/// Philox4x32 with the given number of rounds. For one key it is a bijection of
/// the counters, so two counters never give the same four words.
template <int ROUNDS>
COSMOS_HOST_DEVICE RandomWords philox_4x32(
  const RandomWords& counter,
  const RandomKey& key)
{
  static_assert(ROUNDS >= 0);
  RandomWords x {counter};
  RandomKey k {key};
  for (int round {0}; round < ROUNDS; ++round)
  {
    const std::uint64_t left {
      static_cast<std::uint64_t>(philox_multiplier_of_word_2) * x[2]};
    const std::uint64_t right {
      static_cast<std::uint64_t>(philox_multiplier_of_word_0) * x[0]};
    x = RandomWords {{
      static_cast<std::uint32_t>(left >> 32) ^ x[1] ^ k.entries[0],
      static_cast<std::uint32_t>(left),
      static_cast<std::uint32_t>(right >> 32) ^ x[3] ^ k.entries[1],
      static_cast<std::uint32_t>(right)}};
    // Modulo 2^32, which is what unsigned arithmetic does. After the last round
    // nothing reads the key again.
    k.entries[0] += philox_first_key_increment;
    k.entries[1] += philox_second_key_increment;
  }
  return x;
}

COSMOS_HOST_DEVICE inline RandomWords philox_4x32_10(
  const RandomWords& counter,
  const RandomKey& key)
{
  return philox_4x32<philox_rounds>(counter, key);
}

/// (word + 1/2) / 2^32, the centre of one of 2^32 equal cells. Never 0. Formed
/// in double precision and then rounded, so every precision draws one number;
/// single precision can round it to 1.
template <std::floating_point Field = double>
COSMOS_HOST_DEVICE Field uniform_from_word(const std::uint32_t word)
{
  constexpr double cells {4294967296.0};
  return static_cast<Field>((static_cast<double>(word) + 0.5) / cells);
}

/// Two independent standard normal numbers from two uniform ones in (0, 1]
/// (Box and Muller).
template <std::floating_point Field>
COSMOS_HOST_DEVICE RandomNumbers<Field, 2> standard_normal_pair(
  const Field first,
  const Field second)
{
  const Field two {static_cast<Field>(2)};
  const Field radius {std::sqrt(-two * std::log(first))};
  const Field angle {two * std::numbers::pi_v<Field> * second};
  return RandomNumbers<Field, 2> {{
    radius * std::cos(angle),
    radius * std::sin(angle)}};
}

/// One stream of random numbers. A trajectory of a Monte Carlo batch, and
/// within it each use of random numbers (a channel), has its own.
struct RandomStream
{
  std::uint64_t seed;
  std::uint32_t trajectory;
  std::uint32_t channel;

  /// \param block for a step that needs more than four words.
  COSMOS_HOST_DEVICE RandomWords words(
    const std::uint32_t step,
    const std::uint32_t block) const
  {
    return philox_4x32_10(
      RandomWords {{block, channel, step, trajectory}},
      RandomKey {{
        static_cast<std::uint32_t>(seed),
        static_cast<std::uint32_t>(seed >> 32)}});
  }

  template <std::floating_point Field = double>
  COSMOS_HOST_DEVICE RandomNumbers<Field, 4> uniforms(
    const std::uint32_t step,
    const std::uint32_t block) const
  {
    const RandomWords drawn {words(step, block)};
    return RandomNumbers<Field, 4> {{
      uniform_from_word<Field>(drawn[0]),
      uniform_from_word<Field>(drawn[1]),
      uniform_from_word<Field>(drawn[2]),
      uniform_from_word<Field>(drawn[3])}};
  }

  template <std::floating_point Field = double>
  COSMOS_HOST_DEVICE RandomNumbers<Field, 4> standard_normals(
    const std::uint32_t step,
    const std::uint32_t block) const
  {
    const RandomNumbers<Field, 4> u {uniforms<Field>(step, block)};
    const RandomNumbers<Field, 2> front {standard_normal_pair(u[0], u[1])};
    const RandomNumbers<Field, 2> back {standard_normal_pair(u[2], u[3])};
    return RandomNumbers<Field, 4> {{front[0], front[1], back[0], back[1]}};
  }
};

} // namespace Random
} // namespace Numerical

#endif // NUMERICAL_RANDOM_PHILOX_H
