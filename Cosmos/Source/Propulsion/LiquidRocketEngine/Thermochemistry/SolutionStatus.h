//------------------------------------------------------------------------------
/// \file SolutionStatus.h
/// \brief How a solve of the thermochemistry module ended.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, sections 4.7, 6.3
/// and 12. Solvers run inside a CUDA kernel, so they report by a status and
/// never throw. Every status but Converged comes with NaN in the numbers it
/// belongs to, so a result that was not checked cannot pass for an answer.
/// Rust twin: cosmos_propulsion::liquid_engine::thermochemistry.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_SOLUTION_STATUS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_SOLUTION_STATUS_H

#include <concepts>
#include <limits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

enum class SolutionStatus
{
  Converged,
  /// The answer is colder than the data of the species.
  TemperatureBelowRange,
  /// The answer is hotter than the data of the species.
  TemperatureAboveRange,
  /// The iteration ran out, or no step raised the dual value.
  NotConverged,
  /// The arguments describe no state.
  InvalidInput,
  /// The exit pressure asked for is not below that of the throat.
  NotChoked
};

/// A scalar constant, because the functions of std::numeric_limits are host
/// code to nvcc (CUDA C++ Programming Guide 13.0.2, section 18.5.22.4).
template <std::floating_point Field>
inline constexpr Field NOT_A_NUMBER {std::numeric_limits<Field>::quiet_NaN()};

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_SOLUTION_STATUS_H
