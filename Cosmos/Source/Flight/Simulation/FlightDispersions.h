//------------------------------------------------------------------------------
/// \file FlightDispersions.h
/// \brief What differs between the flights of a Monte Carlo campaign.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 11.
/// Whoever runs the campaign draws the numbers; here they are plain data.
///
/// Rust twin: cosmos_flight::simulation::dispersions.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_FLIGHT_DISPERSIONS_H
#define FLIGHT_SIMULATION_FLIGHT_DISPERSIONS_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Flight/Simulation/Capacities.h"
#include "Numerical/Random/Philox.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Algebra::FixedSize::Vector3;

/// An engine that stops at once and for good.
template <std::floating_point Field = double>
struct EngineFailure
{
  /// Index into the engines of the vehicle.
  int engine;
  /// Mission time, s. It takes effect at the next control period.
  Field time;
};

/// Constant errors of navigation, added to the truth.
template <std::floating_point Field = double>
struct NavigationErrors
{
  /// m, inertial components.
  Vector3<Field> position;
  /// m/s, inertial components.
  Vector3<Field> velocity;
  /// rad, a small rotation about body axes.
  Vector3<Field> attitude;
  /// rad/s, body components.
  Vector3<Field> angular_velocity;

  COSMOS_HOST_DEVICE static NavigationErrors none()
  {
    using Algebra::FixedSize::zero_vector;
    return NavigationErrors {
      zero_vector<Field>(), zero_vector<Field>(), zero_vector<Field>(),
      zero_vector<Field>()};
  }
};

/// Factors on the nominal model, failures, navigation errors and turbulence.
template <std::floating_point Field = double>
struct FlightDispersions
{
  /// On density and pressure of the air. Its temperature stays.
  Field density;
  /// On the mean wind and the gust.
  Field wind;
  /// On the chamber pressure, so on the thrust in vacuum and on the flow.
  Field thrust;
  /// On the thrust per flow, by way of the flow.
  Field specific_impulse;
  /// On every mass of the structure, not on its stiffness.
  Field dry_mass;
  /// On every aerodynamic force.
  Field aerodynamic_force;
  /// On the drag of the body across a slow stream, before the factor above. The
  /// least certain number of the aerodynamics: note, section 6.4.
  Field crossflow_drag;
  int engine_failure_count;
  EngineFailure<Field> engine_failures[ENGINE_FAILURE_CAPACITY];
  NavigationErrors<Field> navigation_errors;
  /// Turbulence blows only with a stream here and a model in the environment.
  bool has_turbulence;
  Numerical::Random::RandomStream turbulence;

  /// The nominal flight.
  COSMOS_HOST_DEVICE static FlightDispersions none()
  {
    const Field one {static_cast<Field>(1)};
    FlightDispersions result {};
    result.density = one;
    result.wind = one;
    result.thrust = one;
    result.specific_impulse = one;
    result.dry_mass = one;
    result.aerodynamic_force = one;
    result.crossflow_drag = one;
    result.navigation_errors = NavigationErrors<Field>::none();
    return result;
  }

  /// Every factor is finite and not negative, those that divide or carry the
  /// mass are positive, and failures name an engine that exists.
  COSMOS_HOST_DEVICE bool is_valid(const int engine_count) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field not_negative[] {
      density, wind, thrust, aerodynamic_force, crossflow_drag};
    for (const Field factor : not_negative)
    {
      if (!(factor >= zero) || !std::isfinite(factor))
      {
        return false;
      }
    }
    if (!(specific_impulse > zero) || !std::isfinite(specific_impulse) ||
      !(dry_mass > zero) || !std::isfinite(dry_mass) ||
      engine_failure_count < 0 ||
      engine_failure_count > ENGINE_FAILURE_CAPACITY)
    {
      return false;
    }
    for (int i {0}; i < engine_failure_count; ++i)
    {
      const EngineFailure<Field>& failure {engine_failures[i]};
      if (failure.engine < 0 || failure.engine >= engine_count ||
        failure.engine >= ENGINE_CAPACITY || !std::isfinite(failure.time))
      {
        return false;
      }
    }
    return true;
  }
};

static_assert(std::is_trivially_copyable_v<FlightDispersions<double>>);
static_assert(std::is_aggregate_v<FlightDispersions<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_FLIGHT_DISPERSIONS_H
