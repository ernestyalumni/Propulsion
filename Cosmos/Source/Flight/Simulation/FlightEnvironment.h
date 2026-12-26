//------------------------------------------------------------------------------
/// \file FlightEnvironment.h
/// \brief Planet, air and wind around a flight.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 6.1.
/// Rust twin: cosmos_flight::simulation::environment.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_FLIGHT_ENVIRONMENT_H
#define FLIGHT_SIMULATION_FLIGHT_ENVIRONMENT_H

#include "Atmosphere/FlightCondition.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Atmosphere/Wind.h"
#include "Flight/Simulation/FlightDispersions.h"

#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Atmosphere::DrydenParameters;
using Atmosphere::DrydenState;
using Atmosphere::FlightCondition;

/// A discrete gust whose position is an altitude.
template <std::floating_point Field = double>
struct AltitudeGust
{
  Atmosphere::OneMinusCosineGust<Field> gust;
  /// Where it comes from, rad, clockwise from north.
  Field direction;
};

enum class TurbulenceKind : int
{
  None,
  Earth,
  /// The same at every height. For Mars nothing is published, so the numbers
  /// are the caller's to justify.
  Uniform
};

/// Where the intensity and the scale of turbulence come from; `kind` says which
/// member counts.
template <std::floating_point Field = double>
struct TurbulenceModel
{
  TurbulenceKind kind;
  Atmosphere::EarthTurbulence<Field> earth;
  DrydenParameters<Field> uniform;

  COSMOS_HOST_DEVICE static TurbulenceModel from(
    const Atmosphere::EarthTurbulence<Field>& earth)
  {
    TurbulenceModel model {};
    model.kind = TurbulenceKind::Earth;
    model.earth = earth;
    return model;
  }

  COSMOS_HOST_DEVICE static TurbulenceModel from(
    const DrydenParameters<Field>& uniform)
  {
    TurbulenceModel model {};
    model.kind = TurbulenceKind::Uniform;
    model.uniform = uniform;
    return model;
  }
};

/// Everything outside the vehicle.
template <std::floating_point Field = double>
struct FlightEnvironment
{
  /// On Mars Planet::mars().with_level_flattening(): the air lies on level
  /// surfaces.
  Atmosphere::Planet<Field> planet;
  Atmosphere::PlanetaryAtmosphere<Field> atmosphere;
  bool has_wind;
  Atmosphere::WindProfile<Field> wind;
  bool has_gust;
  AltitudeGust<Field> gust;
  TurbulenceModel<Field> turbulence;
  /// Altitude of the ground, m, from which turbulence counts its height.
  Field ground_altitude;

  /// Still air.
  COSMOS_HOST_DEVICE static FlightEnvironment calm(
    const Atmosphere::Planet<Field>& planet,
    const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere)
  {
    FlightEnvironment environment {};
    environment.planet = planet;
    environment.atmosphere = atmosphere;
    return environment;
  }

  COSMOS_HOST_DEVICE bool has_turbulence() const
  {
    return turbulence.kind != TurbulenceKind::None;
  }

  /// Turbulence at an altitude in m. False if there is none.
  COSMOS_HOST_DEVICE bool turbulence_parameters(
    const Field altitude,
    DrydenParameters<Field>& result) const
  {
    if (!has_turbulence())
    {
      return false;
    }
    result = turbulence.kind == TurbulenceKind::Earth ?
      turbulence.earth.parameters_at(altitude - ground_altitude) :
      turbulence.uniform;
    return true;
  }

  /// The air around a point at an inertial position in m that moves with an
  /// inertial velocity in m/s, with the factors on wind and density applied.
  /// `state` of the turbulence may be null for none.
  COSMOS_HOST_DEVICE FlightCondition<Field> condition_at(
    const FlightDispersions<Field>& dispersions,
    const DrydenState<Field>* const state,
    const Vector3<Field>& position,
    const Vector3<Field>& velocity) const
  {
    using namespace Algebra::FixedSize;
    const Field zero {static_cast<Field>(0)};
    const Atmosphere::GeodeticPosition<Field> geodetic {
      Atmosphere::geodetic_position(planet, position)};
    const Field altitude {geodetic.altitude};
    const Atmosphere::HorizontalWind<Field> mean_wind {has_wind ?
      wind.wind_at(altitude) : Atmosphere::HorizontalWind<Field> {zero, zero}};
    Vector3<Field> local {mean_wind.velocity()};
    if (has_gust)
    {
      const Atmosphere::HorizontalWind<Field> blowing {
        gust.gust.speed(altitude), gust.direction};
      local = add(local, blowing.velocity());
    }
    Vector3<Field> moving_air {has_wind || has_gust ?
      Atmosphere::local_to_inertial(geodetic, scale(local, dispersions.wind)) :
      zero_vector<Field>()};
    DrydenParameters<Field> parameters;
    if (state != nullptr && turbulence_parameters(altitude, parameters))
    {
      const Vector3<Field> relative {Atmosphere::air_relative_velocity(
        planet, moving_air, position, velocity)};
      const Vector3<Field> relative_local {matrix_vector_product(
        Atmosphere::east_north_up(geodetic), relative)};
      const Vector3<Field> gusts {Atmosphere::turbulence_velocity(
        mean_wind, parameters, *state, relative_local)};
      moving_air = add_scaled(
        moving_air, static_cast<Field>(1),
        Atmosphere::local_to_inertial(geodetic, gusts));
    }
    FlightCondition<Field> condition {Atmosphere::flight_condition_at_altitude(
      planet, atmosphere, altitude, moving_air, position, velocity)};
    condition.atmosphere.density *= dispersions.density;
    condition.atmosphere.pressure *= dispersions.density;
    condition.atmosphere.mean_free_path /= dispersions.density;
    condition.dynamic_pressure *= dispersions.density;
    return condition;
  }
};

static_assert(std::is_trivially_copyable_v<FlightEnvironment<double>>);
static_assert(std::is_aggregate_v<FlightEnvironment<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_FLIGHT_ENVIRONMENT_H
