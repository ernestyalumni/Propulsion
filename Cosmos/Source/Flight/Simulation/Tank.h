//------------------------------------------------------------------------------
/// \file Tank.h
/// \brief A propellant tank of a flight vehicle, as a table over the mass of the
///   propellant in it.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 4.
/// Rust twin: cosmos_flight::simulation::tank.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_TANK_H
#define FLIGHT_SIMULATION_TANK_H

#include "Aerodynamics/Blending.h"
#include "Dynamics/FlexibleBody/Particle.h"
#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/PropellantSlosh/LateralSlosh.h"
#include "Flight/Simulation/Capacities.h"
#include "Flight/Simulation/StationMasses.h"
#include "Flight/Simulation/VehicleShapes.h"

#include <cmath>
#include <concepts>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace Flight
{
namespace Simulation
{

using Dynamics::FlexibleBody::BodyPoint;
using Dynamics::FlexibleBody::MassParticle;
using Dynamics::FlexibleBody::ShapeIntegrals;

/// The slosh mass where there is no free surface, over the mass of the liquid.
/// A coordinate that moves no mass makes the mass matrix singular, so a full
/// tank keeps this much. A choice, not physics: small against every mass and
/// large against rounding.
inline constexpr double LEAST_SLOSH_FRACTION {1.0e-6};

/// Slices of liquid behind the masses at the load stations. A choice.
inline constexpr int LIQUID_SLICES {64};

/// The two generalized coordinates of a slosh mass: its displacement from the
/// axis of the tank along body y and z, m.
struct SloshCoordinates
{
  int y;
  int z;
};

/// One knot of the table of a tank, as given.
template <std::floating_point Field = double>
struct TankKnotParts
{
  /// Mass of the liquid, kg.
  Field mass;
  /// Damping of the first slosh mode by baffles at this level, relative to
  /// critical. LateralSlosh::ring_baffle_damping gives it.
  Field baffle_damping_ratio;
};

/// A tank and what is in it, as given to the builder. Host only.
template <std::floating_point Field = double>
struct TankParts
{
  Dynamics::PropellantSlosh::TankGeometry<Field> geometry;
  /// Station of the lowest point of the tank, m.
  Field base_station;
  /// kg/m^3.
  Field density;
  /// m^2/s.
  Field kinematic_viscosity;
  /// N/m.
  Field surface_tension;
  /// The coordinates of the first slosh mode, or none for liquid that is taken
  /// as fixed to the tank.
  std::optional<SloshCoordinates> slosh;
  /// In order of increasing mass, 2 to TANK_KNOT_CAPACITY. The first mass is
  /// what the engines cannot use: the tank counts as dry there. With slosh it
  /// must be positive. The last is the most the tank will hold.
  std::vector<TankKnotParts<Field>> knots;
};

/// The contents of a tank at one mass. Every field but the last two is a sum
/// over particles, so a blend of two knots describes a possible distribution of
/// mass.
template <std::floating_point Field, int N>
requires (N >= 1)
struct TankKnot
{
  /// kg.
  Field mass;
  /// Of the liquid alone.
  ShapeIntegrals<Field, N> integrals;
  /// G of the liquid, with the coupling m_s v_i'(x_s) between slosh and bending:
  /// equation (4.5) of the note, kg m/([eta_i][eta_j]).
  Field geometric_stiffness[N][N];
  /// kg.
  Field slosh_mass;
  /// Slosh mass times its station, kg m.
  Field slosh_moment;
  /// m_s Lambda, kg/m: the spring constant per unit axial acceleration.
  Field slosh_stiffness_per_acceleration;
  /// m_s max(Lambda, 1/R), kg/m: the same for liquid that is held because it is
  /// outside the range of the slosh model, equation (4.7). Held sideways, it
  /// rests no farther from the axis than the wall.
  Field holding_stiffness_per_acceleration;
  /// 2 m_s zeta_v sqrt(Lambda) a^(1/4): damping by viscosity per a^(1/4),
  /// equation (4.8) of the note.
  Field viscous_damping;
  /// 2 m_s zeta_b sqrt(Lambda): damping by baffles per a^(1/2).
  Field baffle_damping;
  /// All of the liquid, slosh mass included, at the load stations.
  StationMasses<Field> load_stations;
  /// The particles behind the sums. Only separation, on the host, reads them.
  MassParticle<Field, N> particles[TANK_PARTICLE_COUNT];
  /// Axial acceleration below which surface tension matters, m/s^2.
  Field minimum_axial_acceleration;
  /// The surface is so close to an inverted lower dome that the slosh model
  /// does not hold.
  bool bulkhead_near_surface;
};

/// Adds mass S(station) to `total`: equation (4.4) of the note. Host only.
/// Throws std::invalid_argument where the shapes are not defined.
template <std::floating_point Field, int N>
void add_slope_products_of_mass(
  const Field mass,
  const Field station,
  const VehicleShapes<Field, N>& shapes,
  Field (&total)[N][N])
{
  if (mass == static_cast<Field>(0))
  {
    return;
  }
  Field products[N][N];
  if (!shapes.slope_products(station, products))
  {
    throw std::invalid_argument("no shapes at the station of a mass");
  }
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j < N; ++j)
    {
      total[i][j] += mass * products[i][j];
    }
  }
}

/// One knot of the table. Host only. Throws std::invalid_argument for a mass
/// that the tank does not hold, damping that is negative or not finite, and
/// stations without shapes.
template <std::floating_point Field, int N>
TankKnot<Field, N> make_tank_knot(
  const TankParts<Field>& parts,
  const TankKnotParts<Field>& knot,
  const int tank,
  const VehicleShapes<Field, N>& shapes,
  const std::vector<Field>& load_stations)
{
  namespace Slosh = Dynamics::PropellantSlosh;
  using Aerodynamics::maximum;
  using Aerodynamics::minimum;
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  if (!(knot.baffle_damping_ratio >= zero) ||
    !std::isfinite(knot.baffle_damping_ratio))
  {
    throw std::invalid_argument("the damping by baffles must not be negative");
  }
  const Slosh::LiquidState<Field> liquid {Slosh::make_liquid_state_with_mass(
    parts.geometry,
    parts.density,
    parts.kinematic_viscosity,
    parts.surface_tension,
    knot.mass)};
  const Slosh::LateralSlosh<Field, 1> slosh {
    Slosh::LateralSlosh<Field, 1>::evaluate(parts.geometry, liquid)};
  const Slosh::SloshMode<Field>& mode {slosh.modes[0]};
  const Field centroid {slosh.surface.centroid_station};

  // The slosh mass, or its token where nothing sloshes.
  const bool has_surface {mode.mass > zero};
  Field slosh_mass {has_surface ? mode.mass :
    static_cast<Field>(LEAST_SLOSH_FRACTION) * knot.mass};
  const Field slosh_station {has_surface ? mode.station : centroid};
  const Field reciprocal_length {has_surface ?
    mode.frequency_squared_per_acceleration :
    Slosh::lateral_mode_root<Field>(0) / parts.geometry.radius};
  if (!parts.slosh.has_value())
  {
    slosh_mass = zero;
  }

  // The rest, fixed to the tank, with the inertia that is left: (4.2).
  const Field fixed_mass {knot.mass - slosh_mass};
  const auto share = [fixed_mass, zero](const Field value)
  {
    return fixed_mass > zero ? value / fixed_mass : zero;
  };
  const Field fixed_station {
    share(knot.mass * centroid - slosh_mass * slosh_station)};
  const auto from_mean = [centroid](const Field mass, const Field station)
  {
    const Field distance {station - centroid};
    return mass * distance * distance;
  };
  const Field liquid_inertia {slosh.rigid_mass_inertia +
    from_mean(slosh.rigid_mass, slosh.rigid_mass_station) +
    from_mean(mode.mass, mode.station)};
  const Field fixed_inertia {liquid_inertia -
    from_mean(slosh_mass, slosh_station) -
    from_mean(fixed_mass, fixed_station)};
  const Field spread {std::sqrt(share(maximum(fixed_inertia, zero)))};

  // A particle at a height above the bottom rides on the tank as on a rigid
  // lever where it stands outside.
  const Field height {parts.geometry.height()};
  const auto section_at = [&](const Field level)
  {
    const Field inside {minimum(maximum(level, zero), height)};
    BeamSection<Field, N> section;
    if (!shapes.liquid_section(tank, parts.base_station + inside, section))
    {
      throw std::invalid_argument("no shapes at a station of a tank");
    }
    const Field beyond {level - inside};
    section.station += beyond;
    for (int i {0}; i < N; ++i)
    {
      section.lateral_y[i] += beyond * section.slope_y[i];
      section.lateral_z[i] += beyond * section.slope_z[i];
    }
    return section;
  };
  const BeamSection<Field, N> slosh_section {section_at(slosh_station)};
  const BodyPoint<Field, N> slosh_point {parts.slosh.has_value() ?
    slosh_section.slosh_point(parts.slosh->y, parts.slosh->z) :
    slosh_section.point(zero, zero)};
  const Field half_mass {fixed_mass / two};

  TankKnot<Field, N> result;
  result.mass = knot.mass;
  result.particles[0] = MassParticle<Field, N>::make(
    half_mass, section_at(fixed_station - spread).point(zero, zero));
  result.particles[1] = MassParticle<Field, N>::make(
    half_mass, section_at(fixed_station + spread).point(zero, zero));
  result.particles[2] =
    MassParticle<Field, N>::make(slosh_mass, slosh_point);
  result.integrals = ShapeIntegrals<Field, N>::from_particles(
    result.particles, TANK_PARTICLE_COUNT);

  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j < N; ++j)
    {
      result.geometric_stiffness[i][j] = zero;
    }
  }
  for (const MassParticle<Field, N>& particle : result.particles)
  {
    add_slope_products_of_mass(
      particle.mass, particle.position[0], shapes, result.geometric_stiffness);
  }
  if (parts.slosh.has_value())
  {
    for (int i {0}; i < N; ++i)
    {
      const Field along_y {slosh_mass * slosh_section.slope_y[i]};
      const Field along_z {slosh_mass * slosh_section.slope_z[i]};
      result.geometric_stiffness[i][parts.slosh->y] += along_y;
      result.geometric_stiffness[parts.slosh->y][i] += along_y;
      result.geometric_stiffness[i][parts.slosh->z] += along_z;
      result.geometric_stiffness[parts.slosh->z][i] += along_z;
    }
  }

  result.load_stations = StationMasses<Field>::zero();
  if (!load_stations.empty())
  {
    const int count {static_cast<int>(load_stations.size())};
    const Field slice {
      slosh.surface.station / static_cast<Field>(LIQUID_SLICES)};
    Field second_moment {zero};
    for (int i {0}; i < LIQUID_SLICES; ++i)
    {
      const Field lower {slice * static_cast<Field>(i)};
      const Field volume {parts.geometry.volume_below(lower + slice) -
        parts.geometry.volume_below(lower)};
      const Field mass {parts.density * volume};
      const Field station {
        parts.base_station + lower + static_cast<Field>(0.5) * slice};
      second_moment += mass * station * station;
      result.load_stations.add(
        mass, zero, station, load_stations.data(), count);
    }
    // Liquid turns with less than its rigid inertia. The particles know. An
    // empty tank has none.
    const Field excess {knot.mass > zero ?
      (result.integrals.inertia[1][1] - second_moment) / knot.mass : zero};
    for (int j {0}; j < count; ++j)
    {
      result.load_stations.rotary_inertia[j] +=
        excess * result.load_stations.mass[j];
    }
  }

  const Field per_root {two * slosh_mass * std::sqrt(reciprocal_length)};
  result.slosh_mass = slosh_mass;
  result.slosh_moment = slosh_mass * result.particles[2].position[0];
  result.slosh_stiffness_per_acceleration = slosh_mass * reciprocal_length;
  result.holding_stiffness_per_acceleration = slosh_mass *
    maximum(reciprocal_length, one / parts.geometry.radius);
  result.viscous_damping = per_root * mode.viscous_damping_factor *
    slosh.viscous_group_coefficient;
  result.baffle_damping = per_root * knot.baffle_damping_ratio;
  result.minimum_axial_acceleration = slosh.minimum_axial_acceleration;
  result.bulkhead_near_surface = slosh.bulkhead_near_surface &&
    slosh.surface.location != Slosh::SurfaceLocation::Full;
  return result;
}

/// Where a mass lies in the table of a tank: equation (4.1) of the note.
template <std::floating_point Field = double>
struct TankLocation
{
  /// The knot below; index + 1 exists.
  int index;
  /// Of the way to the next knot, 0 to 1.
  Field fraction;
};

/// The table of one tank.
template <std::floating_point Field, int N>
requires (N >= 1)
struct FlightTank
{
  int knot_count;
  TankKnot<Field, N> knots[TANK_KNOT_CAPACITY];
  bool has_slosh;
  /// Only with slosh.
  SloshCoordinates slosh;

  /// Tank `index` of a vehicle, into zeroed memory. Host only. Throws
  /// std::invalid_argument for a number of knots outside 2 to
  /// TANK_KNOT_CAPACITY, masses that do not increase, a negative one, and none
  /// in a sloshing tank, besides what make_tank_knot refuses.
  static void make(
    const TankParts<Field>& parts,
    const int index,
    const VehicleShapes<Field, N>& shapes,
    const std::vector<Field>& load_stations,
    FlightTank& result)
  {
    const int count {static_cast<int>(parts.knots.size())};
    if (count < 2 || count > TANK_KNOT_CAPACITY)
    {
      throw std::invalid_argument("a tank has two knots at least, twelve at most");
    }
    const Field zero {static_cast<Field>(0)};
    const Field first {parts.knots[0].mass};
    bool is_ordered {
      first >= zero && (!parts.slosh.has_value() || first > zero)};
    for (std::size_t k {1}; k < parts.knots.size(); ++k)
    {
      is_ordered =
        is_ordered && parts.knots[k].mass > parts.knots[k - 1].mass;
    }
    if (!is_ordered)
    {
      throw std::invalid_argument("the knots of a tank are out of order");
    }
    if (!std::isfinite(parts.base_station))
    {
      throw std::invalid_argument("the base of a tank is not finite");
    }
    result.knot_count = count;
    for (int k {0}; k < count; ++k)
    {
      result.knots[k] = make_tank_knot(
        parts, parts.knots[static_cast<std::size_t>(k)], index, shapes,
        load_stations);
    }
    result.has_slosh = parts.slosh.has_value();
    result.slosh = parts.slosh.value_or(SloshCoordinates {0, 0});
  }

  /// The mass that the engines cannot use, kg.
  COSMOS_HOST_DEVICE Field least_mass() const { return knots[0].mass; }

  /// kg.
  COSMOS_HOST_DEVICE Field greatest_mass() const
  {
    return knots[knot_count - 1].mass;
  }

  /// The knot below `mass` (kg) and the fraction of the way to the next one. A
  /// mass outside the table counts as the nearest end.
  COSMOS_HOST_DEVICE TankLocation<Field> locate(const Field mass) const
  {
    int index {0};
    while (index < knot_count - 2 && mass >= knots[index + 1].mass)
    {
      ++index;
    }
    const Field lower {knots[index].mass};
    const Field upper {knots[index + 1].mass};
    const Field fraction {(mass - lower) / (upper - lower)};
    return TankLocation<Field> {
      index,
      Aerodynamics::minimum(
        Aerodynamics::maximum(fraction, static_cast<Field>(0)),
        static_cast<Field>(1))};
  }

  /// Appends the particles that stand for `mass` kilograms of propellant: those
  /// of the two knots around it, with their shares. Host only.
  void append_particles(
    const Field mass,
    std::vector<MassParticle<Field, N>>& particles) const
  {
    const TankLocation<Field> at {locate(mass)};
    const Field shares[2] {static_cast<Field>(1) - at.fraction, at.fraction};
    for (int offset {0}; offset < 2; ++offset)
    {
      for (MassParticle<Field, N> particle :
        knots[at.index + offset].particles)
      {
        particle.mass = particle.mass * shares[offset];
        particles.push_back(particle);
      }
    }
  }
};

static_assert(std::is_trivially_copyable_v<FlightTank<double, 3>>);
static_assert(std::is_aggregate_v<FlightTank<double, 3>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_TANK_H
