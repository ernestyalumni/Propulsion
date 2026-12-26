//------------------------------------------------------------------------------
/// \file LateralSlosh.h
/// \brief Lateral sloshing in a tank as an equivalent mechanical system.
///
/// A tank of liquid under axial acceleration a loads its vehicle exactly as a
/// fixed mass with inertia plus one mass on a spring per lateral mode does, for
/// every small motion of the tank. LateralSlosh::evaluate() gives those masses,
/// their stations and lambda = omega^2 / a, which depends on the geometry only.
/// LateralSlosh::springs() gives the springs and dampers at the acceleration of
/// the moment, or the SloshRegime that says why there are none: in a coast,
/// under reversed acceleration or in a belly flop no spring describes the
/// liquid.
///
/// Stations are measured along the axis from the lowest point of the tank
/// toward the nose. All quantities are SI. Each slosh mass moves in both
/// lateral directions with the same parameters, by symmetry.
///
/// Exact for an upright cylinder. Domes are an equal-volume approximation; its
/// error is tabulated in the note.
///
/// Derivation: documents/derivations/PropellantSlosh.md, sections 5, 11, 13 and
/// 14. Equation numbers are the note's.
///
/// Rust twin: cosmos_dynamics::propellant_slosh::lateral_slosh.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_PROPELLANT_SLOSH_LATERAL_SLOSH_H
#define DYNAMICS_PROPELLANT_SLOSH_LATERAL_SLOSH_H

#include "Dynamics/PropellantSlosh/Cylinder.h"
#include "Dynamics/PropellantSlosh/Damping.h"
#include "Dynamics/PropellantSlosh/Tank.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace Dynamics
{
namespace PropellantSlosh
{

/// Smallest Bond number rho a r_s^2 / sigma at which surface tension is left
/// out. NASA SP-8009, section 2.3: it has some effect near 100 and must be
/// considered near 10.
inline constexpr double bond_number_limit {100.0};

/// Largest lateral over axial acceleration, which is the slope of the settled
/// surface. NASA tests found the frequency down by more than 5 % at wave
/// heights near a quarter radius (NTRS 20220013819, slide 11). To apply that to
/// the slope is this module's step.
inline constexpr double surface_tilt_limit {0.25};

/// Smallest height of the surface above the apex of an inverted lower dome, in
/// tank radii. An estimate, chosen from the comparison in the note, section
/// 11.4: lambda of the first mode is 12 to 17 % too high there, as wrong as in
/// a lower dome, and the error grows quickly below.
inline constexpr double bulkhead_clearance_limit {0.25};

/// The liquid in a tank. Build one with make_liquid_state_with_mass() or
/// make_liquid_state_with_level(), which validate.
template <std::floating_point Field = double>
struct LiquidState
{
  /// kg/m^3.
  Field density;
  /// m^2/s; zero leaves out viscous damping.
  Field kinematic_viscosity;
  /// N/m; zero leaves out the check of the Bond number.
  Field surface_tension;
  /// kg. A simulation updates it as the tank drains.
  Field mass;
};

/// `mass` kilograms of liquid in `tank`; density in kg/m^3, kinematic viscosity
/// in m^2/s, surface tension in N/m. Host only.
template <std::floating_point Field>
LiquidState<Field> make_liquid_state_with_mass(
  const TankGeometry<Field>& tank,
  const Field density,
  const Field kinematic_viscosity,
  const Field surface_tension,
  const Field mass)
{
  const Field zero {static_cast<Field>(0)};
  if (!(density > zero) || !std::isfinite(density))
  {
    throw std::invalid_argument("density must be positive");
  }
  if (!(kinematic_viscosity >= zero) || !std::isfinite(kinematic_viscosity))
  {
    throw std::invalid_argument("kinematic viscosity must not be negative");
  }
  if (!(surface_tension >= zero) || !std::isfinite(surface_tension))
  {
    throw std::invalid_argument("surface tension must not be negative");
  }
  const Field round_off {
    static_cast<Field>(1) +
    static_cast<Field>(2) * Utilities::MACHINE_EPSILON<Field>};
  if (!(mass >= zero) || !(mass / density <= tank.capacity() * round_off))
  {
    throw std::invalid_argument("liquid mass does not fit in the tank");
  }
  return LiquidState<Field> {
    density,
    kinematic_viscosity,
    surface_tension,
    mass};
}

/// Liquid up to `level` metres above the lowest point of `tank`. Host only.
template <std::floating_point Field>
LiquidState<Field> make_liquid_state_with_level(
  const TankGeometry<Field>& tank,
  const Field density,
  const Field kinematic_viscosity,
  const Field surface_tension,
  const Field level)
{
  if (!(level >= static_cast<Field>(0)) || !(level <= tank.height()))
  {
    throw std::invalid_argument("liquid level is outside the tank");
  }
  return make_liquid_state_with_mass(
    tank,
    density,
    kinematic_viscosity,
    surface_tension,
    density * tank.volume_below(level));
}

/// One lateral mode as a mass that slides across the tank on a spring.
template <std::floating_point Field = double>
struct SloshMode
{
  /// kg, eq. (47).
  Field mass;
  /// Station at which the spring attaches, m above the lowest point of the
  /// tank, eq. (48).
  Field station;
  /// omega^2 / a, 1/m, eq. (46). The spring stiffness is this times the slosh
  /// mass times the axial acceleration of the moment.
  Field frequency_squared_per_acceleration;
  /// Height of the wave at the wall per unit displacement of the mass, eq.
  /// (47).
  Field wave_height_per_displacement;
  /// Viscous damping ratio over the viscous group, eqs. (53), (52).
  Field viscous_damping_factor;
  /// Damping ratio by baffles. Zero until the caller sets it, for example from
  /// LateralSlosh::ring_baffle_damping(), which needs a wave height.
  Field baffle_damping_ratio;

  /// Length of the equivalent pendulum, m: 1 / lambda, at every acceleration.
  COSMOS_HOST_DEVICE Field pendulum_length() const
  {
    return static_cast<Field>(1) / frequency_squared_per_acceleration;
  }

  /// Station of the hinge of the equivalent pendulum, m, eq. (40). The bob
  /// hangs at `station`.
  COSMOS_HOST_DEVICE Field pendulum_hinge_station() const
  {
    return station + pendulum_length();
  }
};

/// Whether the linear model describes the liquid, and if not, why.
enum class SloshRegime
{
  /// The model holds.
  Linear,
  /// The tank is empty or full, to round-off. Also reported for a liquid mass
  /// that is not a number.
  NoFreeSurface,
  /// The surface is below the apex of an inverted lower dome, or less than
  /// `bulkhead_clearance_limit` radii above it.
  BulkheadNearSurface,
  /// The axial acceleration does not press the liquid onto the lower end:
  /// coast, or reversed acceleration. Also reported for one that is not finite.
  Unsettled,
  /// The Bond number is below `bond_number_limit`.
  CapillaryInfluenced,
  /// The lateral acceleration exceeds `surface_tilt_limit` times the axial one,
  /// as in a belly flop.
  LargeSurfaceTilt
};

/// The spring and damper of one mode at the axial acceleration of the moment.
template <std::floating_point Field = double>
struct SloshSpring
{
  /// Undamped natural frequency, rad/s.
  Field natural_frequency;
  /// Fraction of critical damping, viscous plus baffles.
  Field damping_ratio;
  /// N/m.
  Field stiffness;
  /// N s/m.
  Field damping;
};

/// Liquid in a tank as `Modes` slosh masses and one fixed mass, eq. (24).
///
/// The masses add up to the liquid mass and their first moment is that of the
/// liquid, for every number of modes: the modes left out are part of the fixed
/// mass.
template <std::floating_point Field = double, int Modes = 2>
struct LateralSlosh
{
  static_assert(
    Modes >= 1 && Modes <= lateral_mode_count,
    "between one and lateral_mode_count modes");

  /// First mode first.
  SloshMode<Field> modes[Modes];
  /// Mass fixed to the tank, kg.
  Field rigid_mass;
  /// Its station, m. In shallow liquid this is above the surface, and that is
  /// right (note, section 10).
  Field rigid_mass_station;
  /// Its transverse inertia about its own centre, kg m^2. The liquid has no
  /// roll inertia: a smooth axisymmetric tank turns about it freely.
  Field rigid_mass_inertia;
  /// kg.
  Field liquid_mass;
  /// The undisturbed surface.
  FreeSurface<Field> surface;
  /// Depth of the cylinder with the same volume, m, eq. (45).
  Field equivalent_depth;
  /// The viscous group times the fourth root of the axial acceleration,
  /// (m/s^2)^(1/4).
  Field viscous_group_coefficient;
  /// Axial acceleration at which the Bond number is `bond_number_limit`, m/s^2.
  Field minimum_axial_acceleration;
  /// See SloshRegime::BulkheadNearSurface.
  bool bulkhead_near_surface;
  /// True unless the liquid fills an upright cylinder, for which the model is
  /// exact. Errors: note, section 11.4.
  bool equal_volume_approximation;

  /// The equivalent system of `liquid` in `tank`, eqs. (45) to (50).
  ///
  /// Cheap enough to call at every step of a simulation. The result is finite
  /// for finite input. An empty tank gives zeros. A full tank, or a level
  /// beside an inverted dome, gives a fixed mass and slosh masses of zero.
  COSMOS_HOST_DEVICE static LateralSlosh evaluate(
    const TankGeometry<Field>& tank,
    const LiquidState<Field>& liquid)
  {
    const Field zero {static_cast<Field>(0)};
    const Field volume {liquid.mass / liquid.density};
    LateralSlosh slosh {};
    slosh.surface = tank.free_surface(volume);
    const FreeSurface<Field>& surface {slosh.surface};
    const SurfaceLocation location {surface.location};
    if (location == SurfaceLocation::Empty)
    {
      return slosh;
    }

    // The widest wetted radius, eq. (45).
    const Field radius {
      location == SurfaceLocation::LowerDome ? surface.radius : tank.radius};
    const Field depth {
      volume / (std::numbers::pi_v<Field> * radius * radius)};
    const Field inertia {
      liquid.mass * contained_liquid_inertia(radius, depth)};
    const bool flat_top {
      location != SurfaceLocation::Full || tank.upper_dome_height == zero};
    const bool upright_cylinder {
      tank.lower_dome_height == zero
      && location != SurfaceLocation::UpperDome
      && flat_top};
    slosh.liquid_mass = liquid.mass;
    slosh.rigid_mass = liquid.mass;
    slosh.rigid_mass_station = surface.centroid_station;
    slosh.rigid_mass_inertia = inertia;
    slosh.equivalent_depth = depth;
    slosh.equal_volume_approximation = !upright_cylinder;
    slosh.bulkhead_near_surface =
      tank.lower_dome_height < zero
      && surface.station + tank.lower_dome_height
        < static_cast<Field>(bulkhead_clearance_limit) * tank.radius;
    if (location == SurfaceLocation::Full
      || location == SurfaceLocation::Annulus)
    {
      return slosh;
    }

    const Field surface_radius {surface.radius};
    const Field relative_radius {surface_radius / tank.radius};
    const Field depth_over_radius {depth / surface_radius};
    // Zeroth, first and second moments of the slosh masses about the centre of
    // gravity of the liquid. Distances from there keep the digits of the
    // inertia, which squares of stations would lose.
    Field mass_sum {zero};
    Field first_moment {zero};
    Field second_moment {zero};
    for (int n {0}; n < Modes; ++n)
    {
      const Field root {lateral_mode_root<Field>(n)};
      Field lambda {
        PropellantSlosh::frequency_squared_per_acceleration(
          root, surface_radius, depth)};
      if (location == SurfaceLocation::UpperDome)
      {
        lambda *= constriction_factor(n, relative_radius * relative_radius);
      }
      SloshMode<Field>& mode {slosh.modes[n]};
      mode.mass = liquid.density * slosh_volume(root, surface_radius, lambda);
      mode.station =
        surface.station - slosh_mass_submergence(root, radius, depth);
      mode.frequency_squared_per_acceleration = lambda;
      mode.wave_height_per_displacement =
        PropellantSlosh::wave_height_per_displacement(
          root, surface_radius, lambda);
      mode.viscous_damping_factor = n == 0 ?
        measured_fundamental_damping_factor(depth_over_radius) :
        laminar_damping_factor(root, depth_over_radius);
      const Field distance {mode.station - surface.centroid_station};
      mass_sum += mode.mass;
      first_moment += mode.mass * distance;
      second_moment += mode.mass * distance * distance;
    }

    slosh.rigid_mass = liquid.mass - mass_sum;
    const Field rigid_distance {-first_moment / slosh.rigid_mass};
    slosh.rigid_mass_station = surface.centroid_station + rigid_distance;
    slosh.rigid_mass_inertia =
      inertia - second_moment
      - slosh.rigid_mass * rigid_distance * rigid_distance;
    slosh.viscous_group_coefficient = viscous_group(
      liquid.kinematic_viscosity, surface_radius, static_cast<Field>(1));
    slosh.minimum_axial_acceleration =
      static_cast<Field>(bond_number_limit) * liquid.surface_tension
      / (liquid.density * surface_radius * surface_radius);
    return slosh;
  }

  /// Whether the model holds, note, section 13. Both arguments are components
  /// of the specific acceleration of the tank in body axes, m/s^2, without
  /// gravity: axial, positive toward the nose, and the magnitude or either sign
  /// of the lateral one.
  [[nodiscard]] COSMOS_HOST_DEVICE SloshRegime regime(
    const Field axial_acceleration,
    const Field lateral_acceleration) const
  {
    // The comparisons are written so that a value that is not a number fails.
    if (surface.location == SurfaceLocation::Empty
      || surface.location == SurfaceLocation::Full
      || !(liquid_mass > static_cast<Field>(0)))
    {
      return SloshRegime::NoFreeSurface;
    }
    if (bulkhead_near_surface)
    {
      return SloshRegime::BulkheadNearSurface;
    }
    if (!(axial_acceleration > static_cast<Field>(0))
      || !std::isfinite(axial_acceleration))
    {
      return SloshRegime::Unsettled;
    }
    if (!(axial_acceleration >= minimum_axial_acceleration))
    {
      return SloshRegime::CapillaryInfluenced;
    }
    const Field limit {
      static_cast<Field>(surface_tilt_limit) * axial_acceleration};
    if (!(std::abs(lateral_acceleration) <= limit))
    {
      return SloshRegime::LargeSurfaceTilt;
    }
    return SloshRegime::Linear;
  }

  /// Damping by viscosity at a positive axial acceleration in m/s^2, mode by
  /// mode. At zero or below the ratio is infinite or not a number. Only the
  /// first mode has been measured; for the others the value is laminar theory
  /// and is reported as untested. In a 9 m tank of liquid oxygen at 1 g the
  /// first is an extrapolation too, by a factor of five in the viscous group.
  COSMOS_HOST_DEVICE void viscous_damping(
    const Field axial_acceleration,
    DampingEstimate<Field> (&estimates)[Modes]) const
  {
    const Field group {
      viscous_group_coefficient / fourth_root(axial_acceleration)};
    const bool tested {
      group >= static_cast<Field>(tested_viscous_group_minimum)
      && group <= static_cast<Field>(tested_viscous_group_maximum)};
    for (int n {0}; n < Modes; ++n)
    {
      estimates[n].damping_ratio = modes[n].viscous_damping_factor * group;
      estimates[n].within_tested_range = n == 0 && tested;
    }
  }

  /// The springs at the acceleration of the moment. Arguments as in regime().
  /// `values` is filled only if the result is SloshRegime::Linear; any other
  /// result is the reason why there is no spring, and `values` stays as it was.
  ///
  /// In a flexible body the spring of mode n acts on the displacement of the
  /// slosh mass relative to the tank, in both lateral directions.
  [[nodiscard]] COSMOS_HOST_DEVICE SloshRegime springs(
    const Field axial_acceleration,
    const Field lateral_acceleration,
    SloshSpring<Field> (&values)[Modes]) const
  {
    const SloshRegime found {regime(axial_acceleration, lateral_acceleration)};
    if (found != SloshRegime::Linear)
    {
      return found;
    }
    DampingEstimate<Field> viscous[Modes];
    viscous_damping(axial_acceleration, viscous);
    for (int n {0}; n < Modes; ++n)
    {
      const SloshMode<Field>& mode {modes[n]};
      const Field frequency_squared {
        mode.frequency_squared_per_acceleration * axial_acceleration};
      const Field natural_frequency {std::sqrt(frequency_squared)};
      const Field damping_ratio {
        viscous[n].damping_ratio + mode.baffle_damping_ratio};
      values[n].natural_frequency = natural_frequency;
      values[n].damping_ratio = damping_ratio;
      values[n].stiffness = mode.mass * frequency_squared;
      values[n].damping =
        static_cast<Field>(2) * damping_ratio * mode.mass * natural_frequency;
    }
    return SloshRegime::Linear;
  }

  /// Damping of the first mode by the rings of a tank at a wave height in
  /// metres, for `modes[0].baffle_damping_ratio`. The damping is nonlinear, so
  /// the wave height is an input: choose the largest one the design allows, at
  /// most a fifth of the radius (Dodge, p. 33).
  ///
  /// Contributions are added, which is common practice and not rigorously
  /// verified (NASA SP-8009, section 4.5). Rings that the wave can uncover and
  /// surfaces in a dome give nothing. The estimate counts as tested if every
  /// ring is inside the tested range.
  COSMOS_HOST_DEVICE DampingEstimate<Field> ring_baffle_damping(
    const RingBaffle<Field>* const rings,
    const int ring_count,
    const Field wave_height) const
  {
    DampingEstimate<Field> total {static_cast<Field>(0), true};
    for (int i {0}; i < ring_count; ++i)
    {
      if (surface.location != SurfaceLocation::Barrel)
      {
        total.within_tested_range = false;
        break;
      }
      const DampingEstimate<Field> one {ring_damping(
        surface.radius,
        equivalent_depth,
        surface.station - rings[i].station,
        rings[i].width,
        wave_height)};
      total.damping_ratio += one.damping_ratio;
      total.within_tested_range =
        total.within_tested_range && one.within_tested_range;
    }
    return total;
  }

  /// Stations at which two particles of half the fixed mass each have its
  /// centre and its transverse inertia, m, eq. (41), the lower one first. They
  /// have no roll inertia, as inviscid liquid in a smooth tank. They may lie
  /// outside the tank.
  COSMOS_HOST_DEVICE void rigid_mass_particle_stations(
    Field (&stations)[2]) const
  {
    stations[0] = rigid_mass_station;
    stations[1] = rigid_mass_station;
    if (rigid_mass > static_cast<Field>(0))
    {
      const Field distance {std::sqrt(rigid_mass_inertia / rigid_mass)};
      stations[0] = rigid_mass_station - distance;
      stations[1] = rigid_mass_station + distance;
    }
  }
};

static_assert(std::is_trivially_copyable_v<TankGeometry<double>>);
static_assert(std::is_trivially_copyable_v<LiquidState<double>>);
static_assert(std::is_trivially_copyable_v<RingBaffle<double>>);
static_assert(std::is_trivially_copyable_v<SloshSpring<double>>);
static_assert(
  std::is_trivially_copyable_v<LateralSlosh<double, lateral_mode_count>>);
static_assert(
  std::is_trivially_copyable_v<LateralSlosh<float, lateral_mode_count>>);
static_assert(std::is_aggregate_v<LateralSlosh<double, lateral_mode_count>>);

} // namespace PropellantSlosh
} // namespace Dynamics

#endif // DYNAMICS_PROPELLANT_SLOSH_LATERAL_SLOSH_H
