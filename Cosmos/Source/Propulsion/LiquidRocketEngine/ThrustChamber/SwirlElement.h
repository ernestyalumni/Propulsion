//------------------------------------------------------------------------------
/// \file SwirlElement.h
/// \brief An element that spins one liquid into a hollow film around a gas
///   core: its flow, film and spray cone.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 7.2:
/// a free vortex, Bernoulli, and the condition that the film is critical for
/// long centrifugal waves in the nozzle (Chen and Yang 2014, Eq. 31), which is
/// the principle of maximum flow (Vasques et al. 2010, Eqs. 9-13). The spray
/// angle follows from the axial momentum.
/// Rust twin: cosmos_propulsion::liquid_engine::thrust_chamber::swirl_element.
///
/// Inviscid. Friction weakens the vortex, so real elements pass 7 to 16 percent
/// more flow in a narrower cone.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_SWIRL_ELEMENT_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_SWIRL_ELEMENT_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Bisection.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Orifice.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

/// A_g = sqrt(2) (1 - phi) / phi^(3/2), with phi the part of the nozzle section
/// that the liquid fills.
template <std::floating_point Field>
Field geometric_characteristic(const Field filling_coefficient)
{
  return std::numbers::sqrt2_v<Field> *
    (static_cast<Field>(1) - filling_coefficient) /
    (filling_coefficient * std::sqrt(filling_coefficient));
}

/// mu = sqrt(phi^3 / (2 - phi)), on the area of the nozzle.
template <std::floating_point Field>
Field swirl_discharge_coefficient(const Field filling_coefficient)
{
  return filling_coefficient * std::sqrt(
    filling_coefficient / (static_cast<Field>(2) - filling_coefficient));
}

/// Half-angle in rad of the cone that the film approaches far from the lip,
/// from the axial momentum in the nozzle.
template <std::floating_point Field>
Field spray_half_angle(const Field filling_coefficient)
{
  const Field one {static_cast<Field>(1)};
  const Field phi {filling_coefficient};
  const Field core {one - phi};
  if (core <= static_cast<Field>(0))
  {
    // No core and no swirl: (1 - phi) ln(1 - phi) tends to 0.
    return static_cast<Field>(0);
  }
  // ln(1 - phi) with the rounding error of 1 - phi divided out again. The
  // bracket is phi^2 / 2 for a thin film and would lose all its digits.
  const Field logarithm {core < one ?
    std::log(core) * phi / (one - core) :
    -phi};
  const Field bracket {phi + core * logarithm};
  const Field cosine {
    std::sqrt(phi / (static_cast<Field>(2) - phi)) *
      (one + core * bracket / (phi * phi))};
  return std::acos(std::min(cosine, one));
}

/// The phi in (0, 1] that belongs to a geometric characteristic A_g >= 0. NaN
/// for anything else.
template <std::floating_point Field>
Field filling_coefficient(const Field geometric_characteristic)
{
  if (!(geometric_characteristic >= static_cast<Field>(0)))
  {
    return std::numeric_limits<Field>::quiet_NaN();
  }
  const Field one {static_cast<Field>(1)};
  return bisect(
    static_cast<Field>(0),
    one,
    [&](const Field phi)
    {
      // A_g(phi) falls, so phi is below the root where A_g(phi) is too large.
      return geometric_characteristic * phi * std::sqrt(phi) <
        std::numbers::sqrt2_v<Field> * (one - phi);
    });
}

/// The film in the nozzle and the spray behind it.
template <std::floating_point Field = double>
struct SwirlFlow
{
  Field mass_flow; ///< kg/s
  Field filling_coefficient; ///< filled part of the nozzle section
  Field discharge_coefficient; ///< on the nozzle section
  Field gas_core_radius; ///< m
  Field film_thickness; ///< m
  Field axial_velocity; ///< m/s, uniform over the film
  Field core_swirl_velocity; ///< m/s, around the axis at the gas core
  Field spray_half_angle; ///< rad
};

template <std::floating_point Field = double>
class SwirlElement
{
  public:

    /// Nozzle radius and swirl arm in m, total area of the tangential inlets in
    /// m^2. Throws std::invalid_argument unless all are positive.
    SwirlElement(
      const Field nozzle_radius,
      const Field swirl_arm,
      const Field inlet_area
      ):
      nozzle_radius_{
        require_positive(nozzle_radius, "the nozzle radius of an element")},
      swirl_arm_{require_positive(swirl_arm, "the swirl arm")},
      inlet_area_{require_positive(inlet_area, "the inlet area of an element")}
    {}

    Field nozzle_radius() const
    {
      return nozzle_radius_;
    }

    Field swirl_arm() const
    {
      return swirl_arm_;
    }

    Field inlet_area() const
    {
      return inlet_area_;
    }

    /// A_g = pi r_n R_in / A_in.
    Field geometric_characteristic() const
    {
      return std::numbers::pi_v<Field> * nozzle_radius_ * swirl_arm_ /
        inlet_area_;
    }

    /// The flow under a pressure drop in Pa from the manifold to the chamber.
    /// At rest for a drop that is not positive.
    SwirlFlow<Field> flow(
      const IncompressibleLiquid<Field>& liquid,
      const Field pressure_drop) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field phi {ThrustChamber::filling_coefficient(
        geometric_characteristic())};
      const Field discharge {swirl_discharge_coefficient(phi)};
      // In this order a NaN stays a NaN.
      const Field drop {std::max(pressure_drop, static_cast<Field>(0))};
      const Field speed {std::sqrt(two * drop / liquid.density())};
      const Field core {std::sqrt(one - phi)};
      return SwirlFlow<Field> {
        discharge * std::numbers::pi_v<Field> * nozzle_radius_ *
          nozzle_radius_ * liquid.density() * speed,
        phi,
        discharge,
        nozzle_radius_ * core,
        nozzle_radius_ * phi / (one + core),
        speed * std::sqrt(phi / (two - phi)),
        speed * std::sqrt(two * (one - phi) / (two - phi)),
        ThrustChamber::spray_half_angle(phi)};
    }

  private:

    Field nozzle_radius_;
    Field swirl_arm_;
    Field inlet_area_;
};

/// Nozzle radius in m of the element of a given proportion that passes a mass
/// flow in kg/s under a pressure drop in Pa.
template <std::floating_point Field>
Field swirl_nozzle_radius(
  const Field mass_flow,
  const IncompressibleLiquid<Field>& liquid,
  const Field pressure_drop,
  const Field geometric_characteristic)
{
  require_positive(mass_flow, "the mass flow of a swirl element");
  require_positive(pressure_drop, "the pressure drop of a swirl element");
  require_positive(geometric_characteristic, "the geometric characteristic");
  const Field discharge {
    swirl_discharge_coefficient(filling_coefficient(geometric_characteristic))};
  return std::sqrt(mass_flow / (std::numbers::pi_v<Field> * discharge *
    std::sqrt(static_cast<Field>(2) * liquid.density() * pressure_drop)));
}

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_SWIRL_ELEMENT_H
