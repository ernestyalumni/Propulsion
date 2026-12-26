//------------------------------------------------------------------------------
/// \file Orifice.h
/// \brief Injector holes: flow, its inverse, jet velocity and stiffness, for a
///   liquid and for a gas, and the number and size of the holes.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 5.
/// Liquid: Sutton 9e Eqs. 8-1, 8-2, 8-5 (pp. 280-282); loss coefficient: Humble
/// Eqs. 5.45-5.47 (p. 232). Gas: the isentropic restriction of
/// SolidRocketMotor/CompressibleFlow.h.
/// Rust twin: cosmos_propulsion::liquid_engine::thrust_chamber::orifice.
///
/// Pressures in Pa absolute. The hole runs full at its outlet, so the jet has
/// the area of the hole.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_ORIFICE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_ORIFICE_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"
#include "Propulsion/SolidRocketMotor/CombustionProducts.h"
#include "Propulsion/SolidRocketMotor/CompressibleFlow.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <variant>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

using SolidRocketMotor::CombustionProducts;

/// More holes than this mean a diameter in the wrong unit. An estimate, three
/// decades above the 714 and 702 doublets of the F-1 (NASA SP-8089, Table I).
inline constexpr std::size_t maximum_orifice_count {1000000};

/// K = 1 / C_d^2 of delta_p = K rho v^2 / 2.
template <std::floating_point Field>
Field loss_coefficient(const Field discharge_coefficient)
{
  return static_cast<Field>(1) /
    (discharge_coefficient * discharge_coefficient);
}

/// C_d = 1 / sqrt(K).
template <std::floating_point Field>
Field discharge_coefficient_from_loss(const Field loss_coefficient)
{
  return static_cast<Field>(1) / std::sqrt(loss_coefficient);
}

/// s = delta_p / p_f, with the pressure drop from manifold to injector face.
template <std::floating_point Field>
Field stiffness_ratio(const Field pressure_drop, const Field face_pressure)
{
  return pressure_drop / face_pressure;
}

/// A propellant injected as a liquid of constant density.
template <std::floating_point Field = double>
class IncompressibleLiquid
{
  public:

    explicit IncompressibleLiquid(const Field density):
      density_{require_positive(density, "the density of a liquid")}
    {}

    /// kg/m^3
    Field density() const
    {
      return density_;
    }

  private:

    Field density_;
};

/// What flows through a hole: a liquid, or a perfect gas at rest in the
/// manifold at its stagnation temperature.
template <std::floating_point Field = double>
class InjectedFluid
{
  public:

    InjectedFluid(const IncompressibleLiquid<Field>& liquid):
      fluid_{liquid}
    {}

    InjectedFluid(const CombustionProducts<Field>& gas):
      fluid_{gas}
    {}

    bool is_gas() const
    {
      return std::holds_alternative<CombustionProducts<Field>>(fluid_);
    }

    /// Mass flux in kg/(m^2 s) through the area of the hole. Zero without a
    /// forward pressure difference; a NaN pressure gives a NaN.
    Field mass_flux(
      const Field discharge_coefficient,
      const Field manifold_pressure,
      const Field face_pressure) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field drop {manifold_pressure - face_pressure};
      if (!(drop > zero))
      {
        // std::max returns its first argument if that is a NaN.
        return std::max(drop, zero);
      }
      return std::visit(
        [&](const auto& fluid)
        {
          return forward_flux(
            fluid,
            discharge_coefficient,
            manifold_pressure,
            face_pressure);
        },
        fluid_);
    }

    /// The manifold pressure in Pa that drives `mass_flux` against the face
    /// pressure. The inverse of `mass_flux`, in closed form.
    Field manifold_pressure(
      const Field discharge_coefficient,
      const Field mass_flux,
      const Field face_pressure) const
    {
      return std::visit(
        [&](const auto& fluid)
        {
          return driving_pressure(
            fluid,
            discharge_coefficient,
            mass_flux,
            face_pressure);
        },
        fluid_);
    }

    /// Speed in m/s of the jet at the face pressure. Throws
    /// std::invalid_argument if a gas chokes the hole: its jet is still under
    /// pressure there and has no single speed.
    Field jet_velocity(
      const Field discharge_coefficient,
      const Field manifold_pressure,
      const Field face_pressure) const
    {
      const Field flux {
        mass_flux(discharge_coefficient, manifold_pressure, face_pressure)};
      return std::visit(
        [&](const auto& fluid)
        {
          return outlet_velocity(fluid, flux, manifold_pressure, face_pressure);
        },
        fluid_);
    }

    /// d ln(mass flow) / d ln(face pressure) at a fixed manifold pressure.
    Field flow_sensitivity(const Field stiffness_ratio) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const CombustionProducts<Field>* const gas {
        std::get_if<CombustionProducts<Field>>(&fluid_)};
      if (gas == nullptr)
      {
        return -one / (two * stiffness_ratio);
      }
      const Field gamma {gas->heat_capacity_ratio()};
      const Field y {std::pow(one + stiffness_ratio, (gamma - one) / gamma)};
      const Field choking {(gamma + one) / two};
      return y >= choking ?
        static_cast<Field>(0) :
        -(choking - y) / (gamma * (y - one));
    }

  private:

    static Field forward_flux(
      const IncompressibleLiquid<Field>& liquid,
      const Field discharge_coefficient,
      const Field manifold_pressure,
      const Field face_pressure)
    {
      return discharge_coefficient * std::sqrt(static_cast<Field>(2) *
        liquid.density() * (manifold_pressure - face_pressure));
    }

    static Field forward_flux(
      const CombustionProducts<Field>& gas,
      const Field discharge_coefficient,
      const Field manifold_pressure,
      const Field face_pressure)
    {
      return SolidRocketMotor::forward_restriction_mass_flow(
        gas,
        discharge_coefficient,
        manifold_pressure,
        gas.stagnation_temperature(),
        face_pressure);
    }

    static Field driving_pressure(
      const IncompressibleLiquid<Field>& liquid,
      const Field discharge_coefficient,
      const Field mass_flux,
      const Field face_pressure)
    {
      const Field ideal {mass_flux / discharge_coefficient};
      return face_pressure +
        ideal * ideal / (static_cast<Field>(2) * liquid.density());
    }

    static Field driving_pressure(
      const CombustionProducts<Field>& gas,
      const Field discharge_coefficient,
      const Field mass_flux,
      const Field face_pressure)
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field four {static_cast<Field>(4)};
      const Field gamma {gas.heat_capacity_ratio()};
      const Field ideal {mass_flux / discharge_coefficient};
      const Field specific_energy {
        gas.specific_gas_constant() * gas.stagnation_temperature()};
      const Field choked {
        ideal * std::sqrt(specific_energy) / gas.flow_function_value()};
      if (face_pressure <=
        choked * SolidRocketMotor::critical_pressure_ratio(gamma))
      {
        return choked;
      }
      const Field ratio {ideal / face_pressure};
      const Field b {
        (gamma - one) * specific_energy * ratio * ratio / (two * gamma)};
      const Field y {(one + std::sqrt(one + four * b)) / two};
      return face_pressure * std::pow(y, gamma / (gamma - one));
    }

    static Field outlet_velocity(
      const IncompressibleLiquid<Field>& liquid,
      const Field flux,
      const Field,
      const Field)
    {
      return flux / liquid.density();
    }

    static Field outlet_velocity(
      const CombustionProducts<Field>& gas,
      const Field flux,
      const Field manifold_pressure,
      const Field face_pressure)
    {
      const Field two {static_cast<Field>(2)};
      const Field gamma {gas.heat_capacity_ratio()};
      require(
        face_pressure > manifold_pressure *
          SolidRocketMotor::critical_pressure_ratio(gamma),
        "a choked gas orifice has no jet velocity at the face pressure");
      const Field flux_energy {flux *
        gas.specific_gas_constant() * gas.stagnation_temperature()};
      // 2 g^2 R^2 T / c_p = 2 (gamma - 1) / gamma g^2 R T
      const Field root {std::sqrt(face_pressure * face_pressure +
        two * (gamma - static_cast<Field>(1)) / gamma * flux * flux_energy)};
      return two * flux_energy / (face_pressure + root);
    }

    std::variant<IncompressibleLiquid<Field>, CombustionProducts<Field>> fluid_;
};

/// How the holes of one propellant are to look.
template <std::floating_point Field = double>
class OrificePattern
{
  public:

    /// Throws std::invalid_argument unless 0 < C_d <= 1, the diameter is
    /// positive and an element has from 1 to 10^6 holes.
    OrificePattern(
      const Field discharge_coefficient,
      const Field target_diameter,
      const std::size_t orifices_per_element
      ):
      discharge_coefficient_{discharge_coefficient},
      target_diameter_{
        require_positive(target_diameter, "the diameter of an orifice")},
      orifices_per_element_{orifices_per_element}
    {
      require(
        discharge_coefficient > static_cast<Field>(0) &&
          discharge_coefficient <= static_cast<Field>(1),
        "a discharge coefficient must lie in (0, 1]");
      require(
        orifices_per_element >= 1 &&
          orifices_per_element <= maximum_orifice_count,
        "the orifices of an injector element must number 1 to 1000000");
    }

    Field discharge_coefficient() const
    {
      return discharge_coefficient_;
    }

    /// m
    Field target_diameter() const
    {
      return target_diameter_;
    }

    std::size_t orifices_per_element() const
    {
      return orifices_per_element_;
    }

  private:

    Field discharge_coefficient_;
    Field target_diameter_;
    std::size_t orifices_per_element_;
};

/// Equal round holes in parallel.
template <std::floating_point Field = double>
class OrificeGroup
{
  public:

    /// Throws std::invalid_argument unless the count lies in [1, 10^6], the
    /// diameter is positive and 0 < C_d <= 1.
    OrificeGroup(
      const std::size_t count,
      const Field diameter,
      const Field discharge_coefficient
      ):
      count_{count},
      diameter_{require_positive(diameter, "the diameter of an orifice")},
      discharge_coefficient_{discharge_coefficient}
    {
      require(
        count >= 1 && count <= maximum_orifice_count,
        "the number of orifices must lie in [1, 1000000]");
      require(
        discharge_coefficient > static_cast<Field>(0) &&
          discharge_coefficient <= static_cast<Field>(1),
        "a discharge coefficient must lie in (0, 1]");
    }

    /// Whole elements with holes near the target diameter whose total area is
    /// `total_area` in m^2 (section 5.4). Throws std::invalid_argument if one
    /// element is already more than twice too big, or beyond 10^6 holes.
    static OrificeGroup for_area(
      const Field total_area,
      const OrificePattern<Field>& pattern)
    {
      require_positive(total_area, "the area of the orifices");
      const Field four {static_cast<Field>(4)};
      const Field pi {std::numbers::pi_v<Field>};
      const Field per_element {
        static_cast<Field>(pattern.orifices_per_element())};
      const Field diameter {pattern.target_diameter()};
      const Field elements {std::floor(
        total_area / (per_element * pi * diameter * diameter / four) +
          static_cast<Field>(1) / static_cast<Field>(2))};
      require(
        elements >= static_cast<Field>(1),
        "one element of the wanted size passes more than twice the flow");
      // Compared as a Field: a count that does not fit a std::size_t must not
      // be converted to one.
      require(
        elements * per_element <= static_cast<Field>(maximum_orifice_count),
        "more than 1000000 orifices: is the diameter in m?");
      const std::size_t count {
        static_cast<std::size_t>(elements) * pattern.orifices_per_element()};
      return OrificeGroup{
        count,
        std::sqrt(four * total_area / (pi * static_cast<Field>(count))),
        pattern.discharge_coefficient()};
    }

    std::size_t count() const
    {
      return count_;
    }

    /// m
    Field diameter() const
    {
      return diameter_;
    }

    Field discharge_coefficient() const
    {
      return discharge_coefficient_;
    }

    /// m^2
    Field total_area() const
    {
      return static_cast<Field>(count_) * std::numbers::pi_v<Field> *
        diameter_ * diameter_ / static_cast<Field>(4);
    }

    /// kg/s
    Field mass_flow(
      const InjectedFluid<Field>& fluid,
      const Field manifold_pressure,
      const Field face_pressure) const
    {
      return total_area() * fluid.mass_flux(
        discharge_coefficient_,
        manifold_pressure,
        face_pressure);
    }

    /// Pa
    Field manifold_pressure(
      const InjectedFluid<Field>& fluid,
      const Field mass_flow,
      const Field face_pressure) const
    {
      return fluid.manifold_pressure(
        discharge_coefficient_,
        mass_flow / total_area(),
        face_pressure);
    }

  private:

    std::size_t count_;
    Field diameter_;
    Field discharge_coefficient_;
};

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_ORIFICE_H
