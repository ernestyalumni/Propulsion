//------------------------------------------------------------------------------
/// \file WallStress.h
/// \brief Elastic stresses in a chamber wall: hoop stress of a shell, thermal
///   stress across a heated wall, and the wall that closes a coolant channel.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 8.
/// Hoop stress: Humble Eqs. 5.42-5.44 (pp. 227-229). Thermal stress: derived;
/// Sutton 9e Eq. 8-12 is four times too large. Clamped strip and thermal
/// bending: NASA CR-165585, Eqs. 19 and 25. Effective stress: NASA SP-8087,
/// p. 72.
/// Rust twin: cosmos_propulsion::liquid_engine::thrust_chamber::wall_stress.
///
/// Tension is positive.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_WALL_STRESS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_WALL_STRESS_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/MaterialStrength.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <algorithm>
#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

/// Hoop stress p r / t of a cylinder, averaged over the wall. Exact at any
/// thickness, by statics.
template <std::floating_point Field>
Field mean_hoop_stress(
  const Field pressure_difference,
  const Field inner_radius,
  const Field thickness)
{
  return pressure_difference * inner_radius / thickness;
}

/// Lame's hoop stress at the inner surface, the largest in the wall.
template <std::floating_point Field>
Field inner_surface_hoop_stress(
  const Field pressure_difference,
  const Field inner_radius,
  const Field thickness)
{
  const Field outer_radius {inner_radius + thickness};
  return pressure_difference *
    (outer_radius * outer_radius + inner_radius * inner_radius) /
    (thickness * (outer_radius + inner_radius));
}

/// Thickness in m at which the mean hoop stress is the allowable stress.
template <std::floating_point Field>
Field shell_thickness(
  const Field pressure_difference,
  const Field inner_radius,
  const Field allowable_stress)
{
  return pressure_difference * inner_radius / allowable_stress;
}

/// A linear elastic wall with constant properties.
template <std::floating_point Field = double>
class WallMaterial
{
  public:

    /// Pa, 1/K, dimensionless, W/(m K). Throws std::invalid_argument unless
    /// they are positive, not negative, in (-1, 1/2) and positive.
    WallMaterial(
      const Field elastic_modulus,
      const Field thermal_expansion_coefficient,
      const Field poisson_ratio,
      const Field thermal_conductivity
      ):
      elastic_modulus_{
        require_positive(elastic_modulus, "the elastic modulus")},
      thermal_expansion_coefficient_{thermal_expansion_coefficient},
      poisson_ratio_{poisson_ratio},
      thermal_conductivity_{
        require_positive(thermal_conductivity, "the thermal conductivity")}
    {
      require(
        thermal_expansion_coefficient >= static_cast<Field>(0) &&
          std::isfinite(thermal_expansion_coefficient),
        "the thermal expansion coefficient must be finite and not negative");
      require(
        poisson_ratio > static_cast<Field>(-1) &&
          poisson_ratio < static_cast<Field>(1) / static_cast<Field>(2),
        "Poisson's ratio must lie in (-1, 1/2)");
    }

    Field elastic_modulus() const
    {
      return elastic_modulus_;
    }

    Field thermal_expansion_coefficient() const
    {
      return thermal_expansion_coefficient_;
    }

    Field poisson_ratio() const
    {
      return poisson_ratio_;
    }

    Field thermal_conductivity() const
    {
      return thermal_conductivity_;
    }

    /// q t / k in K across a wall that conducts a heat flux in W/m^2.
    Field temperature_drop(const Field heat_flux, const Field thickness) const
    {
      return heat_flux * thickness / thermal_conductivity_;
    }

    /// E alpha delta_T / (2 (1 - nu)) in Pa: the stress at the two surfaces of
    /// a wall that may expand but not bend, compression on the hot side and
    /// tension on the cold side.
    Field thermal_bending_stress(const Field temperature_drop) const
    {
      return biaxial_stress(temperature_drop) / static_cast<Field>(2);
    }

    /// Uniform stress in Pa, compression where the wall is the hotter one, if a
    /// cold jacket keeps the wall from expanding by its mean temperature excess
    /// over the jacket in K.
    Field restrained_membrane_stress(const Field mean_temperature_excess) const
    {
      return -biaxial_stress(mean_temperature_excess);
    }

  private:

    /// Stress of a thermal strain that is prevented in both in-plane
    /// directions.
    Field biaxial_stress(const Field temperature_difference) const
    {
      return elastic_modulus_ * thermal_expansion_coefficient_ *
        temperature_difference / (static_cast<Field>(1) - poisson_ratio_);
    }

    Field elastic_modulus_;
    Field thermal_expansion_coefficient_;
    Field poisson_ratio_;
    Field thermal_conductivity_;
};

/// The stress at a point of the wall, in Pa. Shear acts in the plane of the
/// hoop and the normal direction.
template <std::floating_point Field = double>
struct WallStress
{
  Field hoop;
  Field axial;
  Field normal;
  Field shear;

  /// Von Mises' effective stress.
  Field effective() const
  {
    const Field first {hoop - axial};
    const Field second {axial - normal};
    const Field third {normal - hoop};
    return std::sqrt(
      (first * first + second * second + third * third) /
          static_cast<Field>(2) +
        static_cast<Field>(3) * shear * shear);
  }
};

/// Pressures in Pa and surface temperatures in K of the wall between hot gas
/// and coolant.
template <std::floating_point Field = double>
class ChannelWallLoad
{
  public:

    /// Throws std::invalid_argument unless all are positive.
    ChannelWallLoad(
      const Field coolant_pressure,
      const Field gas_pressure,
      const Field gas_side_temperature,
      const Field coolant_side_temperature
      ):
      coolant_pressure_{
        require_positive(coolant_pressure, "the coolant pressure")},
      gas_pressure_{require_positive(gas_pressure, "the gas pressure")},
      gas_side_temperature_{
        require_positive(gas_side_temperature, "the gas-side temperature")},
      coolant_side_temperature_{require_positive(
        coolant_side_temperature,
        "the coolant-side temperature")}
    {}

    Field coolant_pressure() const
    {
      return coolant_pressure_;
    }

    Field gas_pressure() const
    {
      return gas_pressure_;
    }

    Field gas_side_temperature() const
    {
      return gas_side_temperature_;
    }

    Field coolant_side_temperature() const
    {
      return coolant_side_temperature_;
    }

    /// Coolant pressure above gas pressure. It bends the wall toward the gas.
    Field net_pressure() const
    {
      return coolant_pressure_ - gas_pressure_;
    }

  private:

    Field coolant_pressure_;
    Field gas_pressure_;
    Field gas_side_temperature_;
    Field coolant_side_temperature_;
};

/// The stress at the five points where it can be worst.
template <std::floating_point Field = double>
struct ChannelWallStress
{
  WallStress<Field> rib_root_gas_side;
  WallStress<Field> rib_root_coolant_side;
  WallStress<Field> rib_root_middle;
  WallStress<Field> mid_channel_gas_side;
  WallStress<Field> mid_channel_coolant_side;
};

/// The wall between two ribs, as a strip in cylindrical bending.
///
/// It carries the pressure across the channel and the temperature gradient
/// through its thickness. The uniform stress that the rest of the chamber
/// imposes by stretching the wall or by keeping it from expanding is not in
/// here (section 8.3).
template <std::floating_point Field = double>
class ChannelWall
{
  public:

    /// Width between the ribs and thickness in m; rib restraint 1 for clamped
    /// edges and 0 for hinged ones. Throws std::invalid_argument unless they
    /// are positive, positive and in [0, 1].
    ChannelWall(
      const Field channel_width,
      const Field thickness,
      const Field rib_restraint
      ):
      channel_width_{
        require_positive(channel_width, "the width of a coolant channel")},
      thickness_{require_positive(thickness, "the thickness of the wall")},
      rib_restraint_{rib_restraint}
    {
      require(
        rib_restraint >= static_cast<Field>(0) &&
          rib_restraint <= static_cast<Field>(1),
        "the rib restraint must lie in [0, 1]");
    }

    Field channel_width() const
    {
      return channel_width_;
    }

    Field thickness() const
    {
      return thickness_;
    }

    Field rib_restraint() const
    {
      return rib_restraint_;
    }

    /// Bending stress in Pa at the rib: tension on the coolant side.
    Field rib_root_bending_stress(const Field net_pressure) const
    {
      return rib_restraint_ * net_pressure * slenderness() * slenderness() /
        static_cast<Field>(2);
    }

    /// Bending stress in Pa midway between the ribs: tension on the gas side.
    Field mid_channel_bending_stress(const Field net_pressure) const
    {
      return (static_cast<Field>(3) - static_cast<Field>(2) * rib_restraint_) *
        net_pressure * slenderness() * slenderness() / static_cast<Field>(4);
    }

    /// Shear stress in Pa at the rib, in the middle of the thickness.
    Field rib_root_shear_stress(const Field net_pressure) const
    {
      return static_cast<Field>(3) * net_pressure * slenderness() /
        static_cast<Field>(4);
    }

    ChannelWallStress<Field> stress(
      const WallMaterial<Field>& material,
      const ChannelWallLoad<Field>& load) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field net {load.net_pressure()};
      const Field root {rib_root_bending_stress(net)};
      const Field middle {mid_channel_bending_stress(net)};
      const Field thermal {material.thermal_bending_stress(
        load.gas_side_temperature() - load.coolant_side_temperature())};
      const Field nu {material.poisson_ratio()};
      const Field gas {-load.gas_pressure()};
      const Field coolant {-load.coolant_pressure()};
      return ChannelWallStress<Field> {
        WallStress<Field> {-root - thermal, -nu * root - thermal, gas, zero},
        WallStress<Field> {root + thermal, nu * root + thermal, coolant, zero},
        WallStress<Field> {
          zero,
          zero,
          (gas + coolant) / static_cast<Field>(2),
          rib_root_shear_stress(net)},
        WallStress<Field> {middle - thermal, nu * middle - thermal, gas, zero},
        WallStress<Field> {
          -middle + thermal,
          -nu * middle + thermal,
          coolant,
          zero}};
    }

    /// The least margin of safety over the five points, each at its own
    /// temperature. Throws std::invalid_argument if one of the temperatures is
    /// outside the strength data.
    Field minimum_margin(
      const WallMaterial<Field>& material,
      const ChannelWallLoad<Field>& load,
      const TemperatureDependentStrength<Field>& strength) const
    {
      const ChannelWallStress<Field> points {stress(material, load)};
      const Field hot {load.gas_side_temperature()};
      const Field cold {load.coolant_side_temperature()};
      return std::min({
        strength.margin(hot, points.rib_root_gas_side.effective()),
        strength.margin(cold, points.rib_root_coolant_side.effective()),
        strength.margin(
          (hot + cold) / static_cast<Field>(2),
          points.rib_root_middle.effective()),
        strength.margin(hot, points.mid_channel_gas_side.effective()),
        strength.margin(cold, points.mid_channel_coolant_side.effective())});
    }

  private:

    /// w / t
    Field slenderness() const
    {
      return channel_width_ / thickness_;
    }

    Field channel_width_;
    Field thickness_;
    Field rib_restraint_;
};

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_WALL_STRESS_H
