//------------------------------------------------------------------------------
/// \file HydrostaticLayers.h
/// \brief Pressure of a static perfect gas whose molecular-scale temperature is
///   piecewise linear in geopotential altitude, in closed form for any planet.
///
/// Derivation: documents/derivations/PlanetaryAtmospheres.md, section 4.
/// The theorem: dp/dH = -kappa p / T_M with kappa = g0 M0 / R. Gravity and
/// composition have left the equation, so Earth and Mars differ in constants
/// only. U.S. Standard Atmosphere 1976, Eqs. (18), (19), (33a) and (33b).
///
/// Do not compile with -ffast-math: logarithm_quotient needs (1 + x) - 1 as
/// written.
///
/// Rust twin: cosmos_atmosphere::hydrostatic_layers.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_HYDROSTATIC_LAYERS_H
#define ATMOSPHERE_HYDROSTATIC_LAYERS_H

#include "Atmosphere/Gas.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace Atmosphere
{

inline constexpr int maximum_layers {16};

/// A layer starts at its base and ends at the base of the next one.
template <std::floating_point Field = double>
struct Layer
{
  Field base_altitude;  // geopotential, m
  Field lapse_rate;     // dT_M/dH, K/m, positive where it warms upward
};

template <std::floating_point Field = double>
struct TemperaturePoint
{
  Field altitude;     // geopotential, m
  Field temperature;  // molecular-scale, K
};

template <std::floating_point Field = double>
struct HydrostaticState
{
  Field molecular_scale_temperature;  // T_M = T M0 / M, K
  Field pressure;                     // Pa
};

/// H = r0 z / (r0 + z), so that g0 dH = g(z) dz for g = g0 (r0 / (r0 + z))^2.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field geopotential_altitude(
  const Field effective_radius,
  const Field altitude)
{
  return effective_radius * altitude / (effective_radius + altitude);
}

/// z = r0 H / (r0 - H).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field geometric_altitude(
  const Field effective_radius,
  const Field geopotential_altitude)
{
  return effective_radius * geopotential_altitude /
    (effective_radius - geopotential_altitude);
}

/// Q(x) = ln(1 + x) / x, with Q(0) = 1, to about one epsilon for every x > -1.
///
/// u = 1 + x is rounded, but u - 1 is then exact near 0, so this is Q at a
/// neighbour of x. Q hardly changes between the two: |u Q'(u) / Q| < 1.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field logarithm_quotient(const Field x)
{
  const Field one {static_cast<Field>(1)};
  const Field u {one + x};
  if (u == one)
  {
    return one;
  }
  return std::log(u) / (u - one);
}

template <std::floating_point Field = double>
struct HydrostaticLayers
{
  PerfectGas<Field> gas_;
  Field effective_radius_;           // r0, m
  Field gravity_over_gas_constant_;  // kappa = g0 M0 / R, K/m
  int layer_count_;
  Field base_altitudes_[maximum_layers];     // geopotential, m
  Field lapse_rates_[maximum_layers];        // K/m
  Field base_temperatures_[maximum_layers];  // molecular-scale, K
  Field base_pressures_[maximum_layers];     // Pa

  /// The layers as a standard states them: bases and lapse rates, with the
  /// temperature and the pressure at the first base.
  ///
  /// \throws std::invalid_argument if a value is out of range, if there are no
  ///   layers or more than maximum_layers, if the bases do not increase, or if
  ///   a base would not have a positive temperature.
  static HydrostaticLayers create(
    const PerfectGas<Field>& gas,
    const Field standard_gravity,
    const Field effective_radius,
    const std::span<const Layer<Field>> layers,
    const Field base_temperature,
    const Field base_pressure)
  {
    require_positive(standard_gravity, "standard gravity not positive");
    require_positive(effective_radius, "effective radius not positive");
    require_positive(base_temperature, "base temperature not positive");
    require_positive(base_pressure, "base pressure not positive");
    if (layers.empty() ||
      layers.size() > static_cast<std::size_t>(maximum_layers))
    {
      throw std::invalid_argument("number of layers not in [1, 16]");
    }
    HydrostaticLayers result {};
    result.gas_ = gas;
    result.effective_radius_ = effective_radius;
    result.gravity_over_gas_constant_ =
      standard_gravity * gas.molar_mass() / gas.molar_gas_constant();
    for (const Layer<Field>& layer : layers)
    {
      if (!std::isfinite(layer.base_altitude))
      {
        throw std::invalid_argument("layer base not finite");
      }
      if (!std::isfinite(layer.lapse_rate))
      {
        throw std::invalid_argument("lapse rate not finite");
      }
      HydrostaticState<Field> base {base_temperature, base_pressure};
      const int i {result.layer_count_};
      if (i > 0)
      {
        if (!(layer.base_altitude > result.base_altitudes_[i - 1]))
        {
          throw std::invalid_argument("layer bases do not increase");
        }
        // Pressure and temperature are continuous across a base.
        base = result.state(layer.base_altitude);
        require_positive(
          base.molecular_scale_temperature,
          "temperature at a layer base not positive");
      }
      result.base_altitudes_[i] = layer.base_altitude;
      result.lapse_rates_[i] = layer.lapse_rate;
      result.base_temperatures_[i] = base.molecular_scale_temperature;
      result.base_pressures_[i] = base.pressure;
      ++result.layer_count_;
    }
    return result;
  }

  /// The layers of a sounding: straight lines between the points, and the last
  /// temperature held above the last point.
  ///
  /// \throws std::invalid_argument as create does.
  static HydrostaticLayers through_temperatures(
    const PerfectGas<Field>& gas,
    const Field standard_gravity,
    const Field effective_radius,
    const std::span<const TemperaturePoint<Field>> points,
    const Field base_pressure)
  {
    if (points.empty() ||
      points.size() > static_cast<std::size_t>(maximum_layers))
    {
      throw std::invalid_argument("number of points not in [1, 16]");
    }
    // Every point is checked before a slope is formed from it, so that the
    // message names the temperature and not the layer it spoils.
    for (const TemperaturePoint<Field>& point : points)
    {
      require_positive(
        point.temperature,
        "temperature of a point not positive");
    }
    Layer<Field> layers[maximum_layers] {};
    for (std::size_t i {0}; i < points.size(); ++i)
    {
      layers[i].base_altitude = points[i].altitude;
      if (i + 1 < points.size())
      {
        const Field thickness {points[i + 1].altitude - points[i].altitude};
        if (!(thickness > static_cast<Field>(0)))
        {
          throw std::invalid_argument("layer bases do not increase");
        }
        layers[i].lapse_rate =
          (points[i + 1].temperature - points[i].temperature) / thickness;
      }
    }
    return create(
      gas,
      standard_gravity,
      effective_radius,
      std::span<const Layer<Field>> {layers, points.size()},
      points[0].temperature,
      base_pressure);
  }

  /// The same column rescaled to a pressure that is known at an altitude. The
  /// balance is linear and homogeneous in p, so a multiple of a solution is a
  /// solution.
  HydrostaticLayers with_pressure_at(
    const Field geopotential_altitude,
    const Field known_pressure) const
  {
    require_positive(known_pressure, "known pressure not positive");
    const Field factor {
      known_pressure / state(geopotential_altitude).pressure};
    require_positive(factor, "the layers have no pressure at this altitude");
    return scaled(factor);
  }

  /// Every pressure times one factor. The factor is not checked.
  COSMOS_HOST_DEVICE HydrostaticLayers scaled(const Field factor) const
  {
    HydrostaticLayers result {*this};
    for (int i {0}; i < layer_count_; ++i)
    {
      result.base_pressures_[i] = base_pressures_[i] * factor;
    }
    return result;
  }

  COSMOS_HOST_DEVICE const PerfectGas<Field>& gas() const
  {
    return gas_;
  }

  COSMOS_HOST_DEVICE Field effective_radius() const
  {
    return effective_radius_;
  }

  /// p = p_b exp(-(kappa D / T_b) Q(L D / T_b)) with D = H - H_b, for every
  /// lapse rate L, zero included.
  ///
  /// The first layer extends downward without limit and the last one upward.
  /// Where an extended layer is colder than absolute zero its temperature is
  /// negative and its pressure not a number.
  COSMOS_HOST_DEVICE HydrostaticState<Field> state(
    const Field geopotential_altitude) const
  {
    // The last layer whose base is not above the altitude, or the first.
    int layer {0};
    int above {layer_count_};
    while (above - layer > 1)
    {
      const int middle {layer + (above - layer) / 2};
      if (base_altitudes_[middle] <= geopotential_altitude)
      {
        layer = middle;
      }
      else
      {
        above = middle;
      }
    }
    const Field height {geopotential_altitude - base_altitudes_[layer]};
    const Field base_temperature {base_temperatures_[layer]};
    const Field temperature_rise {lapse_rates_[layer] * height};
    const Field exponent {
      -(gravity_over_gas_constant_ * height / base_temperature) *
        logarithm_quotient(temperature_rise / base_temperature)};
    return HydrostaticState<Field> {
      base_temperature + temperature_rise,
      base_pressures_[layer] * std::exp(exponent)};
  }

  private:

    static void require_positive(const Field value, const char* const message)
    {
      if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
      {
        throw std::invalid_argument(message);
      }
    }
};

} // namespace Atmosphere

#endif // ATMOSPHERE_HYDROSTATIC_LAYERS_H
