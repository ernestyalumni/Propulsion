//------------------------------------------------------------------------------
/// \file PlanetaryAtmosphere.h
/// \brief One atmosphere type for every planet: hydrostatic layers below a
///   joint altitude, and above it a table with exponential density between its
///   nodes and an exponential tail.
///
/// Derivation: documents/derivations/PlanetaryAtmospheres.md, section 5.
/// Section 10 there lists what another planet has to supply.
///
/// Altitudes here are geometric, above a level surface of the planet
/// (Planet::with_level_flattening for Mars), and node temperatures are kinetic.
/// Layer bases are geopotential and their temperatures molecular-scale.
///
/// Rust twin: cosmos_atmosphere::planetary_atmosphere.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_PLANETARY_ATMOSPHERE_H
#define ATMOSPHERE_PLANETARY_ATMOSPHERE_H

#include "Atmosphere/Gas.h"
#include "Atmosphere/HydrostaticLayers.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace Atmosphere
{

inline constexpr int maximum_molar_mass_points {16};
/// The joint is the first node, so a table supplies at most 47 others.
inline constexpr int maximum_upper_nodes {48};

/// The molar mass below the joint, where it has begun to fall.
template <std::floating_point Field = double>
struct MolarMassPoint
{
  Field altitude;    // geometric, m
  Field molar_mass;  // kg/mol
};

template <std::floating_point Field = double>
struct UpperAtmosphereNode
{
  Field altitude;     // geometric, m
  Field temperature;  // kinetic, K
  Field molar_mass;   // kg/mol
  Field density;      // kg/m^3
};

template <std::floating_point Field = double>
struct AtmosphereState
{
  Field temperature;          // kinetic, K
  Field pressure;             // Pa
  Field density;              // kg/m^3
  Field molar_mass;           // kg/mol
  Field heat_capacity_ratio;
  Field speed_of_sound;       // m/s
  Field dynamic_viscosity;    // Pa s
  Field mean_free_path;       // m
};

template <std::floating_point Field = double>
struct PlanetaryAtmosphere
{
  HydrostaticLayers<Field> layers_;
  int molar_mass_point_count_;
  MolarMassPoint<Field> molar_mass_points_[maximum_molar_mass_points];
  int node_count_;
  // Node 0 is the state of the layers at the joint.
  UpperAtmosphereNode<Field> nodes_[maximum_upper_nodes];
  // k_i = ln(rho_i / rho_{i+1}) / (z_{i+1} - z_i), 1/m. The last one continues
  // the interval below it.
  Field density_decay_rates_[maximum_upper_nodes];

  /// \param molar_mass_points (altitude, M) below the joint; linear between
  ///   points, constant outside them, and M0 everywhere if there are none.
  /// \param joint_altitude geometric, m: the layers answer below it, the nodes
  ///   from it upward. T, M, p and rho are continuous there by construction.
  /// \param upper_nodes above the joint. Above the last one the temperature and
  ///   the molar mass are held and the density keeps its last scale height,
  ///   which is an extrapolation and not data.
  ///
  /// \throws std::invalid_argument for 0 or more than 47 nodes, more than 16
  ///   points of molar mass, altitudes that do not increase from the joint, a
  ///   temperature or a molar mass out of range, a density that is not below
  ///   the one beneath it, or a joint where the layers have no air.
  static PlanetaryAtmosphere create(
    const HydrostaticLayers<Field>& layers,
    const std::span<const MolarMassPoint<Field>> molar_mass_points,
    const Field joint_altitude,
    const std::span<const UpperAtmosphereNode<Field>> upper_nodes)
  {
    if (molar_mass_points.size() >
      static_cast<std::size_t>(maximum_molar_mass_points))
    {
      throw std::invalid_argument("more than 16 points of molar mass");
    }
    if (upper_nodes.empty() ||
      upper_nodes.size() >= static_cast<std::size_t>(maximum_upper_nodes))
    {
      throw std::invalid_argument("number of upper nodes not in [1, 47]");
    }
    PlanetaryAtmosphere result {};
    result.layers_ = layers;
    for (const MolarMassPoint<Field>& point : molar_mass_points)
    {
      const int i {result.molar_mass_point_count_};
      if (!std::isfinite(point.altitude) || (i > 0 &&
        !(point.altitude > result.molar_mass_points_[i - 1].altitude)))
      {
        throw std::invalid_argument("molar mass altitudes do not increase");
      }
      if (!is_molar_mass(point.molar_mass))
      {
        throw std::invalid_argument("molar mass not in (0, 1) kg/mol");
      }
      result.molar_mass_points_[i] = point;
      ++result.molar_mass_point_count_;
    }

    const AtmosphereState<Field> joint {result.lower_state(joint_altitude)};
    if (!is_positive(joint.temperature) || !is_positive(joint.density))
    {
      throw std::invalid_argument("the layers have no air at the joint");
    }
    result.nodes_[0] = UpperAtmosphereNode<Field> {
      joint_altitude,
      joint.temperature,
      joint.molar_mass,
      joint.density};
    result.node_count_ = 1;
    for (const UpperAtmosphereNode<Field>& node : upper_nodes)
    {
      const int i {result.node_count_};
      const UpperAtmosphereNode<Field>& below {result.nodes_[i - 1]};
      if (!(node.altitude > below.altitude) || !std::isfinite(node.altitude))
      {
        throw std::invalid_argument("node altitudes do not increase");
      }
      if (!is_positive(node.temperature))
      {
        throw std::invalid_argument("node temperature not positive");
      }
      if (!is_molar_mass(node.molar_mass))
      {
        throw std::invalid_argument("node molar mass not in (0, 1) kg/mol");
      }
      if (!is_positive(node.density) || !(node.density < below.density))
      {
        throw std::invalid_argument("node density does not fall");
      }
      result.nodes_[i] = node;
      result.density_decay_rates_[i - 1] =
        std::log(below.density / node.density) /
          (node.altitude - below.altitude);
      ++result.node_count_;
    }
    const int last {result.node_count_ - 1};
    result.density_decay_rates_[last] = result.density_decay_rates_[last - 1];
    return result;
  }

  /// The same atmosphere with p and rho times one factor at every altitude,
  /// which leaves it in hydrostatic balance with the same temperature. Zero is
  /// a vacuum.
  ///
  /// \throws std::invalid_argument for a factor that is negative or not finite.
  PlanetaryAtmosphere with_density_multiplier(const Field factor) const
  {
    if (!(factor >= static_cast<Field>(0)) || !std::isfinite(factor))
    {
      throw std::invalid_argument("density multiplier negative");
    }
    PlanetaryAtmosphere result {*this};
    result.layers_ = layers_.scaled(factor);
    for (int i {0}; i < node_count_; ++i)
    {
      result.nodes_[i].density = nodes_[i].density * factor;
    }
    return result;
  }

  COSMOS_HOST_DEVICE const PerfectGas<Field>& gas() const
  {
    return layers_.gas();
  }

  /// Geometric, m.
  COSMOS_HOST_DEVICE Field joint_altitude() const
  {
    return nodes_[0].altitude;
  }

  /// Geometric, m. Above it the state is an extrapolation.
  COSMOS_HOST_DEVICE Field last_node_altitude() const
  {
    return nodes_[node_count_ - 1].altitude;
  }

  /// \param altitude geometric, above the level surface, m. One that is not a
  ///   number gives a state that is not.
  COSMOS_HOST_DEVICE AtmosphereState<Field> state_at_altitude(
    const Field altitude) const
  {
    if (altitude < joint_altitude())
    {
      return lower_state(altitude);
    }
    return upper_state(altitude);
  }

  /// Linear between the points, constant outside them.
  COSMOS_HOST_DEVICE Field molar_mass_below_joint(const Field altitude) const
  {
    if (molar_mass_point_count_ == 0)
    {
      return gas().molar_mass();
    }
    const int last {molar_mass_point_count_ - 1};
    if (altitude >= molar_mass_points_[last].altitude)
    {
      return molar_mass_points_[last].molar_mass;
    }
    for (int i {last}; i > 0; --i)
    {
      const MolarMassPoint<Field>& below {molar_mass_points_[i - 1]};
      const MolarMassPoint<Field>& above {molar_mass_points_[i]};
      if (altitude >= below.altitude)
      {
        return below.molar_mass + (above.molar_mass - below.molar_mass) *
          ((altitude - below.altitude) / (above.altitude - below.altitude));
      }
    }
    return molar_mass_points_[0].molar_mass;
  }

  /// The state the hydrostatic layers give. The local molar mass enters only
  /// through the kinetic temperature T = T_M M / M0: p and rho = p M0 / (R T_M)
  /// do not know it.
  COSMOS_HOST_DEVICE AtmosphereState<Field> lower_state(
    const Field altitude) const
  {
    const HydrostaticState<Field> hydrostatic {layers_.state(
      geopotential_altitude(layers_.effective_radius(), altitude))};
    const Field well_mixed {gas().molar_mass()};
    const Field molar_mass {molar_mass_below_joint(altitude)};
    const Field scale_temperature {hydrostatic.molecular_scale_temperature};
    return complete_state(
      scale_temperature * (molar_mass / well_mixed),
      hydrostatic.pressure,
      gas().density(scale_temperature, hydrostatic.pressure, well_mixed),
      molar_mass);
  }

  /// The state the table gives: T and M linear, rho exponential, p from the gas
  /// law.
  COSMOS_HOST_DEVICE AtmosphereState<Field> upper_state(
    const Field altitude) const
  {
    // The last node that is not above the altitude, or the first.
    int node {0};
    int above {node_count_};
    while (above - node > 1)
    {
      const int middle {node + (above - node) / 2};
      if (nodes_[middle].altitude <= altitude)
      {
        node = middle;
      }
      else
      {
        above = middle;
      }
    }
    const UpperAtmosphereNode<Field>& base {nodes_[node]};
    const Field height {altitude - base.altitude};
    Field temperature {base.temperature};
    Field molar_mass {base.molar_mass};
    if (above < node_count_)
    {
      const UpperAtmosphereNode<Field>& next {nodes_[above]};
      const Field fraction {height / (next.altitude - base.altitude)};
      temperature += (next.temperature - base.temperature) * fraction;
      molar_mass += (next.molar_mass - base.molar_mass) * fraction;
    }
    const Field density {
      base.density * std::exp(-density_decay_rates_[node] * height)};
    return complete_state(
      temperature,
      gas().pressure(temperature, density, molar_mass),
      density,
      molar_mass);
  }

  COSMOS_HOST_DEVICE AtmosphereState<Field> complete_state(
    const Field temperature,
    const Field pressure,
    const Field density,
    const Field molar_mass) const
  {
    return AtmosphereState<Field> {
      temperature,
      pressure,
      density,
      molar_mass,
      gas().heat_capacity_ratio(temperature),
      gas().speed_of_sound(temperature, molar_mass),
      gas().dynamic_viscosity(temperature),
      gas().mean_free_path(temperature, pressure)};
  }

  private:

    static bool is_positive(const Field value)
    {
      return value > static_cast<Field>(0) && std::isfinite(value);
    }
};

} // namespace Atmosphere

#endif // ATMOSPHERE_PLANETARY_ATMOSPHERE_H
