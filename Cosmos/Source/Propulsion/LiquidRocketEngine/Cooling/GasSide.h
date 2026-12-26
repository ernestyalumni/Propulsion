//------------------------------------------------------------------------------
/// \file GasSide.h
/// \brief What the burnt gas does to the wall at each station of a profile.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, sections 3 to 5,
/// 11 and 12.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::gas_side.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_SIDE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_SIDE_H

#include "Propulsion/LiquidRocketEngine/Cooling/AdiabaticWall.h"
#include "Propulsion/LiquidRocketEngine/Cooling/Bartz.h"
#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Cooling/FilmCooling.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasRadiation.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallProfile.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/FiniteContraction.h"
#include "Propulsion/SolidRocketMotor/CompressibleFlow.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// How far below the throat radius a point of the profile may lie, relative.
inline constexpr double THROAT_RADIUS_TOLERANCE {1.0e-9};

/// Heat from the gas, station by station of a WallProfile.
template <std::floating_point Field = double>
class GasSide
{
  public:

    virtual ~GasSide() = default;

    /// Stations this object knows.
    virtual std::size_t station_count() const = 0;

    /// h_g, W/(m^2 K), at a wall temperature in K.
    virtual Field coefficient(
      std::size_t station,
      Field wall_temperature) const = 0;

    /// T_aw, K, with the effect of a film if there is one.
    virtual Field adiabatic_wall_temperature(std::size_t station) const = 0;

    /// Heat flux from the gas into the wall by radiation, W/m^2.
    virtual Field radiative_heat_flux(std::size_t station) const = 0;

    /// Static, Pa.
    virtual Field static_pressure(std::size_t station) const = 0;

    /// Convection and radiation, W/m^2, at a wall temperature in K. It has to
    /// fall with the wall temperature.
    Field heat_flux(
      const std::size_t station,
      const Field wall_temperature) const
    {
      return coefficient(station, wall_temperature) *
        (adiabatic_wall_temperature(station) - wall_temperature) +
        radiative_heat_flux(station);
    }
};

/// The one-dimensional gas flow at one station.
template <std::floating_point Field = double>
struct GasStation
{
  Field mach_number; ///< subsonic before the throat, supersonic after it
  Field area_ratio; ///< area over throat area
  Field static_temperature; ///< K
  Field static_pressure; ///< Pa
  Field adiabatic_wall_temperature; ///< of the wall, or of the film on it, K
  Field radiative_heat_flux; ///< W/m^2
};

/// Bartz's correlation along a profile, with isentropic flow of constant
/// heat capacity ratio.
template <std::floating_point Field = double>
class BartzGasSide final : public GasSide<Field>
{
  public:

    /// No radiation and no film. The profile has its throat at zero with the
    /// throat radius of the correlation; it may start or end anywhere.
    BartzGasSide(
      const WallProfile<Field>& profile,
      const BartzCorrelation<Field>& correlation
      ):
      correlation_{correlation},
      stations_{}
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field tolerance {static_cast<Field>(THROAT_RADIUS_TOLERANCE)};
      const NozzleGas<Field>& gas {correlation.gas()};
      const Field gamma {gas.heat_capacity_ratio};
      const Field recovery {recovery_factor(gas.prandtl_number)};
      stations_.reserve(profile.size());
      for (std::size_t i {0}; i < profile.size(); ++i)
      {
        const Field position {profile.axial_positions()[i]};
        const Field radius {profile.radii()[i]};
        const Field relative_radius {radius / correlation.throat_radius()};
        const bool is_throat {position == zero};
        if (relative_radius < one - tolerance ||
          (is_throat && relative_radius > one + tolerance))
        {
          throw typename CoolingError<Field>::InvalidInput {
            "wall radius against the throat radius", radius};
        }
        const Field area_ratio {is_throat ?
          one :
          std::max(relative_radius * relative_radius, one)};
        const Field mach_number {position <= zero ?
          ThrustChamber::subsonic_mach_at_area_ratio(area_ratio, gamma) :
          SolidRocketMotor::supersonic_exit_mach(area_ratio, gamma)};
        stations_.push_back({
          mach_number,
          area_ratio,
          gas.stagnation_temperature /
            temperature_ratio_to_stagnation(gamma, mach_number),
          gas.stagnation_pressure *
            SolidRocketMotor::static_to_stagnation_pressure_ratio(
              mach_number,
              gamma),
          Cooling::adiabatic_wall_temperature(
            gas.stagnation_temperature,
            gamma,
            mach_number,
            recovery),
          zero});
      }
    }

    /// The same with the radiation of steam and carbon dioxide, given by their
    /// mole fractions. ESTIMATE; see GasRadiation.h.
    BartzGasSide with_radiation(
      const WallProfile<Field>& profile,
      const Field steam_mole_fraction,
      const Field carbon_dioxide_mole_fraction) const
    {
      profile.check_count(stations_.size());
      fraction("steam mole fraction", steam_mole_fraction);
      fraction("carbon dioxide mole fraction", carbon_dioxide_mole_fraction);
      BartzGasSide result {*this};
      for (std::size_t i {0}; i < stations_.size(); ++i)
      {
        GasStation<Field>& station {result.stations_[i]};
        station.radiative_heat_flux = gas_radiative_heat_flux(
          station.static_temperature,
          steam_mole_fraction * station.static_pressure,
          carbon_dioxide_mole_fraction * station.static_pressure,
          profile.radii()[i]);
      }
      return result;
    }

    /// The same with a film on the wall from a slot at station `slot_station`
    /// onward: the adiabatic wall temperature moves toward that of the film.
    /// The heat that the film has taken up is counted with the coefficient of
    /// a wall at the temperature of the film, and with the local
    /// circumference. A second slot farther on takes the wall temperature
    /// under the first film as its own surroundings.
    BartzGasSide with_film(
      const WallProfile<Field>& profile,
      const FilmSlot<Field>& slot,
      const std::size_t slot_station) const
    {
      profile.check_count(stations_.size());
      slot.validated();
      const std::vector<Field>& radii {profile.radii()};
      const std::vector<Field>& arc_lengths {profile.arc_lengths()};
      if (slot_station >= radii.size())
      {
        throw typename CoolingError<Field>::StationCountMismatch {
          radii.size(), slot_station};
      }
      const auto conductance = [&](const std::size_t i)
      {
        return coefficient(i, slot.temperature) * radii[i] /
          radii[slot_station];
      };
      BartzGasSide result {*this};
      Field integral {static_cast<Field>(0)};
      Field before {conductance(slot_station)};
      for (std::size_t i {slot_station}; i < stations_.size(); ++i)
      {
        const Field here {conductance(i)};
        if (i > slot_station)
        {
          integral += (before + here) / static_cast<Field>(2) *
            (arc_lengths[i] - arc_lengths[i - 1]);
        }
        before = here;
        result.stations_[i].adiabatic_wall_temperature =
          slot.adiabatic_wall_temperature(
            stations_[i].adiabatic_wall_temperature,
            integral);
      }
      return result;
    }

    /// The gas flow, in the order of the profile.
    const std::vector<GasStation<Field>>& stations() const
    {
      return stations_;
    }

    std::size_t station_count() const override
    {
      return stations_.size();
    }

    Field coefficient(
      const std::size_t station,
      const Field wall_temperature) const override
    {
      const GasStation<Field>& flow {stations_[station]};
      return correlation_.coefficient(
        flow.mach_number,
        flow.area_ratio,
        wall_temperature);
    }

    Field adiabatic_wall_temperature(const std::size_t station) const override
    {
      return stations_[station].adiabatic_wall_temperature;
    }

    Field radiative_heat_flux(const std::size_t station) const override
    {
      return stations_[station].radiative_heat_flux;
    }

    Field static_pressure(const std::size_t station) const override
    {
      return stations_[station].static_pressure;
    }

  private:

    BartzCorrelation<Field> correlation_;
    std::vector<GasStation<Field>> stations_;
};

/// Coefficients from a measurement or from a calculation of the boundary layer,
/// which do not depend on the wall temperature.
template <std::floating_point Field = double>
struct PrescribedGasStation
{
  Field coefficient; ///< W/(m^2 K)
  Field adiabatic_wall_temperature; ///< K
  Field radiative_heat_flux; ///< W/m^2
  Field static_pressure; ///< Pa
};

/// One prescribed state of the gas side per station.
template <std::floating_point Field = double>
class PrescribedGasSide final : public GasSide<Field>
{
  public:

    /// In the order of the profile.
    explicit PrescribedGasSide(
      const std::vector<PrescribedGasStation<Field>>& stations
      ):
      stations_{stations}
    {
      for (const PrescribedGasStation<Field>& station : stations_)
      {
        positive("gas-side coefficient", station.coefficient);
        positive(
          "adiabatic wall temperature",
          station.adiabatic_wall_temperature);
        not_negative("radiative heat flux", station.radiative_heat_flux);
        positive("static pressure of the gas", station.static_pressure);
      }
    }

    std::size_t station_count() const override
    {
      return stations_.size();
    }

    Field coefficient(const std::size_t station, const Field) const override
    {
      return stations_[station].coefficient;
    }

    Field adiabatic_wall_temperature(const std::size_t station) const override
    {
      return stations_[station].adiabatic_wall_temperature;
    }

    Field radiative_heat_flux(const std::size_t station) const override
    {
      return stations_[station].radiative_heat_flux;
    }

    Field static_pressure(const std::size_t station) const override
    {
      return stations_[station].static_pressure;
    }

  private:

    std::vector<PrescribedGasStation<Field>> stations_;
};

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_SIDE_H
