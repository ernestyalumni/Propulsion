//------------------------------------------------------------------------------
/// \file CoolingJacket.h
/// \brief The march of a coolant through the channels of a thrust chamber.
///
/// Trapezoidal rule for the total enthalpy and the pressure of the coolant,
/// with the balance of the wall solved at each station. The heat load is the
/// same sum that raises the enthalpy, so energy is kept to rounding on any
/// mesh.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, sections 8 to 10.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::cooling_jacket.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_COOLING_JACKET_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_COOLING_JACKET_H

#include "Propulsion/LiquidRocketEngine/Cooling/ChannelFlow.h"
#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Cooling/Fin.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasSide.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallBalance.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallConduction.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallProfile.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Propellant.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/WallStress.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// Relative change of temperature and pressure at which a step is solved.
inline constexpr double STEP_TOLERANCE {1.0e-10};

/// The same in rounding errors, for types with fewer digits than double.
inline constexpr double STEP_TOLERANCE_IN_ROUNDING_ERRORS {256.0};

/// Repetitions of a step. Chosen: enough for a coolant at Mach 0.98, where each
/// removes 4 percent of the error.
inline constexpr int MAXIMUM_STEP_ITERATIONS {1000};

/// One rectangular channel and the wall under it at one station.
template <std::floating_point Field = double>
struct ChannelSection
{
  Field width; ///< a, along the circumference, m
  Field depth; ///< H, away from the gas, m
  Field liner_thickness; ///< t, between gas and coolant, m
  /// Factor on the coolant-side coefficient, for example curvature_factor in a
  /// bend; one for the correlation as it is.
  Field coolant_enhancement;
};

/// Coolant at the first section of the channels that it reaches.
template <std::floating_point Field = double>
struct CoolantSupply
{
  Field mass_flow; ///< of all channels together, kg/s
  Field temperature; ///< static, K
  Field pressure; ///< static, Pa
};

/// Of the coolant, seen from the gas.
enum class FlowDirection
{
  /// From the first station of the profile to the last, as the gas flows.
  CoFlow,
  /// From the last station to the first.
  Counterflow
};

/// Where the march stopped. The reason is nested: rethrow_nested throws it, a
/// CoolingError or a PropellantError. An input that is refused before the march
/// begins is thrown as it is.
class JacketError : public std::runtime_error, public std::nested_exception
{
  public:

    /// Inside a handler only: it takes the current exception along.
    JacketError(const std::size_t station, const std::string& reason):
      std::runtime_error{
        "station " + std::to_string(station) + ": " + reason},
      station_{station}
    {}

    /// In the order of the profile.
    std::size_t station() const
    {
      return station_;
    }

  private:

    std::size_t station_;
};

/// Everything at one station.
template <std::floating_point Field = double>
struct JacketStation
{
  Field axial_position; ///< from the throat along the axis, m
  Field radius; ///< of the gas-side wall, m
  /// Convection and radiation into the gas-side surface, W/m^2.
  Field heat_flux;
  Field gas_side_coefficient; ///< h_g, W/(m^2 K)
  Field adiabatic_wall_temperature; ///< T_aw, K
  Field gas_pressure; ///< static, Pa
  Field gas_side_wall_temperature; ///< T_wg, K
  /// T_wc at the floor of the channel, K.
  Field coolant_side_wall_temperature;
  ChannelFlow<Field> coolant; ///< bulk state of the coolant, with its flow
  /// h_c on the wetted surface, with roughness and enhancement, W/(m^2 K).
  Field coolant_side_coefficient;
  Field fin_efficiency; ///< eta of the ribs
  Field total_enthalpy; ///< h + u^2 / 2 of the coolant, J/kg
  /// Heat into the coolant per length of the wall, all channels, W/m.
  Field heat_per_length;
  /// Liquid coolant below its critical pressure touches a wall above its
  /// boiling point; the correlation does not hold there.
  bool wall_may_boil;

  /// u over the speed of sound.
  Field coolant_mach_number() const
  {
    return coolant.velocity() / coolant.bulk.speed_of_sound;
  }

  /// Pressures and temperatures on the liner for the stress calculation, or
  /// nothing if the numbers are not admitted there.
  std::optional<ThrustChamber::ChannelWallLoad<Field>> wall_load() const
  {
    try
    {
      return ThrustChamber::ChannelWallLoad<Field> {
        coolant.bulk.pressure,
        gas_pressure,
        gas_side_wall_temperature,
        coolant_side_wall_temperature};
    }
    catch (const std::invalid_argument&)
    {
      return std::nullopt;
    }
  }
};

/// What the march found.
template <std::floating_point Field = double>
struct JacketSolution
{
  /// In the order of the profile, whatever the direction of the coolant.
  std::vector<JacketStation<Field>> stations;
  FlowDirection direction; ///< of the coolant
  Field heat_load; ///< integral of the heat flux over the gas-side surface, W

  /// Where the coolant enters.
  const JacketStation<Field>& inlet() const
  {
    return direction == FlowDirection::CoFlow ?
      stations.front() : stations.back();
  }

  /// Where the coolant leaves.
  const JacketStation<Field>& outlet() const
  {
    return direction == FlowDirection::CoFlow ?
      stations.back() : stations.front();
  }

  /// Static pressure at the inlet less that at the outlet, Pa.
  Field pressure_drop() const
  {
    return inlet().coolant.bulk.pressure - outlet().coolant.bulk.pressure;
  }

  /// The station whose gas-side wall is the hottest.
  const JacketStation<Field>& hottest_station() const
  {
    return *std::max_element(
      stations.begin(),
      stations.end(),
      [](const JacketStation<Field>& a, const JacketStation<Field>& b)
      {
        return a.gas_side_wall_temperature < b.gas_side_wall_temperature;
      });
  }
};

/// Channels milled into the wall of a chamber, all alike and separated by ribs
/// of the material of the liner. The closeout behind them takes no heat.
template <std::floating_point Field = double>
class CoolingJacket
{
  public:

    /// One section for each point of the profile. `roughness` is the sand
    /// roughness of the channels in m, zero allowed. Throws InvalidInput if the
    /// channels leave no rib between them.
    CoolingJacket(
      const WallProfile<Field>& profile,
      const std::vector<ChannelSection<Field>>& sections,
      const std::size_t channel_count,
      const Field roughness,
      const WallConductivity<Field>& conductivity,
      const CoolantCorrelation<Field>& correlation
      ):
      profile_{profile},
      sections_{sections},
      channel_count_{
        positive("number of channels", static_cast<Field>(channel_count))},
      roughness_{not_negative("roughness", roughness)},
      conductivity_{conductivity},
      correlation_{correlation}
    {
      profile_.check_count(sections_.size());
      if (correlation_.form == CoolantCorrelation<Field>::Form::Prescribed)
      {
        positive(
          "coolant-side coefficient",
          correlation_.prescribed_coefficient);
      }
      for (std::size_t i {0}; i < sections_.size(); ++i)
      {
        positive("channel width", sections_[i].width);
        positive("channel depth", sections_[i].depth);
        positive("liner thickness", sections_[i].liner_thickness);
        positive("coolant enhancement", sections_[i].coolant_enhancement);
        positive("rib thickness", rib_thickness(i));
      }
    }

    /// The wall that is cooled.
    const WallProfile<Field>& profile() const
    {
      return profile_;
    }

    /// The channels, in the order of the profile.
    const std::vector<ChannelSection<Field>>& sections() const
    {
      return sections_;
    }

    /// What the circumference at the floor of the channels leaves for each
    /// rib, m.
    Field rib_thickness(const std::size_t station) const
    {
      const ChannelSection<Field>& section {sections_[station]};
      return static_cast<Field>(2) * std::numbers::pi_v<Field> *
        (profile_.radii()[station] + section.liner_thickness) /
        channel_count_ - section.width;
    }

    /// Marches the coolant from its inlet to its outlet. Throws JacketError.
    template <typename Fluid>
    requires Propellants::Propellant<Fluid, Field>
    JacketSolution<Field> solve(
      const GasSide<Field>& gas_side,
      const Fluid& coolant,
      const CoolantSupply<Field>& supply,
      const FlowDirection direction) const
    {
      const std::size_t count {profile_.size()};
      profile_.check_count(gas_side.station_count());
      positive("coolant mass flow", supply.mass_flow);
      const bool is_co_flow {direction == FlowDirection::CoFlow};
      const std::vector<Field>& arc_lengths {profile_.arc_lengths()};
      JacketSolution<Field> solution {{}, direction, static_cast<Field>(0)};
      solution.stations.reserve(count);
      for (std::size_t passed {0}; passed < count; ++passed)
      {
        const std::size_t i {is_co_flow ? passed : count - 1 - passed};
        try
        {
          if (passed == 0)
          {
            solution.stations.push_back(station(
              i,
              gas_side,
              coolant,
              supply.mass_flow,
              coolant.state(supply.temperature, supply.pressure)));
            continue;
          }
          const std::size_t last {is_co_flow ? i - 1 : i + 1};
          const auto [next, heat] = advance(
            i,
            std::abs(arc_lengths[i] - arc_lengths[last]),
            solution.stations.back(),
            gas_side,
            coolant,
            supply.mass_flow);
          solution.heat_load += heat;
          solution.stations.push_back(next);
        }
        catch (const std::exception& error)
        {
          throw JacketError {i, error.what()};
        }
      }
      if (!is_co_flow)
      {
        std::reverse(solution.stations.begin(), solution.stations.end());
      }
      return solution;
    }

  private:

    /// The station `i` that follows `before` in the direction of the coolant
    /// after `step` m of wall, Eqs. (10.1) to (10.3), and the heat in W that
    /// the coolant takes up between them.
    template <typename Fluid>
    std::pair<JacketStation<Field>, Field> advance(
      const std::size_t i,
      const Field step,
      const JacketStation<Field>& before,
      const GasSide<Field>& gas_side,
      const Fluid& coolant,
      const Field mass_flow) const
    {
      using Error = CoolingError<Field>;
      const Field half {static_cast<Field>(0.5)};
      const Field tolerance {std::max(
        static_cast<Field>(STEP_TOLERANCE),
        static_cast<Field>(STEP_TOLERANCE_IN_ROUNDING_ERRORS) *
          std::numeric_limits<Field>::epsilon())};
      const auto settled = [tolerance](const Field now, const Field old)
      {
        return std::abs(now - old) <= tolerance * now;
      };
      const ChannelFlow<Field>& start {before.coolant};
      Propellants::FluidState<Field> bulk {start.bulk};
      for (int iteration {0}; iteration < MAXIMUM_STEP_ITERATIONS; ++iteration)
      {
        JacketStation<Field> here {
          station(i, gas_side, coolant, mass_flow, bulk)};
        const ChannelFlow<Field>& flow {here.coolant};
        const Field heat {
          half * step * (before.heat_per_length + here.heat_per_length)};
        const Field total_enthalpy {before.total_enthalpy + heat / mass_flow};
        const Field acceleration {half * (start.mass_flux + flow.mass_flux) *
          (flow.velocity() - start.velocity())};
        const Field friction {half * step *
          (start.friction_gradient() + flow.friction_gradient())};
        const Field pressure {start.bulk.pressure - acceleration - friction};
        if (!(pressure > static_cast<Field>(0)))
        {
          throw typename Error::PressureExhausted {pressure};
        }
        const Field kinetic {half * flow.velocity() * flow.velocity()};
        const Propellants::FluidState<Field> next {
          coolant.state_at_enthalpy(total_enthalpy - kinetic, pressure)
            .single_phase()};
        if (settled(next.temperature, bulk.temperature) &&
          settled(next.pressure, bulk.pressure))
        {
          here.total_enthalpy = total_enthalpy;
          return {here, heat};
        }
        bulk = next;
      }
      throw typename Error::DidNotConverge {};
    }

    /// Everything at station `i` for a given bulk state.
    template <typename Fluid>
    JacketStation<Field> station(
      const std::size_t i,
      const GasSide<Field>& gas_side,
      const Fluid& coolant,
      const Field mass_flow,
      const Propellants::FluidState<Field>& bulk) const
    {
      const Field two {static_cast<Field>(2)};
      const ChannelSection<Field>& section {sections_[i]};
      const Field area {section.width * section.depth};
      const ChannelFlow<Field> flow {
        coolant,
        bulk,
        mass_flow / (channel_count_ * area),
        two * area / (section.width + section.depth),
        roughness_};
      const Field mach_number {flow.velocity() / bulk.speed_of_sound};
      if (!(mach_number < static_cast<Field>(1)))
      {
        throw typename CoolingError<Field>::CoolantChoked {mach_number};
      }
      const Field radius {profile_.radii()[i]};
      const Field circumference {two * std::numbers::pi_v<Field> * radius};
      const Field rib {rib_thickness(i)};

      const auto wetted_coefficient = [&](const Field floor)
      {
        return section.coolant_enhancement *
          flow.coefficient(coolant, correlation_, floor);
      };
      const auto rib_efficiency = [&](
        const Field floor,
        const Field coefficient)
      {
        return fin_efficiency(
          coefficient,
          conductivity_.at(floor),
          rib,
          section.depth);
      };
      const WallBalance<Field> balance {solve_wall_balance(
        [&](const Field surface)
        {
          return gas_side.heat_flux(i, surface);
        },
        gas_side.adiabatic_wall_temperature(i),
        conductivity_,
        section.liner_thickness,
        [&](const Field floor)
        {
          const Field coefficient {wetted_coefficient(floor)};
          return coefficient *
            (section.width +
              two * rib_efficiency(floor, coefficient) * section.depth) *
            (floor - bulk.temperature) * channel_count_ / circumference;
        },
        bulk.temperature)};
      const Field floor {balance.coolant_side_temperature};
      if (correlation_.form == CoolantCorrelation<Field>::Form::Bishop)
      {
        // The search may have used a cooler wall than this; the answer may
        // not.
        coolant.state(floor, bulk.pressure);
      }
      const Field coefficient {wetted_coefficient(floor)};
      return {
        profile_.axial_positions()[i],
        radius,
        balance.heat_flux,
        gas_side.coefficient(i, balance.gas_side_temperature),
        gas_side.adiabatic_wall_temperature(i),
        gas_side.static_pressure(i),
        balance.gas_side_temperature,
        floor,
        flow,
        coefficient,
        rib_efficiency(floor, coefficient),
        bulk.specific_enthalpy + flow.velocity() * flow.velocity() / two,
        balance.heat_flux * circumference,
        Cooling::wall_may_boil(coolant, bulk, floor)};
    }

    WallProfile<Field> profile_;
    std::vector<ChannelSection<Field>> sections_;
    Field channel_count_;
    Field roughness_; ///< m
    WallConductivity<Field> conductivity_;
    CoolantCorrelation<Field> correlation_;
};

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_COOLING_JACKET_H
