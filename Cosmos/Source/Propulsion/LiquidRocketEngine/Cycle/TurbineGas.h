//------------------------------------------------------------------------------
/// \file TurbineGas.h
/// \brief The gas that drives a turbine: preburner gas of fixed composition,
///   dense enough that it is not ideal.
///
/// Composition and heats of formation come from the chemistry. The departure
/// from the ideal gas is that of one real fluid, the main component, taken for
/// every molecule. Enthalpy, entropy and density of the mixture then still
/// belong to one Gibbs energy, so an expansion conserves energy and entropy
/// exactly.
///
/// Derivation: documents/derivations/EngineCycles.md, section 4; an equation
/// number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::turbine_gas.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_TURBINE_GAS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_TURBINE_GAS_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/ResidualHelmholtz.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Equilibrium.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/GasState.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Preburner.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Reactants.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <optional>
#include <variant>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// Lowest temperature of a real gas over the critical temperature of its main
/// component. Above it no isotherm bends, so the density is a single root.
inline constexpr double LOWEST_REDUCED_TEMPERATURE {1.5};

/// Highest temperature a turbine gas is calculated at, K. Turbines end at some
/// 1400 K with cooled blades (Sutton 9e section 10.6). Above the range of the
/// equations of the main components only their small departure from the ideal
/// gas is extrapolated.
inline constexpr double HIGHEST_TEMPERATURE {1600.0};

/// Equilibrium without soot.
struct EquilibriumBurner
{};

/// A core of this mixture ratio at equilibrium, diluted by inert fuel. For
/// fuel-rich methane; METHANE_CORE_MIXTURE_RATIO is 1.9.
template <std::floating_point Field = double>
struct DilutedCoreBurner
{
  Field mixture_ratio;
};

/// How the burner gas is described.
template <std::floating_point Field = double>
using BurnerChemistry =
  std::variant<EquilibriumBurner, DilutedCoreBurner<Field>>;

/// The main component of a gas, and how far its equation of state is used. It
/// refers to the equation, which has to outlive it.
template <std::floating_point Field = double>
class MainComponent
{
  public:

    /// \param highest_pressure Pa. The published range of oxygen ends at 80
    ///   MPa; a larger value is a declared extrapolation.
    template <Propellants::ResidualHelmholtz<Field> Equation>
    MainComponent(const Equation& equation, const Field highest_pressure):
      equation_{&equation},
      products_{[](const void* const e, const Field t, const Field n)
        {
          return static_cast<const Equation*>(e)->products(t, n);
        }},
      pressure_{[](const void* const e, const Field t, const Field n)
        {
          return static_cast<const Equation*>(e)->pressure(t, n);
        }},
      gas_constant_{equation.gas_constant()},
      critical_temperature_{equation.critical_temperature()},
      highest_pressure_{
        Details::positive("highest gas pressure", highest_pressure)}
    {}

    template <Propellants::ResidualHelmholtz<Field> Equation>
    MainComponent(const Equation&& equation, Field highest_pressure) = delete;

    /// K.
    Field lowest_temperature() const
    {
      return static_cast<Field>(LOWEST_REDUCED_TEMPERATURE) *
        critical_temperature_;
    }

    /// The six numbers of the equation at a temperature and a pressure.
    Propellants::ResidualProducts<Field> products(
      const Field temperature,
      const Field pressure) const
    {
      using Refused = typename CycleError<Field>::TurbineGasPressure;
      if (!(pressure <= highest_pressure_))
      {
        throw Refused {pressure, highest_pressure_};
      }
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field step {static_cast<Field>(density_step)};
      const Field ideal {pressure / (gas_constant_ * temperature)};
      const auto excess =
        [this, temperature, pressure, ideal, one](const Field ratio)
        {
          return pressure_(equation_, temperature, ratio * ideal) / pressure -
            one;
        };
      const bool is_thin {excess(one) < zero};
      Field near {one};
      Field far {one};
      for (int k {0}; k < maximum_density_steps; ++k)
      {
        far = is_thin ? near * step : near / step;
        if ((excess(far) < zero) != is_thin)
        {
          break;
        }
        near = far;
      }
      const auto density = attempt([&excess, near, far]()
      {
        return Numerical::RootFinding::brent_root(
          excess,
          std::min(near, far),
          std::max(near, far),
          root_tolerance(),
          maximum_root_iterations);
      });
      if (!density.value)
      {
        throw Refused {pressure, highest_pressure_};
      }
      return products_(equation_, temperature, *density.value * ideal);
    }

    /// Of a density relative to the ideal one, and of a temperature in units
    /// of HIGHEST_TEMPERATURE.
    static Field root_tolerance()
    {
      return static_cast<Field>(4) * std::numeric_limits<Field>::epsilon();
    }

    static constexpr int maximum_root_iterations {200};

  private:

    /// Factor by which the density moves away from the ideal one until it
    /// encloses the pressure, and how often it may: 1.2^12 = 8.9.
    static constexpr double density_step {1.2};
    static constexpr int maximum_density_steps {12};

    const void* equation_;
    Propellants::ResidualProducts<Field> (*products_)(
      const void*,
      Field,
      Field);
    Field (*pressure_)(const void*, Field, Field);
    Field gas_constant_;
    Field critical_temperature_;
    Field highest_pressure_;
};

/// How the gas of one burner is calculated.
template <std::floating_point Field = double>
struct GasModel
{
  BurnerChemistry<Field> chemistry;
  /// Nothing: the gas is ideal. That underestimates the turbine work by 3 % at
  /// 150 bar and 12 % at 550 bar (note, section 4).
  std::optional<MainComponent<Field>> main_component;
};

/// One state of a turbine gas.
template <std::floating_point Field = double>
struct GasPoint
{
  Field temperature; ///< K
  Field pressure; ///< Pa
  Field density; ///< kg/m^3
  Field specific_enthalpy; ///< J/kg, heats of formation included
  Field specific_entropy; ///< J/(kg K)
  Field isentropic_exponent; ///< (d ln p / d ln rho)_s = rho c^2 / p

  /// From a state of a pure fluid and its heat of formation, J/kg.
  static GasPoint of_fluid(
    const Propellants::FluidState<Field>& state,
    const Field formation_enthalpy)
  {
    return GasPoint {
      state.temperature,
      state.pressure,
      state.density,
      state.specific_enthalpy + formation_enthalpy,
      state.specific_entropy,
      state.density * state.speed_of_sound * state.speed_of_sound /
        state.pressure};
  }

  /// m/s.
  Field speed_of_sound() const
  {
    return std::sqrt(isentropic_exponent * pressure / density);
  }
};

/// A gas whose composition no longer changes. It refers to the table, which
/// has to outlive it.
template <std::floating_point Field = double>
class TurbineGas
{
  public:

    TurbineGas(
      const Thermochemistry::ThermodynamicTable<Field>& table,
      const Thermochemistry::Composition<Field>& composition,
      const std::optional<MainComponent<Field>>& main_component
      ):
      table_{&table},
      composition_{composition},
      main_component_{main_component}
    {}

    const Thermochemistry::Composition<Field>& composition() const
    {
      return composition_;
    }

    /// The state at a temperature, K, and a pressure, Pa: Eqs. (4.1), (4.2).
    GasPoint<Field> at(const Field temperature, const Field pressure) const
    {
      using Thermochemistry::AssignedState;
      const Field one {static_cast<Field>(1)};
      const Thermochemistry::GasState<Field> ideal {
        Thermochemistry::frozen_state(
          *table_,
          composition_,
          AssignedState<Field>::temperature(temperature),
          pressure,
          temperature)};
      if (!ideal.is_converged())
      {
        throw typename CycleError<Field>::Thermochemistry {
          "turbine gas",
          ideal.status};
      }
      const Propellants::ResidualProducts<Field> residual {
        main_component_ ?
          main_component_->products(temperature, pressure) :
          Propellants::ResidualProducts<Field>::zero()};
      // n R of the mixture, J/(kg K).
      const Field constant {
        composition_.gas_amount *
          static_cast<Field>(Thermochemistry::UNIVERSAL_GAS_CONSTANT)};
      const Field compressibility {residual.compressibility_factor()};
      const Field density_slope {residual.pressure_density_slope()};
      const Field temperature_slope {residual.pressure_temperature_slope()};
      const Field heat_capacity {
        ideal.frozen_heat_capacity +
          constant * residual.isobaric_heat_capacity_departure()};
      const Field adiabatic_share {
        constant * temperature_slope * temperature_slope /
          (density_slope * heat_capacity)};
      return GasPoint<Field> {
        temperature,
        pressure,
        pressure / (constant * temperature * compressibility),
        ideal.specific_enthalpy +
          constant * temperature * residual.enthalpy_departure(),
        ideal.specific_entropy + constant * residual.entropy_departure(),
        density_slope / (compressibility * (one - adiabatic_share))};
    }

    /// The state at an enthalpy, J/kg, and a pressure, Pa.
    GasPoint<Field> at_enthalpy(
      const Field specific_enthalpy,
      const Field pressure) const
    {
      return at_property(
        specific_enthalpy,
        pressure,
        &GasPoint<Field>::specific_enthalpy);
    }

    /// The state at an entropy, J/(kg K), and a pressure, Pa.
    GasPoint<Field> at_entropy(
      const Field specific_entropy,
      const Field pressure) const
    {
      return at_property(
        specific_entropy,
        pressure,
        &GasPoint<Field>::specific_entropy);
    }

    /// The state behind a turbine of isentropic `efficiency`.
    GasPoint<Field> expand(
      const GasPoint<Field>& inlet,
      const Field outlet_pressure,
      const Field efficiency) const
    {
      const GasPoint<Field> end {
        at_entropy(inlet.specific_entropy, outlet_pressure)};
      const Field work {
        efficiency * (inlet.specific_enthalpy - end.specific_enthalpy)};
      return at_enthalpy(inlet.specific_enthalpy - work, outlet_pressure);
    }

  private:

    /// Enthalpy and entropy rise with temperature at constant pressure in
    /// every stable state, so the temperature is a single root.
    GasPoint<Field> at_property(
      const Field target,
      const Field pressure,
      Field GasPoint<Field>::* const property) const
    {
      using OutOfRange = typename CycleError<Field>::TurbineGasTemperature;
      const Field highest {static_cast<Field>(HIGHEST_TEMPERATURE)};
      const Field lowest {
        main_component_ ?
          std::max(
            main_component_->lowest_temperature(),
            table_->minimum_temperature()) :
          table_->minimum_temperature()};
      const GasPoint<Field> cold {at(lowest, pressure)};
      const GasPoint<Field> hot {at(highest, pressure)};
      // Written so that a NaN is outside.
      if (!(cold.*property <= target))
      {
        throw OutOfRange {lowest, lowest, highest};
      }
      if (!(hot.*property >= target))
      {
        throw OutOfRange {highest, lowest, highest};
      }
      const Field scale {hot.*property - cold.*property};
      const Field share {Numerical::RootFinding::brent_root(
        [this, target, pressure, property, highest, scale](const Field x)
        {
          return (at(x * highest, pressure).*property - target) / scale;
        },
        lowest / highest,
        static_cast<Field>(1),
        MainComponent<Field>::root_tolerance(),
        MainComponent<Field>::maximum_root_iterations)};
      return at(share * highest, pressure);
    }

    const Thermochemistry::ThermodynamicTable<Field>* table_;
    Thermochemistry::Composition<Field> composition_;
    std::optional<MainComponent<Field>> main_component_;
};

/// The gas of a burner and its state there.
template <std::floating_point Field = double>
struct BurnerGas
{
  TurbineGas<Field> gas;
  GasPoint<Field> state;
};

/// Burns `oxidizer` and `fuel`, each one kilogram as it enters, at
/// `mixture_ratio` and `pressure`, Pa.
/// \param fuel_species Asked for by a diluted core only.
/// \param place Named in an error.
template <std::floating_point Field>
BurnerGas<Field> burn(
  const Thermochemistry::ThermodynamicTable<Field>& table,
  const GasModel<Field>& model,
  const Thermochemistry::PropellantStream<Field>& oxidizer,
  const Thermochemistry::PropellantStream<Field>& fuel,
  const std::optional<Thermochemistry::Species> fuel_species,
  const Field mixture_ratio,
  const Field pressure,
  const char* const place)
{
  using Error = CycleError<Field>;
  Details::positive("burner mixture ratio", mixture_ratio);
  const auto mixture = Thermochemistry::PropellantStream<Field>::mixed(
    oxidizer,
    fuel,
    mixture_ratio);
  const auto* const core =
    std::get_if<DilutedCoreBurner<Field>>(&model.chemistry);
  if (core && !fuel_species)
  {
    throw typename Error::InvalidInput {
      "diluted core of a fuel that is not in the table",
      core->mixture_ratio};
  }
  const Thermochemistry::GasState<Field> burnt {core ?
    Thermochemistry::diluted_core(
      table,
      oxidizer,
      fuel,
      *fuel_species,
      mixture_ratio,
      core->mixture_ratio,
      pressure) :
    Thermochemistry::equilibrium(
      table,
      mixture.element_amounts,
      Thermochemistry::AssignedState<Field>::specific_enthalpy(
        mixture.specific_enthalpy),
      pressure,
      Thermochemistry::CarbonPhase::GasOnly,
      Thermochemistry::StartingPoint<Field>::cold())};
  if (!burnt.is_converged())
  {
    throw typename Error::Thermochemistry {place, burnt.status};
  }
  const TurbineGas<Field> gas {
    table,
    burnt.composition,
    model.main_component};
  return BurnerGas<Field> {
    gas,
    gas.at_enthalpy(mixture.specific_enthalpy, pressure)};
}

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_TURBINE_GAS_H
