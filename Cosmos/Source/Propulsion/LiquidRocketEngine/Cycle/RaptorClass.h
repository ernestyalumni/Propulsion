//------------------------------------------------------------------------------
/// \file RaptorClass.h
/// \brief A full-flow methane engine of the size of Raptor, from public
///   numbers.
///
/// Thrust, exit diameter, mixture ratio and specific impulse are published; the
/// chamber pressure in flight is not. Nothing is published about pumps,
/// turbines, preburners, pressure losses or cooling. What is assumed about them
/// is in Assumptions, each value with its source or marked as an estimate, so
/// the balance shows what an engine of this kind must do and not what is inside
/// a Raptor.
///
/// Derivation: documents/derivations/EngineCycles.md, section 9.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::raptor_class.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_RAPTOR_CLASS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_RAPTOR_CLASS_H

#include "Propulsion/LiquidRocketEngine/Cycle/Components.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/DesignBalance.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"
#include "Propulsion/LiquidRocketEngine/Cycle/TurbineGas.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/RocketPerformance.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <concepts>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// Newtons in a tonne-force.
inline constexpr double TONNE_FORCE {9806.65};

/// Pressure of the standard atmosphere at sea level, Pa.
inline constexpr double SEA_LEVEL_PRESSURE {101325.0};

/// What is public about an engine. All accessed 2026-12-25.
struct PublicEngine
{
  double thrust; ///< N, against `ambient_pressure`
  double ambient_pressure; ///< Pa
  double chamber_pressure; ///< Pa
  double mixture_ratio; ///< oxidizer over fuel, by mass
  double area_ratio; ///< nozzle exit over throat area
  double exit_diameter; ///< m, for comparison: the balance calculates it
  double vacuum_specific_impulse; ///< s
};

/// The sea-level engine of 2026: 250 tf and 1.3 m
/// (https://www.spacex.com/updates#starship-v3), 350 s, read as vacuum
/// (https://x.com/SpaceX/status/1819772716339339664), mixture ratio 3.6 (FAA,
/// Programmatic Environmental Assessment 2022, p. 24 of the PDF).
///
/// Estimates: the chamber pressure, 326.5 bar, is scaled with the vacuum thrust
/// from the test at 350 bar and 269 tf
/// (https://x.com/elonmusk/status/1657249739925258240); the area ratio, 31.5,
/// is the exit over the throat that closes thrust and specific impulse.
inline constexpr PublicEngine RAPTOR_3 {
  250.0 * TONNE_FORCE,
  SEA_LEVEL_PRESSURE,
  3.265e7,
  3.6,
  31.5,
  1.30,
  350.0};

/// The vacuum engine of 2026: 275 tf and 2.3 m (same page).
///
/// Estimates: throat and chamber pressure as RAPTOR_3, hence an area ratio of
/// 98.7, and 375 s, inside a range of 365 to 380 s.
inline constexpr PublicEngine RAPTOR_3_VACUUM {
  275.0 * TONNE_FORCE,
  0.0,
  3.265e7,
  3.6,
  98.7,
  2.30,
  375.0};

/// The engine of 2022: 230 tf (https://www.spacex.com/updates#starship-v3),
/// exit 1.3065 m (FAA, Programmatic Environmental Assessment 2022, Appendix G),
/// 300 bar and 347 s (reported, not official).
///
/// Estimate: the area ratio, as for RAPTOR_3.
inline constexpr PublicEngine RAPTOR_2 {
  230.0 * TONNE_FORCE,
  SEA_LEVEL_PRESSURE,
  3.0e7,
  3.6,
  31.4,
  1.3065,
  347.0};

/// Lowest demonstrated thrust over full thrust, both at sea level: 90 tf of 225
/// tf, Raptor 1 (https://x.com/elonmusk/status/1295553672454311941). A throttle
/// of FlightEngine is a share of the chamber pressure: use
/// Performance::throttle_at_thrust_fraction, which gives 0.43 here.
inline constexpr double LOWEST_THRUST_FRACTION {0.4};

/// Everything about the inside of the engine that is not public.
template <std::floating_point Field = double>
struct Assumptions
{
  Field pump_efficiency; ///< of both main pumps
  Field turbine_efficiency; ///< of both turbines
  Field oxidizer_rich_temperature; ///< K
  Field fuel_rich_temperature; ///< K
  BurnerChemistry<Field> fuel_rich_chemistry;
  PressureLosses<Field> pressure_losses;
  JacketHeat<Field> jacket_heat;
  Field oxygen_temperature; ///< K
  Field methane_temperature; ///< K
  Field tank_pressure; ///< of both tanks, at the pump inlet, Pa
  Field characteristic_velocity_efficiency;
  /// Pa. Pumps and turbine gas may go up to here; oxygen data end at 80 MPa.
  Field highest_pressure;

  /// The values and where they come from.
  ///
  /// - pumps 0.74, turbines 0.79, oxidizer-rich gas 772 K: RD-170, the
  ///   published engine nearest in cycle and pressure (Sutton Table 11-3);
  /// - fuel-rich gas 900 K: lower end of what Sutton calls usual without cooled
  ///   blades, section 10.6;
  /// - jacket 0.15, preburner injectors 0.20: Humble Eqs. 5.19 and 5.20, here
  ///   as shares of the pressure behind the part (note, section 9);
  /// - lines 50 kPa: Humble Eq. 5.18, the upper value; valves are not in it;
  /// - main injector 0.15, face 0.98: gas-gas injector of
  ///   ThrustChamberAndInjector.md, case B;
  /// - jacket heat 60 kJ/kg: estimate, 0.8 % of the heat release;
  /// - 70 K, 95 K: estimate, densities that fit the public propellant loads and
  ///   tank volumes;
  /// - tanks 4 bar: estimate;
  /// - c* efficiency 0.986: NASA environmental assessment of 2019, plume model
  ///   of the 2019 engine;
  /// - up to 200 MPa: declared extrapolation of the oxygen data (note, sections
  ///   3 and 4).
  static Assumptions sourced(const BurnerChemistry<Field>& fuel_rich_chemistry)
  {
    const auto number = [](const double value)
    {
      return static_cast<Field>(value);
    };
    using Loss = PressureLoss<Field>;
    return Assumptions {
      number(0.74),
      number(0.79),
      number(772.0),
      number(900.0),
      fuel_rich_chemistry,
      PressureLosses<Field> {
        Loss {number(0.0), number(5.0e4)},
        Loss::proportional(number(0.15)),
        Loss::proportional(number(0.20)),
        Loss::proportional(number(0.20)),
        Loss::proportional(number(0.15)),
        number(0.98)},
      JacketHeat<Field> {number(6.0e4), number(RAPTOR_3.chamber_pressure)},
      number(70.0),
      number(95.0),
      number(4.0e5),
      number(0.986),
      number(2.0e8)};
  }
};

/// A balanced engine with its size.
template <std::floating_point Field = double>
struct BalancedEngine
{
  EngineState<Field> state;
  Performance<Field> performance;
  /// Delivered over ideal vacuum thrust coefficient that the public specific
  /// impulse asks for.
  Field thrust_coefficient_efficiency;
};

/// The propellants and the table of gases that a Raptor-class engine needs.
/// Every engine made from it refers to it, so it is neither copied nor moved.
template <std::floating_point Field = double>
class MethaneAndOxygen
{
  public:

    MethaneAndOxygen():
      table_{Thermochemistry::ThermodynamicTable<Field>::with_all_species()},
      oxygen_{Propellants::oxygen<Field>()},
      methane_{Propellants::methane<Field>()}
    {}

    MethaneAndOxygen(const MethaneAndOxygen&) = delete;
    MethaneAndOxygen& operator=(const MethaneAndOxygen&) = delete;

    /// The engine of `engine` with the parts of `assumed`. `cycle` lets the
    /// same parts be tried in another cycle; nothing is full flow.
    EngineSpecification<Field> specification(
      const PublicEngine& engine,
      const Assumptions<Field>& assumed,
      const std::optional<EngineCycle<Field>>& cycle = std::nullopt) const
    {
      const auto feed = [&assumed](
        const auto& fluid,
        const Thermochemistry::Species species,
        const Field temperature)
      {
        return PropellantFeed<Field>::of_species(
          PropellantReference<Field> {fluid},
          species,
          temperature,
          assumed.tank_pressure).continued_to(assumed.highest_pressure);
      };
      const Field turbine {assumed.turbine_efficiency};
      const Field pump {assumed.pump_efficiency};
      return EngineSpecification<Field> {
        &table_,
        feed(
          oxygen_,
          Thermochemistry::Species::Oxygen,
          assumed.oxygen_temperature),
        feed(
          methane_,
          Thermochemistry::Species::Methane,
          assumed.methane_temperature),
        static_cast<Field>(engine.mixture_ratio),
        cycle.value_or(FullFlow<Field> {
          assumed.oxidizer_rich_temperature,
          assumed.fuel_rich_temperature}),
        Efficiencies<Field> {pump, pump, pump, turbine, turbine},
        assumed.pressure_losses,
        assumed.jacket_heat,
        GasModel<Field> {
          EquilibriumBurner {},
          MainComponent<Field> {oxygen_.residual(), assumed.highest_pressure}},
        GasModel<Field> {
          assumed.fuel_rich_chemistry,
          MainComponent<Field> {methane_.residual(), assumed.highest_pressure}},
        MainNozzle<Field> {
          static_cast<Field>(engine.area_ratio),
          assumed.characteristic_velocity_efficiency,
          static_cast<Field>(1)}};
    }

    /// The balance at the public chamber pressure, sized for the public thrust.
    /// The nozzle loses what makes the specific impulse the public one.
    BalancedEngine<Field> balance(
      const PublicEngine& engine,
      const Assumptions<Field>& assumed) const
    {
      EngineSpecification<Field> given {specification(engine, assumed)};
      const Engine<Field> lossless {given};
      const EngineState<Field> state {design_balance(
        lossless,
        static_cast<Field>(engine.chamber_pressure))};
      const Field efficiency {
        static_cast<Field>(engine.vacuum_specific_impulse *
          Thermochemistry::STANDARD_GRAVITY) /
          lossless.performance(state).chamber_vacuum_exhaust_velocity};
      given.nozzle.thrust_coefficient_efficiency = efficiency;
      const SizedEngine<Field> sized {sized_for_thrust(
        Engine<Field> {given},
        state,
        static_cast<Field>(engine.thrust),
        static_cast<Field>(engine.ambient_pressure))};
      return BalancedEngine<Field> {sized.state, sized.performance, efficiency};
    }

  private:

    Thermochemistry::ThermodynamicTable<Field> table_;
    Propellants::ReferenceFluid<Field> oxygen_;
    Propellants::ReferenceFluid<Field> methane_;
};

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_RAPTOR_CLASS_H
