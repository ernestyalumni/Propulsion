//------------------------------------------------------------------------------
/// \file Network.h
/// \brief The engine as components joined by stations, for a report and for the
///   check that nothing is lost between them.
///
/// A station is a place in the flow with its pressure, enthalpy, mass flow and
/// composition. A component takes flow from some stations, gives it to one, and
/// exchanges shaft power and heat.
///
/// Derivation: documents/derivations/EngineCycles.md, section 5.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::network.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_NETWORK_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_NETWORK_H

#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"

#include <algorithm>
#include <concepts>
#include <exception>
#include <optional>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// The kind of a place in the flow.
enum class StationKind
{
  OxidizerTank,
  FuelTank,
  OxidizerPumpOutlet,
  FuelPumpOutlet,
  KickPumpOutlet,
  JacketOutlet,
  /// Behind a burner. The turbine of an expander starts at the jacket outlet.
  TurbineInlet,
  TurbineOutlet,
  ThrustChamber ///< the gas that expands through the main nozzle
};

/// A place in the flow; `drive` for the two sides of a turbine only.
struct StationName
{
  StationKind kind;
  std::optional<Drive> drive {};

  bool operator==(const StationName&) const = default;
};

/// One station.
template <std::floating_point Field = double>
struct Station
{
  StationName name;
  Field pressure; ///< Pa
  /// K. Nothing for the thrust chamber, see Performance::chamber_temperature,
  /// and for a liquid with a `temperature_failure`.
  std::optional<Field> temperature;
  /// Why a liquid has no temperature: it is solid or two-phase there, or
  /// outside the data.
  std::exception_ptr temperature_failure;
  Field specific_enthalpy; ///< J/kg, heats of formation included
  Field mass_flow; ///< kg/s
  /// Mass of what came from the oxidizer tank over the mass of all. With the
  /// two propellants it fixes the atoms of the mixture.
  Field oxidizer_fraction;
};

/// The kind of a component.
enum class ComponentKind
{
  OxidizerPump,
  FuelPump,
  KickPump,
  CoolingJacket,
  Burner, ///< a preburner or the gas generator
  Turbine,
  ThrustChamber ///< its heat is what the walls take away
};

/// What a component is; `drive` for a burner and a turbine only.
struct ComponentName
{
  ComponentKind kind;
  std::optional<Drive> drive {};

  bool operator==(const ComponentName&) const = default;
};

/// Flow out of a station.
template <std::floating_point Field = double>
struct Inflow
{
  StationName from;
  Field mass_flow; ///< kg/s
};

/// A steady component: energy in equals energy out.
template <std::floating_point Field = double>
struct Component
{
  ComponentName name;
  std::vector<Inflow<Field>> inflows;
  StationName outlet;
  Field shaft_power; ///< given by the shaft, W; negative for a turbine
  Field heat_flow; ///< given through walls, W
};

/// All stations and components of an engine.
template <std::floating_point Field = double>
struct Network
{
  std::vector<Station<Field>> stations;
  std::vector<Component<Field>> components;

  /// The station, or a null pointer if the engine does not have it.
  const Station<Field>* station(const StationName& name) const
  {
    const auto found = std::find_if(
      stations.begin(),
      stations.end(),
      [&name](const Station<Field>& station) { return station.name == name; });
    return found == stations.end() ? nullptr : &*found;
  }
};

namespace Details
{

/// Collects the stations and components of one engine.
template <std::floating_point Field>
class NetworkBuilder
{
  public:

    NetworkBuilder(
      const Engine<Field>& engine,
      const EngineState<Field>& state
      ):
      given_{engine.specification()},
      state_{state},
      is_expander_{engine.template has<Expander<Field>>()},
      lifts_fuel_{engine.template has<OxidizerRichStaged<Field>>()}
    {}

    Network<Field> build()
    {
      using Kind = StationKind;
      const Flows<Field>& flows {state_.flows};
      add_pump(
        ComponentKind::OxidizerPump,
        given_.oxidizer,
        state_.oxidizer_pump,
        Kind::OxidizerTank,
        Kind::OxidizerPumpOutlet,
        one);
      add_pump(
        ComponentKind::FuelPump,
        given_.fuel,
        state_.fuel_pump,
        Kind::FuelTank,
        Kind::FuelPumpOutlet,
        zero);
      StationName oxidizer_to_burner {Kind::OxidizerPumpOutlet};
      StationName fuel_to_burner {Kind::FuelPumpOutlet};
      if (state_.kick_pump)
      {
        add_kick_pump(*state_.kick_pump);
        (lifts_fuel_ ? fuel_to_burner : oxidizer_to_burner) =
          StationName {Kind::KickPumpOutlet};
      }
      add_jacket();
      if (state_.oxidizer_rich)
      {
        add_turbine(
          *state_.oxidizer_rich,
          {{oxidizer_to_burner, flows.oxidizer_to_oxidizer_rich},
            {fuel_to_burner, flows.fuel_to_oxidizer_rich}});
      }
      if (state_.fuel_rich)
      {
        const Drive drive {state_.fuel_rich->drive};
        if (drive == Drive::HeatedFuel)
        {
          add_turbine(*state_.fuel_rich, {});
          if (state_.fuel_rich->mass_flow < flows.fuel)
          {
            chamber_inflows_.push_back({
              {Kind::JacketOutlet},
              flows.fuel - state_.fuel_rich->mass_flow});
          }
        }
        else
        {
          // The gas generator is fed from before the jacket.
          add_turbine(
            *state_.fuel_rich,
            {{oxidizer_to_burner, flows.oxidizer_to_fuel_rich},
              {{drive == Drive::GasGenerator ?
                  Kind::FuelPumpOutlet : Kind::JacketOutlet},
                flows.fuel_to_fuel_rich}});
        }
      }
      if (flows.oxidizer_to_chamber > zero)
      {
        chamber_inflows_.push_back(
          {{Kind::OxidizerPumpOutlet}, flows.oxidizer_to_chamber});
      }
      if (flows.fuel_to_chamber > zero)
      {
        chamber_inflows_.push_back(
          {{Kind::JacketOutlet}, flows.fuel_to_chamber});
      }
      const Field ratio {state_.chamber.mixture_ratio};
      network_.stations.push_back(Station<Field> {
        {Kind::ThrustChamber},
        state_.point.chamber_pressure,
        std::nullopt,
        nullptr,
        state_.chamber.specific_enthalpy,
        state_.chamber.mass_flow,
        ratio / (one + ratio)});
      network_.components.push_back(Component<Field> {
        {ComponentKind::ThrustChamber},
        chamber_inflows_,
        {Kind::ThrustChamber},
        zero,
        -state_.jacket_heat_flow});
      return network_;
    }

  private:

    static constexpr Field zero {static_cast<Field>(0)};
    static constexpr Field one {static_cast<Field>(1)};

    void add_liquid(
      const StationName& name,
      const PropellantFeed<Field>& feed,
      const Field pressure,
      const Field specific_enthalpy,
      const Field mass_flow,
      const Field oxidizer_fraction)
    {
      const auto temperature = attempt([&]()
      {
        return feed.fluid().state_at_enthalpy(
          specific_enthalpy - feed.datum().specific_enthalpy,
          pressure).temperature();
      });
      network_.stations.push_back(Station<Field> {
        name,
        pressure,
        temperature.value,
        temperature.failure,
        specific_enthalpy,
        mass_flow,
        oxidizer_fraction});
    }

    void add_pump(
      const ComponentKind component,
      const PropellantFeed<Field>& feed,
      const PumpDuty<Field>& pump,
      const StationKind tank,
      const StationKind outlet,
      const Field oxidizer_fraction)
    {
      const Field enthalpy {feed.tank_enthalpy()};
      network_.stations.push_back(Station<Field> {
        {tank},
        feed.tank().pressure,
        feed.tank().temperature,
        nullptr,
        enthalpy,
        pump.mass_flow,
        oxidizer_fraction});
      add_liquid(
        {outlet},
        feed,
        pump.outlet_pressure,
        enthalpy + pump.specific_work,
        pump.mass_flow,
        oxidizer_fraction);
      network_.components.push_back(Component<Field> {
        {component},
        {{{tank}, pump.mass_flow}},
        {outlet},
        pump.power(),
        zero});
    }

    void add_kick_pump(const PumpDuty<Field>& kick)
    {
      const PropellantFeed<Field>& feed {
        lifts_fuel_ ? given_.fuel : given_.oxidizer};
      const PumpDuty<Field>& pump {
        lifts_fuel_ ? state_.fuel_pump : state_.oxidizer_pump};
      const StationName outlet {StationKind::KickPumpOutlet};
      add_liquid(
        outlet,
        feed,
        kick.outlet_pressure,
        feed.tank_enthalpy() + pump.specific_work + kick.specific_work,
        kick.mass_flow,
        lifts_fuel_ ? zero : one);
      network_.components.push_back(Component<Field> {
        {ComponentKind::KickPump},
        {{{lifts_fuel_ ?
            StationKind::FuelPumpOutlet : StationKind::OxidizerPumpOutlet},
          kick.mass_flow}},
        outlet,
        kick.power(),
        zero});
    }

    /// The pressure at the end of the jacket is that before the injector it
    /// feeds.
    void add_jacket()
    {
      const PressureLosses<Field>& losses {given_.pressure_losses};
      const Flows<Field>& flows {state_.flows};
      Field end {
        losses.liquid_injector_inlet(state_.point.chamber_pressure)};
      if (state_.fuel_rich && !(flows.fuel_to_chamber > zero))
      {
        const Field inlet {state_.fuel_rich->inlet.pressure};
        end = is_expander_ ?
          inlet : losses.preburner_injector.inlet_pressure(inlet);
      }
      const StationName outlet {StationKind::JacketOutlet};
      add_liquid(
        outlet,
        given_.fuel,
        end,
        state_.jacket_outlet_enthalpy,
        flows.jacket,
        zero);
      network_.components.push_back(Component<Field> {
        {ComponentKind::CoolingJacket},
        {{{StationKind::FuelPumpOutlet}, flows.jacket}},
        outlet,
        zero,
        state_.jacket_heat_flow});
    }

    /// A turbine and the burner before it. Heated fuel has none and goes
    /// straight from the jacket to the turbine.
    void add_turbine(
      const TurbineDuty<Field>& turbine,
      const std::vector<Inflow<Field>>& burnt)
    {
      const StationName inlet {burnt.empty() ?
        StationName {StationKind::JacketOutlet} :
        StationName {StationKind::TurbineInlet, turbine.drive}};
      const StationName outlet {StationKind::TurbineOutlet, turbine.drive};
      const auto add_gas =
        [this, &turbine](const StationName& name, const GasPoint<Field>& gas)
        {
          network_.stations.push_back(Station<Field> {
            name,
            gas.pressure,
            gas.temperature,
            nullptr,
            gas.specific_enthalpy,
            turbine.mass_flow,
            turbine.mixture_ratio / (one + turbine.mixture_ratio)});
        };
      if (!burnt.empty())
      {
        add_gas(inlet, turbine.inlet);
        network_.components.push_back(Component<Field> {
          {ComponentKind::Burner, turbine.drive},
          burnt,
          inlet,
          zero,
          zero});
      }
      add_gas(outlet, turbine.outlet);
      network_.components.push_back(Component<Field> {
        {ComponentKind::Turbine, turbine.drive},
        {{inlet, turbine.mass_flow}},
        outlet,
        -turbine.power(),
        zero});
      if (turbine.drive != Drive::GasGenerator)
      {
        chamber_inflows_.push_back({outlet, turbine.mass_flow});
      }
    }

    const EngineSpecification<Field>& given_;
    const EngineState<Field>& state_;
    bool is_expander_;
    bool lifts_fuel_;
    Network<Field> network_ {};
    std::vector<Inflow<Field>> chamber_inflows_ {};
};

} // namespace Details

/// The network of a state.
template <std::floating_point Field>
Network<Field> network(
  const Engine<Field>& engine,
  const EngineState<Field>& state)
{
  return Details::NetworkBuilder<Field> {engine, state}.build();
}

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_NETWORK_H
