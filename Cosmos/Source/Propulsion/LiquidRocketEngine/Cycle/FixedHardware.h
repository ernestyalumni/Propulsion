//------------------------------------------------------------------------------
/// \file FixedHardware.h
/// \brief How an engine that exists answers to a change of its parts.
///
/// A balanced engine is frozen into hardware: throat, flow resistances, turbine
/// nozzles and pump wheels. When an efficiency then changes, all flows,
/// pressures, mixture ratios, temperatures and speeds move until the same
/// hardware is in balance again. The linear answer is the table of influence
/// coefficients.
///
/// Derivation: documents/derivations/EngineCycles.md, section 8; an equation
/// number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::fixed_hardware.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_FIXED_HARDWARE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_FIXED_HARDWARE_H

#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/LinearAlgebra/LuFactorization.h"
#include "Numerical/RootFinding/NewtonSystem.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Components.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Pump.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Turbine.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/TurbineStage.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// A part whose quality is varied.
enum class Parameter
{
  OxidizerPumpEfficiency,
  FuelPumpEfficiency,
  KickPumpEfficiency,
  OxidizerRichTurbineEfficiency,
  FuelRichTurbineEfficiency,
  CharacteristicVelocityEfficiency ///< of the main chamber
};

/// The relative change of an engine for a small relative change of one
/// parameter: d ln(result) / d ln(parameter).
template <std::floating_point Field = double>
struct Influence
{
  Parameter parameter;
  Field vacuum_thrust;
  /// Vacuum thrust over mass flow of the whole engine.
  Field vacuum_specific_impulse;
  Field chamber_pressure;
  Field mixture_ratio;
  /// At the inlet of the turbine in oxidizer-rich gas.
  std::optional<Field> oxidizer_rich_temperature;
  /// At the inlet of the other turbine.
  std::optional<Field> fuel_rich_temperature;
};

/// What the performance of the hardware depends on beside the balance.
template <std::floating_point Field = double>
struct HardwareModel
{
  /// Of every turbine; only its degree of reaction and the number of stages
  /// matter, and they only for a turbine that is not choked.
  Turbopump::TurbineStage<Field> turbine_stage;
  std::size_t turbine_stage_count;
  /// Of every pump, around its design point.
  Turbopump::PumpCharacteristic<Field> pump;
};

/// A solution for changed parts.
template <std::floating_point Field = double>
struct Response
{
  EngineState<Field> state;
  Performance<Field> performance;
};

/// A balanced engine that is now fixed.
template <std::floating_point Field = double>
class FixedHardware
{
  public:

    /// Freezes an engine that is in balance. Every line must have a pressure
    /// loss, or its flow would not be determined.
    /// \throws CycleError<Field>
    FixedHardware(
      const Engine<Field>& engine,
      const EngineState<Field>& design,
      const HardwareModel<Field>& model
      ):
      engine_{checked(engine)},
      model_{model},
      design_{design, engine.performance(design)},
      unknowns_{unknowns_of(engine, design.point)},
      measures_{measures(engine, model, design, design_.performance)}
    {
      for (const Field value : measures_)
      {
        Details::positive(
          "pressure loss of a line at the design point",
          value);
      }
      // An idle pump has no head that a wheel could be sized for.
      const auto check_pump = [](const PumpDuty<Field>& pump)
      {
        Details::positive(
          "pump work at the design point",
          pump.isentropic_work);
      };
      check_pump(design.oxidizer_pump);
      check_pump(design.fuel_pump);
      if (design.kick_pump)
      {
        check_pump(*design.kick_pump);
      }
    }

    /// The number of unknowns and of conditions.
    std::size_t size() const
    {
      return unknowns_.size();
    }

    /// The engine as it was built.
    const Response<Field>& design() const
    {
      return design_;
    }

    /// The steady state of the same hardware when a parameter is multiplied by
    /// `factor`.
    Response<Field> respond(const Parameter parameter, const Field factor) const
    {
      using namespace Numerical::RootFinding;
      Details::positive("change of a parameter", factor);
      const Engine<Field> engine {
        changed(engine_, parameter, factor).specification()};
      const std::size_t count {size()};
      const Vector ones(count, static_cast<Field>(1));
      std::exception_ptr refusal {};
      const auto solution = attempt([&]()
      {
        return solve_system(
          [&](const Vector& unknowns)
          {
            const auto found = attempt([&]()
            {
              return conditions(engine, unknowns);
            });
            if (!found.value)
            {
              refusal = found.failure;
              return Vector(count, std::numeric_limits<Field>::quiet_NaN());
            }
            return found.value->conditions;
          },
          unknowns_,
          NewtonScales<Field> {ones, ones},
          NewtonSettings<Field> {
            static_cast<Field>(residual_tolerance),
            static_cast<Field>(step_tolerance),
            maximum_iterations});
      });
      if (!solution.value)
      {
        if (refusal)
        {
          std::rethrow_exception(refusal);
        }
        throw typename Error::Newton {solution.failure};
      }
      return conditions(engine, solution.value->unknowns).response;
    }

    /// The influence coefficients of the parameters that this cycle has, Eq.
    /// (8.1).
    std::vector<Influence<Field>> influence_coefficients() const
    {
      using Numerical::LinearAlgebra::DenseMatrix;
      using Numerical::LinearAlgebra::LuFactorization;
      const Field step {static_cast<Field>(difference_step)};
      const std::size_t count {size()};
      // The conditions followed by the results, differentiated together.
      const auto values =
        [this](const Engine<Field>& engine, const Vector& unknowns)
        {
          const Balance found {conditions(engine, unknowns)};
          Vector all {found.conditions};
          for (const Field value : results(found.response))
          {
            all.push_back(value);
          }
          return all;
        };
      const auto quotient = [step](const Vector& above, const Vector& below)
      {
        Vector slope(above.size());
        for (std::size_t i {0}; i < above.size(); ++i)
        {
          slope[i] = (above[i] - below[i]) / (step + step);
        }
        return slope;
      };
      std::vector<Vector> columns {};
      auto matrix = DenseMatrix<Field>::zeros(count, count);
      for (std::size_t j {0}; j < count; ++j)
      {
        const auto shifted = [this, &values, j](const Field shift)
        {
          Vector unknowns {unknowns_};
          unknowns[j] += shift;
          return values(engine_, unknowns);
        };
        const Vector above {shifted(step)};
        columns.push_back(quotient(above, shifted(-step)));
        for (std::size_t i {0}; i < count; ++i)
        {
          matrix.set(i, j, columns[j][i]);
        }
      }
      const auto factors = attempt([&matrix]()
      {
        return LuFactorization<Field>::factorize(matrix);
      });
      if (!factors.value)
      {
        throw typename Error::NotForThisCycle {
          "influence coefficients at a power limit"};
      }
      std::vector<Influence<Field>> influences {};
      for (const Parameter parameter : parameters())
      {
        const auto with = [this, &values, parameter](const Field shift)
        {
          return values(
            changed(engine_, parameter, std::exp(shift)),
            unknowns_);
        };
        const Vector above {with(step)};
        const Vector direct {quotient(above, with(-step))};
        Vector right_side(count);
        for (std::size_t i {0}; i < count; ++i)
        {
          right_side[i] = -direct[i];
        }
        const Vector answer {factors.value->solve(right_side)};
        const auto total = [&](const std::size_t result)
        {
          Field sum {direct[count + result]};
          for (std::size_t j {0}; j < count; ++j)
          {
            sum += columns[j][count + result] * answer[j];
          }
          return sum;
        };
        Influence<Field> influence {
          parameter,
          total(0),
          total(1),
          total(2),
          total(3),
          std::nullopt,
          std::nullopt};
        std::size_t k {results_before_temperatures};
        for (const TurbineDuty<Field>& turbine : design_.state.turbines())
        {
          (turbine.drive == Drive::OxidizerRich ?
            influence.oxidizer_rich_temperature :
            influence.fuel_rich_temperature) = total(k);
          ++k;
        }
        influences.push_back(influence);
      }
      return influences;
    }

  private:

    using Error = CycleError<Field>;
    using Vector = std::vector<Field>;

    /// Of the hardware conditions when the balance is solved again. Chosen:
    /// what the nozzle calculation leaves, 1e-11, with a margin.
    static constexpr double residual_tolerance {1.0e-9};
    static constexpr double step_tolerance {1.0e-7};
    static constexpr int maximum_iterations {40};

    /// Step in the logarithm of an unknown or a parameter, for central
    /// differences. The error is its square, and the noise 1e-11 over it.
    static constexpr double difference_step {1.0e-4};

    /// How many of the `results` come before the turbine temperatures.
    static constexpr std::size_t results_before_temperatures {4};

    /// How far the hardware is from what it was built as, and the engine there.
    struct Balance
    {
      Vector conditions; ///< each relative; zero for the same hardware
      Response<Field> response;
    };

    static const Engine<Field>& checked(const Engine<Field>& engine)
    {
      if (engine.template has<PressureFed>())
      {
        throw typename Error::NotForThisCycle {"fixed turbopump hardware"};
      }
      return engine;
    }

    Balance conditions(
      const Engine<Field>& engine,
      const Vector& unknowns) const
    {
      const Field one {static_cast<Field>(1)};
      Vector speeds {};
      const OperatingPoint<Field> point {point_of(engine, unknowns, speeds)};
      const EngineState<Field> state {engine.evaluate(point)};
      const Performance<Field> performance {engine.performance(state)};
      Vector all {measures(engine, model_, state, performance)};
      for (std::size_t i {0}; i < all.size(); ++i)
      {
        all[i] = all[i] / measures_[i] - one;
      }
      const auto pump = [this, &all, one](
        const PumpDuty<Field>& now,
        const PumpDuty<Field>& built,
        const Field speed)
      {
        // The liquid at the inlet does not change, so flow ratios are those of
        // the volumes.
        const Field head {
          model_.pump.head_ratio(speed, now.mass_flow / built.mass_flow)};
        all.push_back(
          now.isentropic_work / (built.isentropic_work * head) - one);
      };
      // Main pumps, then the kick pump; a second shaft drives the fuel pump.
      const EngineState<Field>& built {design_.state};
      pump(state.oxidizer_pump, built.oxidizer_pump, speeds.front());
      pump(state.fuel_pump, built.fuel_pump, speeds.back());
      if (state.kick_pump && built.kick_pump)
      {
        pump(*state.kick_pump, *built.kick_pump, speeds.front());
      }
      for (const TurbineDuty<Field>& turbine : state.turbines())
      {
        all.push_back(turbine.surplus());
      }
      return Balance {all, Response<Field> {state, performance}};
    }

    /// Logarithms of thrust, specific impulse, chamber pressure, mixture ratio
    /// and turbine inlet temperatures.
    static Vector results(const Response<Field>& response)
    {
      const Performance<Field>& performance {response.performance};
      const EngineState<Field>& state {response.state};
      Vector all {
        std::log(performance.vacuum_thrust),
        std::log(performance.vacuum_thrust / performance.mass_flow),
        std::log(state.point.chamber_pressure),
        std::log(state.point.mixture_ratio)};
      for (const TurbineDuty<Field>& turbine : state.turbines())
      {
        all.push_back(std::log(turbine.inlet.temperature));
      }
      return all;
    }

    std::vector<Parameter> parameters() const
    {
      std::vector<Parameter> all {
        Parameter::OxidizerPumpEfficiency,
        Parameter::FuelPumpEfficiency};
      if (design_.state.kick_pump)
      {
        all.push_back(Parameter::KickPumpEfficiency);
      }
      for (const TurbineDuty<Field>& turbine : design_.state.turbines())
      {
        all.push_back(turbine.drive == Drive::OxidizerRich ?
          Parameter::OxidizerRichTurbineEfficiency :
          Parameter::FuelRichTurbineEfficiency);
      }
      all.push_back(Parameter::CharacteristicVelocityEfficiency);
      return all;
    }

    /// The same engine with one parameter multiplied by `factor`.
    static Engine<Field> changed(
      const Engine<Field>& engine,
      const Parameter parameter,
      const Field factor)
    {
      EngineSpecification<Field> given {engine.specification()};
      Efficiencies<Field>& efficiencies {given.efficiencies};
      switch (parameter)
      {
        case Parameter::OxidizerPumpEfficiency:
          efficiencies.oxidizer_pump *= factor;
          break;
        case Parameter::FuelPumpEfficiency:
          efficiencies.fuel_pump *= factor;
          break;
        case Parameter::KickPumpEfficiency:
          efficiencies.kick_pump *= factor;
          break;
        case Parameter::OxidizerRichTurbineEfficiency:
          efficiencies.oxidizer_rich_turbine *= factor;
          break;
        case Parameter::FuelRichTurbineEfficiency:
          efficiencies.fuel_rich_turbine *= factor;
          break;
        case Parameter::CharacteristicVelocityEfficiency:
          given.nozzle.characteristic_velocity_efficiency *= factor;
          break;
      }
      return Engine<Field>::unchecked(given);
    }

    static bool has_kick_pump(const Engine<Field>& engine)
    {
      return engine.template has<OxidizerRichStaged<Field>>() ||
        engine.template has<FuelRichStaged<Field>>();
    }

    /// The logarithms of everything in the operating point that is free, and of
    /// the shaft speeds over their design values.
    static Vector unknowns_of(
      const Engine<Field>& engine,
      const OperatingPoint<Field>& point)
    {
      Vector values {
        point.mass_flow,
        point.chamber_pressure,
        point.mixture_ratio,
        point.oxidizer_discharge_pressure,
        point.fuel_discharge_pressure};
      std::size_t shafts {0};
      for (const auto& turbine : {point.oxidizer_rich, point.fuel_rich})
      {
        if (turbine)
        {
          values.push_back(turbine->inlet_pressure);
          values.push_back(turbine->outlet_pressure);
          if (turbine->mixture_ratio > static_cast<Field>(0))
          {
            values.push_back(turbine->mixture_ratio);
          }
          ++shafts;
        }
      }
      if (engine.template has<GasGenerator<Field>>())
      {
        values.push_back(point.generator_fraction);
      }
      if (has_kick_pump(engine))
      {
        values.push_back(point.kick_discharge_pressure);
      }
      values.insert(values.end(), shafts, static_cast<Field>(1));
      for (Field& value : values)
      {
        value = std::log(value);
      }
      return values;
    }

    /// The operating point of a vector of unknowns, and the shaft speeds.
    static OperatingPoint<Field> point_of(
      const Engine<Field>& engine,
      const Vector& unknowns,
      Vector& speeds)
    {
      const Field zero {static_cast<Field>(0)};
      std::size_t used {0};
      const auto next = [&unknowns, &used]()
      {
        return std::exp(unknowns[used++]);
      };
      const auto turbine = [&next, zero](const bool burns)
      {
        TurbinePoint<Field> point {};
        point.inlet_pressure = next();
        point.outlet_pressure = next();
        point.mixture_ratio = burns ? next() : zero;
        return point;
      };
      OperatingPoint<Field> point {};
      point.mass_flow = next();
      point.chamber_pressure = next();
      point.mixture_ratio = next();
      point.oxidizer_discharge_pressure = next();
      point.fuel_discharge_pressure = next();
      if (engine.template has<OxidizerRichStaged<Field>>() ||
        engine.template has<FullFlow<Field>>())
      {
        point.oxidizer_rich = turbine(true);
      }
      if (!engine.template has<OxidizerRichStaged<Field>>())
      {
        point.fuel_rich = turbine(!engine.template has<Expander<Field>>());
      }
      if (engine.template has<GasGenerator<Field>>())
      {
        point.generator_fraction = next();
      }
      if (has_kick_pump(engine))
      {
        point.kick_discharge_pressure = next();
      }
      speeds.clear();
      while (used < unknowns.size())
      {
        speeds.push_back(next());
      }
      return point;
    }

    /// What the hardware keeps: the throat area, the resistance
    /// dp rho / flow^2 of each line, and the areas of the turbine nozzles and
    /// of an exhaust nozzle.
    static Vector measures(
      const Engine<Field>& engine,
      const HardwareModel<Field>& model,
      const EngineState<Field>& state,
      const Performance<Field>& performance)
    {
      const OperatingPoint<Field>& point {state.point};
      const Flows<Field>& flows {state.flows};
      const Field face {
        engine.specification().pressure_losses.face_pressure_ratio *
          point.chamber_pressure};
      Vector all {performance.throat_area};
      const auto line = [&all](
        const Field inlet,
        const Field outlet,
        const Field density,
        const Field flow)
      {
        all.push_back((inlet - outlet) * density / (flow * flow));
      };
      const Field oxidizer {state.oxidizer_pump.mean_density()};
      const Field fuel {state.fuel_pump.mean_density()};
      const Field from_oxidizer_pump {point.oxidizer_discharge_pressure};
      const Field from_fuel_pump {point.fuel_discharge_pressure};
      const Field from_kick_pump {point.kick_discharge_pressure};
      const Field zero {static_cast<Field>(0)};
      const Field rich {
        state.oxidizer_rich ? state.oxidizer_rich->inlet.pressure : zero};
      const Field lean {
        state.fuel_rich ? state.fuel_rich->inlet.pressure : zero};
      std::visit(
        Details::Overloaded {
          [](const PressureFed&) {},
          [&](const GasGenerator<Field>&)
          {
            line(from_oxidizer_pump, face, oxidizer, flows.oxidizer_to_chamber);
            line(from_fuel_pump, face, fuel, flows.fuel_to_chamber);
            line(
              from_oxidizer_pump,
              lean,
              oxidizer,
              flows.oxidizer_to_fuel_rich);
            line(from_fuel_pump, lean, fuel, flows.fuel_to_fuel_rich);
          },
          [&](const Expander<Field>&)
          {
            line(from_oxidizer_pump, face, oxidizer, flows.oxidizer_to_chamber);
            line(from_fuel_pump, lean, fuel, flows.fuel);
          },
          [&](const OxidizerRichStaged<Field>&)
          {
            line(
              from_oxidizer_pump,
              rich,
              oxidizer,
              flows.oxidizer_to_oxidizer_rich);
            line(from_kick_pump, rich, fuel, flows.fuel_to_oxidizer_rich);
            line(from_fuel_pump, face, fuel, flows.fuel_to_chamber);
          },
          [&](const FuelRichStaged<Field>&)
          {
            line(from_fuel_pump, lean, fuel, flows.fuel_to_fuel_rich);
            line(from_kick_pump, lean, oxidizer, flows.oxidizer_to_fuel_rich);
            line(from_oxidizer_pump, face, oxidizer, flows.oxidizer_to_chamber);
          },
          [&](const FullFlow<Field>&)
          {
            line(
              from_oxidizer_pump,
              rich,
              oxidizer,
              flows.oxidizer_to_oxidizer_rich);
            line(
              from_oxidizer_pump,
              lean,
              oxidizer,
              flows.oxidizer_to_fuel_rich);
            line(from_fuel_pump, rich, fuel, flows.fuel_to_oxidizer_rich);
            line(from_fuel_pump, lean, fuel, flows.fuel_to_fuel_rich);
          }},
        engine.specification().cycle);
      const std::vector<TurbineDuty<Field>> turbines {state.turbines()};
      for (const TurbineDuty<Field>& turbine : turbines)
      {
        if (turbine.drive != Drive::GasGenerator)
        {
          const GasPoint<Field>& gas {turbine.outlet};
          line(gas.pressure, face, gas.density, turbine.mass_flow);
        }
      }
      for (const TurbineDuty<Field>& turbine : turbines)
      {
        // The gas flows as a perfect gas with its own density and isentropic
        // exponent does (note, section 8).
        const GasPoint<Field>& inlet {turbine.inlet};
        const Turbopump::WorkingGas<Field> gas {
          inlet.pressure / (inlet.density * inlet.temperature),
          inlet.isentropic_exponent};
        all.push_back(Turbopump::turbine_nozzle_area(
          gas,
          model.turbine_stage,
          model.turbine_stage_count,
          turbine.mass_flow,
          Turbopump::TurbineSupply<Field> {
            inlet.pressure,
            inlet.temperature,
            turbine.outlet.pressure}));
      }
      if (performance.turbine_exhaust)
      {
        all.push_back(performance.turbine_exhaust->throat_area);
      }
      return all;
    }

    Engine<Field> engine_;
    HardwareModel<Field> model_;
    Response<Field> design_;
    Vector unknowns_; ///< at the design point
    Vector measures_; ///< at the design point
};

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_FIXED_HARDWARE_H
