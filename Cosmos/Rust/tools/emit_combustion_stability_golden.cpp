//------------------------------------------------------------------------------
/// \file emit_combustion_stability_golden.cpp
/// \brief Golden vectors of chamber acoustics and combustion instability from
///   the C++ reference (Cosmos/Source/Propulsion/LiquidRocketEngine/
///   CombustionStability), for the Rust twin
///   (cosmos_propulsion::liquid_engine::combustion_stability).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh combustion_stability
///   Cosmos/Rust/tools/emit_vehicle_golden.sh combustion_stability --check
///
/// modes         a cylinder and a mode, then the root of J_m', the frequency
///               and the averages, and the shape at one point
/// nozzle        a nozzle and a frequency, then its admittance
/// longitudinal  a nozzle, a cylinder and a mode, then frequency, length,
///               attenuation and the rates of the mode
/// absorber      a resonator and a slot, then their impedances
/// screech       a mode, a flow, a response and a ring of resonators (none if
///               the count is zero), then the rates and the dominant root
/// chug          a chamber and two feeds, then the gains, the dominant root and
///               the neutral lag, zero where there is none
/// delay         a quasi-polynomial with two delays, then its roots
///
/// Columns are inputs first, then outputs. A row with `accepted` = 0 was
/// refused and has zeros for outputs. Never regenerate these to make a failing
/// Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/CombustionStability/Absorber.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/AcousticModes.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/Chug.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/DelayCharacteristic.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/NozzleAdmittance.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/Screech.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::CombustionStability;

namespace
{

constexpr double degree {std::numbers::pi / 180.0};

/// Prints the head of a table and then its rows, all of one length.
class Table
{
  public:

    Table(const std::string& header, const std::vector<std::string>& columns):
      width_{columns.size()}
    {
      std::printf(
        "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/"
        "CombustionStability/%s\n",
        header.c_str());
      print(columns, [](const std::string& column)
      {
        std::printf("%s", column.c_str());
      });
    }

    /// The outputs come from a function that may refuse the inputs. They start
    /// with `accepted`.
    void row(
      std::vector<double> values,
      const std::function<std::vector<double>()>& outputs) const
    {
      try
      {
        const std::vector<double> computed {outputs()};
        values.push_back(1.0);
        values.insert(values.end(), computed.begin(), computed.end());
        if (values.size() != width_)
        {
          throw std::logic_error("a row does not fit its header");
        }
      }
      catch (const std::invalid_argument&)
      {
        values.resize(width_, 0.0);
      }
      print(values, [](const double value)
      {
        std::printf("%.17g", value);
      });
    }

  private:

    template <typename Value, typename Printer>
    static void print(const std::vector<Value>& values, const Printer& printer)
    {
      const char* separator {""};
      for (const Value& value : values)
      {
        std::printf("%s", separator);
        printer(value);
        separator = "\t";
      }
      std::printf("\n");
    }

    std::size_t width_;
};

/// Numbers from the minimal standard generator. The C++ standard fixes its
/// sequence, so every machine writes the same inputs.
class Draw
{
  public:

    explicit Draw(const unsigned int seed):
      engine_{seed}
    {}

    double between(const double low, const double high)
    {
      return low + (high - low) * (static_cast<double>(engine_()) /
        static_cast<double>(std::minstd_rand::max()));
    }

    /// Evenly over the logarithm.
    double over_decades(const double low, const double high)
    {
      return low * std::exp(between(0.0, std::log(high / low)));
    }

    std::size_t below(const std::size_t count)
    {
      return engine_() % count;
    }

    bool one_in(const std::size_t count)
    {
      return below(count) == 0;
    }

  private:

    std::minstd_rand engine_;
};

double number(const std::size_t count)
{
  return static_cast<double>(count);
}

void emit_modes()
{
  const Table table {
    "AcousticModes.h",
    {"longitudinal", "tangential", "radial", "radius", "length",
      "speed_of_sound", "accepted", "transverse_root", "frequency",
      "axial_fraction", "wall_weight", "radial_mean_square", "shape"}};
  Draw draw {11};
  std::vector<AcousticMode> modes {
    {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 2, 0}, {0, 0, 1}, {1, 1, 0},
    {2, 0, 1}, {0, 2, 1}, {100, 0, 0}, {0, 100, 0}, {0, 0, 100},
    {3, 100, 100}, {101, 0, 0}, {0, 101, 0}, {0, 0, 101}};
  while (modes.size() < 60)
  {
    modes.push_back(
      AcousticMode{draw.below(8), draw.below(12), draw.below(8)});
  }
  for (const AcousticMode& mode : modes)
  {
    const double radius {draw.over_decades(0.02, 0.6)};
    const double length {draw.over_decades(0.1, 2.0)};
    const double speed {draw.between(600.0, 1700.0)};
    table.row(
      {number(mode.longitudinal), number(mode.tangential), number(mode.radial),
        radius, length, speed},
      [&]() -> std::vector<double>
      {
        const CavityMode<double> found {
          CylindricalCavity<double>{radius, length, speed}.mode(mode)};
        return {found.transverse_root(), found.frequency(),
          found.axial_fraction(), found.wall_weight(),
          found.radial_mean_square(),
          found.pressure_shape(0.7 * radius, 0.3, 0.2 * length)};
      });
  }
}

/// gamma, two radii, angle and curvature.
struct NozzleData
{
  double heat_capacity_ratio;
  double entrance_radius;
  double throat_radius;
  double half_angle;
  double throat_curvature_radius;

  static NozzleData random(Draw& draw)
  {
    const double throat {draw.over_decades(0.01, 0.4)};
    return NozzleData{
      draw.between(1.08, 1.45),
      throat * std::sqrt(draw.over_decades(1.3, 30.0)),
      throat,
      draw.between(12.0, 65.0) * degree,
      throat * draw.over_decades(0.3, 3.0)};
  }

  std::vector<double> values() const
  {
    return {heat_capacity_ratio, entrance_radius, throat_radius, half_angle,
      throat_curvature_radius};
  }

  ConvergentNozzle<double> nozzle() const
  {
    return ConvergentNozzle<double> {heat_capacity_ratio, entrance_radius,
      throat_radius, half_angle, throat_curvature_radius};
  }
};

const std::vector<std::string> nozzle_columns {
  "heat_capacity_ratio", "entrance_radius", "throat_radius", "half_angle",
  "throat_curvature_radius"};

std::vector<std::string> joined(
  std::vector<std::string> first,
  const std::vector<std::string>& second)
{
  first.insert(first.end(), second.begin(), second.end());
  return first;
}

std::vector<double> joined(
  std::vector<double> first,
  const std::vector<double>& second)
{
  first.insert(first.end(), second.begin(), second.end());
  return first;
}

void emit_nozzle()
{
  const Table table {
    "NozzleAdmittance.h",
    joined(nozzle_columns, {"angular_frequency", "speed_of_sound", "accepted",
      "entrance_mach", "length", "admittance_real", "admittance_imaginary",
      "reflection_phase", "attenuation"})};
  Draw draw {12};
  for (int i {0}; i < 80; ++i)
  {
    const NozzleData data {NozzleData::random(draw)};
    const double speed {draw.between(600.0, 1700.0)};
    // Up to waves some times shorter than the nozzle.
    const double frequency {i % 10 == 0 ? 0.0 :
      draw.over_decades(0.01, 6.0) * speed / data.entrance_radius};
    table.row(
      joined(data.values(), {frequency, speed}),
      [&]() -> std::vector<double>
      {
        const ConvergentNozzle<double> nozzle {data.nozzle()};
        const NozzleEnd<double> end {nozzle.end_condition(frequency, speed)};
        return {nozzle.entrance_mach(), nozzle.length(),
          end.admittance.real(), end.admittance.imag(), end.reflection_phase(),
          end.attenuation()};
      });
  }
}

void emit_longitudinal()
{
  const Table table {
    "NozzleAdmittance.h",
    joined(nozzle_columns, {"cylinder_length", "speed_of_sound",
      "burning_length", "half_waves", "accepted", "angular_frequency",
      "acoustic_length", "attenuation", "driving_rate", "damping_rate"})};
  Draw draw {13};
  for (int i {0}; i < 60; ++i)
  {
    const NozzleData data {NozzleData::random(draw)};
    const double cylinder {
      data.entrance_radius * draw.over_decades(1.0, 12.0)};
    const double speed {draw.between(600.0, 1700.0)};
    const double burning {
      i % 6 == 0 ? 0.0 : cylinder * draw.between(0.02, 1.05)};
    const std::size_t half_waves {1 + draw.below(3)};
    table.row(
      joined(data.values(), {cylinder, speed, burning, number(half_waves)}),
      [&]() -> std::vector<double>
      {
        const ConvergentNozzle<double> nozzle {data.nozzle()};
        const LongitudinalEnd<double> end {
          nozzle.longitudinal_end(cylinder, speed, half_waves)};
        const ModalStability<double> mode {ModalStability<double>::longitudinal(
          cylinder, speed, burning, nozzle, half_waves)};
        return {end.angular_frequency, end.acoustic_length, end.attenuation,
          mode.driving_rate(), mode.damping_rate()};
      });
  }
}

void emit_absorber()
{
  const Table table {
    "Absorber.h",
    {"opening_area", "effective_length", "volume", "density", "speed_of_sound",
      "resistance", "angular_frequency", "accepted", "resonance", "bandwidth",
      "impedance_real", "impedance_imaginary", "tuned_volume",
      "slot_resonance", "slot_bandwidth", "slot_impedance_imaginary",
      "slot_equivalent_volume", "slot_tuned_depth", "opening_length",
      "jet_resistance", "resonant_jet_resistance"}};
  Draw draw {14};
  for (int i {0}; i < 40; ++i)
  {
    const double area {draw.over_decades(1.0e-6, 1.0e-3)};
    const double length {draw.over_decades(1.0e-3, 0.1)};
    const double volume {draw.over_decades(1.0e-7, 1.0e-3)};
    const AbsorberGas<double> gas {
      draw.over_decades(0.5, 80.0), draw.between(300.0, 1700.0)};
    const double resistance {
      i % 8 == 0 ? 0.0 : draw.over_decades(10.0, 1.0e5)};
    const double frequency {draw.over_decades(500.0, 1.0e5)};
    table.row(
      {area, length, volume, gas.density, gas.speed_of_sound, resistance,
        frequency},
      [&]() -> std::vector<double>
      {
        const HelmholtzResonator<double> cavity {
          area, length, volume, gas, resistance};
        const QuarterWaveResonator<double> slot {
          area, length, gas, resistance};
        const std::complex<double> impedance {cavity.impedance(frequency)};
        return {cavity.angular_frequency(), cavity.bandwidth(),
          impedance.real(), impedance.imag(),
          HelmholtzResonator<double>::tuned(
            area, length, frequency, gas, resistance).volume(),
          slot.angular_frequency(), slot.bandwidth(),
          slot.impedance(frequency).imag(),
          slot.equivalent_helmholtz().volume(),
          QuarterWaveResonator<double>::tuned(
            area, frequency, gas, resistance).depth(),
          effective_opening_length(length, std::sqrt(area), 0.3),
          jet_resistance(1.8, gas.density, 0.01 * gas.speed_of_sound),
          resonant_jet_resistance(1.8, gas.density, 1.0e5)};
      });
  }
}

void emit_screech()
{
  const Table table {
    "Screech.h",
    {"longitudinal", "tangential", "radial", "radius", "length",
      "speed_of_sound", "mach", "heat_capacity_ratio", "burning_length",
      "admittance_real", "admittance_imaginary", "interaction_index",
      "sensitive_lag", "resonators", "opening_area", "effective_length",
      "volume", "absorber_density", "absorber_speed_of_sound", "resistance",
      "chamber_density", "accepted", "angular_frequency", "driving_rate",
      "damping_rate", "resonance", "bandwidth", "coupling",
      "first_order_real", "first_order_imaginary", "neutral_index",
      "neutral_lag", "unstable_roots", "root_real", "root_imaginary",
      "pressure_after_300_steps"}};
  Draw draw {15};
  for (int i {0}; i < 80; ++i)
  {
    // One row in twenty asks for the uniform mode or for too few resonators.
    const AcousticMode numbers {i % 20 == 19 ?
      AcousticMode{0, i % 40 == 39 ? 0u : 1u, 0} :
      AcousticMode{draw.below(3), draw.below(4), draw.below(2)}};
    const double radius {draw.over_decades(0.04, 0.5)};
    const double length {radius * draw.over_decades(0.8, 6.0)};
    const double speed {draw.between(900.0, 1700.0)};
    const ChamberFlow<double> flow {
      draw.over_decades(0.02, 0.45),
      draw.between(1.1, 1.4),
      i % 7 == 0 ? 0.0 : length * draw.between(0.05, 1.0)};
    const std::complex<double> admittance {
      i % 3 == 0 ? 0.0 : draw.between(-0.01, 0.1),
      i % 3 == 0 ? 0.0 : draw.between(-0.05, 0.2)};
    const double frequency {speed / radius};
    const CombustionResponse<double> response {
      draw.between(0.0, 3.0),
      i % 11 == 0 ? 0.0 : draw.over_decades(0.3, 12.0) / frequency};
    const std::size_t count {
      i % 20 == 19 ? 2 : (i % 2 == 0 ? 0 : 9 + draw.below(60))};
    const AbsorberGas<double> gas {
      draw.over_decades(2.0, 80.0), draw.between(500.0, 1300.0)};
    const double chamber_density {gas.density *
      std::pow(gas.speed_of_sound / speed, 2.0)};
    const double opening {count == 0 ? 1.0 : draw.over_decades(0.001, 0.1) *
      std::numbers::pi * radius * radius / number(count)};
    const double opening_length {radius * draw.over_decades(0.02, 0.3)};
    const double tuning {frequency * draw.between(1.0, 4.0)};
    const double volume {gas.speed_of_sound * gas.speed_of_sound * opening /
      (opening_length * tuning * tuning)};
    const double resistance {gas.density * opening_length * tuning *
      draw.over_decades(0.02, 1.0)};
    table.row(
      {number(numbers.longitudinal), number(numbers.tangential),
        number(numbers.radial), radius, length, speed, flow.mach,
        flow.heat_capacity_ratio, flow.burning_length, admittance.real(),
        admittance.imag(), response.interaction_index, response.sensitive_lag,
        number(count), opening, opening_length, volume, gas.density,
        gas.speed_of_sound, resistance, chamber_density},
      [&]() -> std::vector<double>
      {
        const CavityMode<double> mode {
          CylindricalCavity<double>{radius, length, speed}.mode(numbers)};
        const ModalStability<double> stability {mode, flow, admittance};
        std::optional<ModalAbsorber<double>> absorber {};
        if (count > 0)
        {
          absorber = ModalAbsorber<double>::around_the_face(
            HelmholtzResonator<double>{
              opening, opening_length, volume, gas, resistance},
            count,
            mode,
            chamber_density);
        }
        const std::complex<double> first {
          stability.first_order_change(response)};
        const NeutralResponse<double> neutral {
          stability.neutral_response(1.03 * stability.angular_frequency(), 1)};
        const std::complex<double> root {
          stability.dominant_root(response, absorber)};
        const double omega {stability.angular_frequency()};
        // A fiftieth of a radian of the fastest rate, and never longer than
        // the lag.
        const double fastest {omega + 2.0 * stability.damping_rate() +
          2.0 * stability.driving_rate() * response.interaction_index +
          (absorber ? absorber->bandwidth() + absorber->angular_frequency() +
            absorber->coupling() : 0.0)};
        const double step {response.sensitive_lag == 0.0 ? 0.02 / fastest :
          std::min(0.02 / fastest, 0.7 * response.sensitive_lag)};
        return {omega, stability.driving_rate(), stability.damping_rate(),
          absorber ? absorber->angular_frequency() : 0.0,
          absorber ? absorber->bandwidth() : 0.0,
          absorber ? absorber->coupling() : 0.0,
          first.real(), first.imag(),
          neutral.response.interaction_index, neutral.response.sensitive_lag,
          number(stability.characteristic(response, absorber)
            .roots_right_of(0.0)),
          root.real(), root.imag(),
          stability.simulate(response, absorber, 1.0, step, 300)
            .states.back()[0]};
      });
  }
}

void emit_chug()
{
  const Table table {
    "Chug.h",
    {"residence_time", "mixture_ratio", "characteristic_velocity_slope",
      "oxidizer_flow_gain", "oxidizer_inertia_time", "oxidizer_lag",
      "fuel_flow_gain", "fuel_inertia_time", "fuel_lag", "accepted",
      "oxidizer_gain", "fuel_gain", "unstable_roots", "root_real",
      "root_imaginary", "has_neutral_lag", "neutral_lag", "neutral_frequency",
      "pressure_after_300_steps", "oxidizer_flow_after_300_steps"}};
  Draw draw {16};
  for (int i {0}; i < 80; ++i)
  {
    const double residence {draw.over_decades(1.0e-4, 1.0e-2)};
    const double ratio {draw.over_decades(1.0, 40.0)};
    const double slope {draw.between(-0.2, 0.2)};
    const auto inertia = [&]()
    {
      return draw.one_in(3) ? 0.0 : residence * draw.over_decades(0.05, 8.0);
    };
    const auto lag = [&]()
    {
      return draw.one_in(6) ? 0.0 : residence * draw.over_decades(0.05, 15.0);
    };
    const double oxidizer_gain {draw.over_decades(0.2, 12.0)};
    const double oxidizer_inertia {inertia()};
    const double oxidizer_lag {lag()};
    const double fuel_gain {draw.one_in(6) ? 0.0 :
      draw.over_decades(0.2, 12.0)};
    const double fuel_inertia {i % 9 == 0 ? oxidizer_inertia : inertia()};
    const double fuel_lag {i % 9 == 0 ? oxidizer_lag : lag()};
    table.row(
      {residence, ratio, slope, oxidizer_gain, oxidizer_inertia, oxidizer_lag,
        fuel_gain, fuel_inertia, fuel_lag},
      [&]() -> std::vector<double>
      {
        const ChugModel<double> model {
          residence,
          ratio,
          slope,
          PropellantLoop<double>{oxidizer_gain, oxidizer_inertia, oxidizer_lag},
          PropellantLoop<double>{fuel_gain, fuel_inertia, fuel_lag}};
        const std::complex<double> root {model.dominant_root()};
        std::optional<NeutralLag<double>> neutral {};
        if (model.oxidizer_gain() >= 0.0 && model.fuel_gain() >= 0.0)
        {
          neutral = model.neutral_common_lag();
        }
        const std::array<double, 3> end {
          model.simulate(1.0, 0.003 * residence, 300).states.back()};
        return {model.oxidizer_gain(), model.fuel_gain(),
          number(model.unstable_root_count()), root.real(), root.imag(),
          neutral ? 1.0 : 0.0,
          neutral ? neutral->combustion_lag : 0.0,
          neutral ? neutral->angular_frequency : 0.0,
          end[0], end[1]};
      });
  }
}

void emit_delay()
{
  const Table table {
    "DelayCharacteristic.h",
    {"p0", "p1", "p2", "p3", "p4", "delay_1", "a0", "a1", "a2", "delay_2",
      "b0", "b1", "b2", "line", "accepted", "root_radius",
      "roots_right_of_zero", "roots_right_of_line", "root_real",
      "root_imaginary"}};
  Draw draw {17};
  for (int i {0}; i < 80; ++i)
  {
    std::vector<double> undelayed(5, 0.0);
    const std::size_t degree {1 + draw.below(4)};
    for (std::size_t k {0}; k < degree; ++k)
    {
      undelayed[k] = draw.between(-6.0, 6.0);
    }
    undelayed[degree] = draw.between(0.3, 2.0) * (draw.one_in(4) ? -1.0 : 1.0);
    std::vector<double> first(3, 0.0);
    std::vector<double> second(3, 0.0);
    for (std::size_t k {0}; k < 3 && k < degree; ++k)
    {
      first[k] = draw.between(-3.0, 3.0);
      second[k] = i % 3 == 0 ? 0.0 : draw.between(-3.0, 3.0);
    }
    const double first_delay {draw.over_decades(0.05, 20.0)};
    const double second_delay {draw.one_in(4) ? 0.0 : draw.between(0.0, 5.0)};
    std::vector<double> inputs {undelayed};
    inputs.push_back(first_delay);
    inputs.insert(inputs.end(), first.begin(), first.end());
    inputs.push_back(second_delay);
    inputs.insert(inputs.end(), second.begin(), second.end());
    // Not many delays to the left, where the roots lie without number.
    const double line {-0.5 / std::max(first_delay, 1.0)};
    inputs.push_back(line);
    table.row(
      inputs,
      [&]() -> std::vector<double>
      {
        const DelayCharacteristic<double> function {
          undelayed,
          {{first_delay, first}, {second_delay, second}}};
        const std::complex<double> root {function.dominant_root()};
        return {function.root_radius(),
          number(function.roots_right_of(0.0)),
          number(function.roots_right_of(line)),
          root.real(), root.imag()};
      });
  }
}

const std::vector<std::pair<std::string, std::function<void()>>> tables {
  {"modes", emit_modes},
  {"nozzle", emit_nozzle},
  {"longitudinal", emit_longitudinal},
  {"absorber", emit_absorber},
  {"screech", emit_screech},
  {"chug", emit_chug},
  {"delay", emit_delay}};

} // namespace

int main(int argument_count, char** arguments)
{
  const std::string name {argument_count == 2 ? arguments[1] : ""};
  for (const auto& [table, emit] : tables)
  {
    if (name == "list")
    {
      std::printf("%s\n", table.c_str());
    }
    else if (name == table)
    {
      emit();
      return 0;
    }
  }
  if (name != "list")
  {
    std::fprintf(stderr, "usage: %s list | <table>\n", arguments[0]);
    return 1;
  }
  return 0;
}
