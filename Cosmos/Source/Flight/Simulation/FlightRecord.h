//------------------------------------------------------------------------------
/// \file FlightRecord.h
/// \brief What a flight leaves behind: samples on the host, a summary
///   everywhere.
///
/// Rust twin: cosmos_flight::simulation::record.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_FLIGHT_RECORD_H
#define FLIGHT_SIMULATION_FLIGHT_RECORD_H

#include "Flight/Guidance/NavigationState.h"
#include "Flight/Simulation/FlightControl.h"

#include <cmath>
#include <concepts>
#include <type_traits>
#include <vector>

namespace Flight
{
namespace Simulation
{

/// The flight at the start of one control period, under the commands of that
/// period.
template <std::floating_point Field, int N>
struct FlightSample
{
  VehicleState<Field, N> state;
  /// What guidance was told.
  Guidance::NavigationState<Field> navigation;
  FlightCommand<Field> command;
  EffectorCommand<Field> effectors;
  /// kg.
  Field mass;
  /// The centre of mass, inertial components, m and m/s, without errors.
  Vector3<Field> position;
  Vector3<Field> velocity;
  Atmosphere::AerodynamicAngles<Field> aerodynamic_angles;
  /// Of all engines, N, body components.
  Vector3<Field> thrust;
  /// kg/s.
  Field mass_flow;
  /// Force of engines and air over the mass, m/s^2, body components: what an
  /// accelerometer reads.
  Vector3<Field> specific_force;
  /// The greatest along the vehicle, N m.
  Field bending_moment;
  /// Where, m.
  Field bending_moment_station;
  /// At the stagnation point when its skin radiates as much as it receives,
  /// W/m^2.
  Field heat_flux;
  bool slosh_is_held;
};

/// Keeps nothing. A recorder gets record(sample) at the start of every control
/// period.
struct NoRecorder
{
  template <std::floating_point Field, int N>
  COSMOS_HOST_DEVICE void record(const FlightSample<Field, N>&)
  {
  }
};

/// Keeps every k-th sample. Host only.
template <std::floating_point Field, int N>
class TimeHistory
{
  public:

    /// `every` control periods; zero and less count as one.
    explicit TimeHistory(const int every):
      every_{every < 1 ? 1 : every},
      seen_{0},
      samples_{}
    {}

    // fly_phase calls every recorder from functions marked for both sides.
    COSMOS_HOST_DEVICE void record(const FlightSample<Field, N>& sample)
    {
#if !defined(__CUDA_ARCH__)
      if (seen_ % every_ == 0)
      {
        samples_.push_back(sample);
      }
      ++seen_;
#else
      static_cast<void>(sample);
#endif
    }

    const std::vector<FlightSample<Field, N>>& samples() const
    {
      return samples_;
    }

  private:

    int every_;
    int seen_;
    std::vector<FlightSample<Field, N>> samples_;
};

/// The greatest value of a quantity and when it occurred.
template <std::floating_point Field = double>
struct Peak
{
  Field value;
  /// Mission time, s.
  Field time;

  COSMOS_HOST_DEVICE static Peak none()
  {
    return Peak {static_cast<Field>(0), static_cast<Field>(0)};
  }

  COSMOS_HOST_DEVICE bool update(const Field new_value, const Field new_time)
  {
    const bool is_greater {new_value > value};
    if (is_greater)
    {
      value = new_value;
      time = new_time;
    }
    return is_greater;
  }
};

/// Peaks and integrals of a flight. It goes from phase to phase like the state.
/// Peaks are taken at the control periods; altitude starts from zero.
template <std::floating_point Field = double>
struct FlightSummary
{
  /// Pa.
  Peak<Field> dynamic_pressure;
  Peak<Field> mach;
  /// Force of engines and air over the mass, m/s^2: along the axis and across.
  Peak<Field> axial_specific_force;
  Peak<Field> lateral_specific_force;
  /// W/m^2.
  Peak<Field> heat_flux;
  /// N m.
  Peak<Field> bending_moment;
  /// m, of the bending moment above.
  Field bending_moment_station;
  /// N m, the greatest at each load station.
  Field bending_moment_envelope[LOAD_STATION_CAPACITY];
  /// m.
  Peak<Field> altitude;
  /// J/m^2, by the trapezoidal rule over the control periods.
  Field heat_load;
  /// kg.
  Field propellant_used;
  /// N m s: magnitude of the couple of the jets over time.
  Field jet_impulse;
  /// s, during which some slosh mass was held because the slosh model did not
  /// describe its liquid.
  Field slosh_held_time;
  /// s, in air above the last altitude of the atmosphere's table.
  Field extrapolated_atmosphere_time;
  /// The last sample, for the trapezoids.
  bool has_last_heat_flux_;
  Peak<Field> last_heat_flux_;

  /// Before the flight.
  COSMOS_HOST_DEVICE static FlightSummary make()
  {
    return FlightSummary {};
  }

  /// Takes one sample in, with the moments at all load stations, N m.
  template <int N>
  COSMOS_HOST_DEVICE void add_sample(
    const FlightSample<Field, N>& sample,
    const Field (&bending_moments)[LOAD_STATION_CAPACITY])
  {
    const Field now {sample.state.time};
    const Vector3<Field>& force {sample.specific_force};
    dynamic_pressure.update(sample.navigation.dynamic_pressure, now);
    mach.update(sample.navigation.mach, now);
    altitude.update(sample.navigation.altitude, now);
    axial_specific_force.update(std::abs(force[0]), now);
    lateral_specific_force.update(
      std::sqrt(force[1] * force[1] + force[2] * force[2]), now);
    heat_flux.update(sample.heat_flux, now);
    if (bending_moment.update(sample.bending_moment, now))
    {
      bending_moment_station = sample.bending_moment_station;
    }
    for (int j {0}; j < LOAD_STATION_CAPACITY; ++j)
    {
      bending_moment_envelope[j] = Aerodynamics::maximum(
        bending_moment_envelope[j], bending_moments[j]);
    }
    if (has_last_heat_flux_)
    {
      heat_load += static_cast<Field>(0.5) *
        (last_heat_flux_.value + sample.heat_flux) *
        (now - last_heat_flux_.time);
    }
    has_last_heat_flux_ = true;
    last_heat_flux_ = Peak<Field> {sample.heat_flux, now};
  }
};

static_assert(std::is_trivially_copyable_v<FlightSample<double, 3>>);
static_assert(std::is_aggregate_v<FlightSample<double, 3>>);
static_assert(std::is_trivially_copyable_v<FlightSummary<double>>);
static_assert(std::is_aggregate_v<FlightSummary<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_FLIGHT_RECORD_H
