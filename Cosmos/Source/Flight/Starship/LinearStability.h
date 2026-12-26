//------------------------------------------------------------------------------
/// \file LinearStability.h
/// \brief Small motions of a flight vehicle in its pitch plane under steady
///   thrust, and the margins of its attitude loop.
///
/// The matrices are read from the same FlightVehicle that flies, so shapes,
/// slosh masses and geometric stiffness are those of the simulation.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 10.
/// Rust twin: cosmos_flight::starship::linear_stability.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_LINEAR_STABILITY_H
#define FLIGHT_STARSHIP_LINEAR_STABILITY_H

#include "Aerodynamics/AxialForce.h"
#include "Aerodynamics/Environment.h"
#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/AttitudeControl/QuaternionFeedback.h"
#include "Dynamics/AttitudeControl/SecondOrderFilter.h"
#include "Dynamics/AttitudeControl/TransferFunction.h"
#include "Dynamics/Gimbal/GimbalActuator.h"
#include "Flight/Simulation/FlightControl.h"
#include "Flight/Simulation/FlightVehicle.h"
#include "Flight/Starship/AerodynamicShape.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/StarshipError.h"
#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/LinearAlgebra/SymmetricEigen.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Flight
{
namespace Starship
{

using Dynamics::AttitudeControl::Complex;
using Dynamics::AttitudeControl::SecondOrderFilter;
using Numerical::LinearAlgebra::DenseMatrix;
using Simulation::FlightVehicle;

/// Change of the angle of attack from which slopes are taken, rad.
inline constexpr double ANGLE_STEP {1.0e-3};
/// Points at which a loop gain is sampled between two decades below one rad/s
/// and two above. A mode with half a percent of damping spans ten of them.
inline constexpr int FREQUENCY_SAMPLES {4000};

/// What the engines do and what is in the tanks at one instant.
template <std::floating_point Field = double>
struct Loading
{
  /// Of each tank of the vehicle, kg. A mass outside the table of a tank counts
  /// as the nearest end.
  std::vector<Field> tank_masses;
  /// Of all engines, N.
  Field thrust;
  /// Of the engines that turn, N.
  Field gimballed_thrust;
  /// N.
  Field drag;
};

/// The air at one instant.
template <std::floating_point Field = double>
struct AirStream
{
  /// Positive, m/s.
  Field speed;
  AerodynamicEnvironment<Field> environment;
};

namespace Details
{

/// One part of the outer surface: slopes of its load with the angle of attack
/// about the point of the axis at `station`.
template <std::floating_point Field, int N>
struct AerodynamicElement
{
  BeamSection<Field, N> section;
  Field station;
  /// Along z, N/rad.
  Field force_slope;
  /// About y, N m/rad.
  Field moment_slope;
};

/// Every strip, face and surface in the stream along the axis, surfaces
/// undeflected.
template <std::floating_point Field, int N>
std::vector<AerodynamicElement<Field, N>> aerodynamic_elements(
  const FlightVehicle<Field, N>& vehicle,
  const AirStream<Field>& air)
{
  const auto& shape = vehicle.aerodynamics;
  const auto& body = shape.body;
  const auto& environment = air.environment;
  const Field step {static_cast<Field>(ANGLE_STEP)};
  const Field two {static_cast<Field>(2)};
  std::vector<AerodynamicElement<Field, N>> all;
  // The load of a positive angle of attack less that of a negative one, so
  // terms quadratic in the angle cancel.
  const auto add = [&](
    const BeamSection<Field, N>& section,
    const Field station,
    const auto& load)
  {
    const auto at = [&](const Field angle)
    {
      return load(Vector3<Field> {{
        air.speed * std::cos(angle),
        static_cast<Field>(0),
        air.speed * std::sin(angle)}});
    };
    const AerodynamicLoad<Field> plus {at(step)};
    const AerodynamicLoad<Field> minus {at(-step)};
    all.push_back(AerodynamicElement<Field, N> {
      section,
      station,
      (plus.force[2] - minus.force[2]) / (two * step),
      (plus.moment[1] - minus.moment[1]) / (two * step)});
  };
  for (int k {0}; k < shape.strip_count; ++k)
  {
    const auto& strip = shape.strips[k];
    add(strip.section, strip.strip.station, [&](const Vector3<Field>& velocity)
    {
      return body.strip_load(
        strip.strip, Aerodynamics::LocalFlow<Field>::uniform(velocity),
        environment);
    });
  }
  for (int k {0}; k < shape.end_face_count; ++k)
  {
    const auto& end = shape.end_faces[k];
    add(end.section, end.face.station, [&](const Vector3<Field>& velocity)
    {
      return body.end_face_load(
        end.face, velocity, Aerodynamics::EngineExhaust<Field>::none(),
        environment);
    });
  }
  for (int k {0}; k < shape.surface_count; ++k)
  {
    const auto& surface = shape.surfaces[k];
    const Field station {surface.section.station};
    add(surface.section, station, [&](const Vector3<Field>& velocity)
    {
      return surface_load(
        body, surface.geometry, static_cast<Field>(0), velocity, environment)
          .about_origin(-station);
    });
  }
  return all;
}

/// The solution of a complex system and the determinant of its matrix.
template <std::floating_point Field>
struct Elimination
{
  std::vector<Complex<Field>> solution;
  Complex<Field> determinant;
};

/// Gauss elimination with partial pivoting.
template <std::floating_point Field>
Elimination<Field> eliminated(
  std::vector<std::vector<Complex<Field>>> matrix,
  std::vector<Complex<Field>> right)
{
  const std::size_t size {right.size()};
  const Field zero {static_cast<Field>(0)};
  Complex<Field> determinant {static_cast<Field>(1), zero};
  for (std::size_t k {0}; k < size; ++k)
  {
    std::size_t pivot {k};
    for (std::size_t i {k + 1}; i < size; ++i)
    {
      if (matrix[i][k].magnitude() > matrix[pivot][k].magnitude())
      {
        pivot = i;
      }
    }
    if (pivot != k)
    {
      std::swap(matrix[pivot], matrix[k]);
      std::swap(right[pivot], right[k]);
      determinant = Complex<Field> {zero, zero} - determinant;
    }
    determinant = determinant * matrix[k][k];
    for (std::size_t i {k + 1}; i < size; ++i)
    {
      const Complex<Field> factor {matrix[i][k] / matrix[k][k]};
      for (std::size_t j {k}; j < size; ++j)
      {
        matrix[i][j] = matrix[i][j] - factor * matrix[k][j];
      }
      right[i] = right[i] - factor * right[k];
    }
  }
  for (std::size_t k {size}; k > 0; --k)
  {
    Complex<Field> sum {right[k - 1]};
    for (std::size_t j {k}; j < size; ++j)
    {
      sum = sum - matrix[k - 1][j] * right[j];
    }
    right[k - 1] = sum / matrix[k - 1][k - 1];
  }
  return Elimination<Field> {std::move(right), determinant};
}

/// The values of a generalized symmetric problem, ascending.
template <std::floating_point Field>
std::vector<Field> eigenvalues(
  const DenseMatrix<Field>& stiffness,
  const DenseMatrix<Field>& mass)
{
  try
  {
    return Numerical::LinearAlgebra::
      generalized_symmetric_eigen_decomposition(stiffness, mass).values;
  }
  catch (const std::exception&)
  {
    throw StarshipException {StarshipError::NoModes};
  }
}

} // namespace Details

/// The linear equations of the pitch plane: note, equations (10.1) to (10.6).
///
/// Unknowns are the acceleration of O along z that an accelerometer would feel,
/// the pitch angle, and the coordinates that move in the plane.
template <std::floating_point Field = double>
class PitchPlane
{
  public:

    /// The vehicle at one instant. `air` is empty on the pad and in vacuum.
    /// \throws StarshipException.
    template <int N>
    PitchPlane(
      const FlightVehicle<Field, N>& vehicle,
      const Loading<Field>& loading,
      const std::optional<AirStream<Field>>& air):
      speed_{air.has_value() ? std::optional {air->speed} : std::nullopt}
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      if (loading.tank_masses.size() !=
          static_cast<std::size_t>(vehicle.tank_count) ||
        !(loading.gimballed_thrust > zero) ||
        !(loading.thrust >= loading.gimballed_thrust) ||
        (speed_.has_value() && !(*speed_ > zero && std::isfinite(*speed_))))
      {
        throw StarshipException {StarshipError::InvalidLoading};
      }
      auto integrals = vehicle.structure_integrals;
      Field geometric[N][N];
      for (int i {0}; i < N; ++i)
      {
        for (int j {0}; j < N; ++j)
        {
          geometric[i][j] = vehicle.structure_geometric_stiffness[i][j];
        }
      }
      struct Spring
      {
        int coordinate;
        Field stiffness;
        Field viscous;
        Field baffle;
      };
      std::vector<Spring> springs;
      for (int k {0}; k < vehicle.tank_count; ++k)
      {
        const auto& tank = vehicle.tanks[k];
        const auto place =
          tank.locate(loading.tank_masses[static_cast<std::size_t>(k)]);
        const auto& lower = tank.knots[place.index];
        const auto& upper = tank.knots[place.index + 1];
        const auto blend = [&place](const Field a, const Field b)
        {
          return a + place.fraction * (b - a);
        };
        integrals =
          integrals.add(lower.integrals.blend(upper.integrals, place.fraction));
        for (int i {0}; i < N; ++i)
        {
          for (int j {0}; j < N; ++j)
          {
            geometric[i][j] = geometric[i][j] + blend(
              lower.geometric_stiffness[i][j], upper.geometric_stiffness[i][j]);
          }
        }
        if (tank.has_slosh)
        {
          springs.push_back(Spring {
            tank.slosh.z,
            blend(lower.slosh_stiffness_per_acceleration,
              upper.slosh_stiffness_per_acceleration),
            blend(lower.viscous_damping, upper.viscous_damping),
            blend(lower.baffle_damping, upper.baffle_damping)});
        }
      }
      // The coordinates that move something along z: bending in this plane and
      // slosh. The axial mode is left out; the heat shield couples it weakly.
      std::vector<int> in_plane;
      for (int i {0}; i < N; ++i)
      {
        const bool sloshes {std::any_of(
          springs.begin(), springs.end(),
          [i](const Spring& spring) { return spring.coordinate == i; })};
        if (vehicle.sensor_section.slope_z[i] != zero || sloshes)
        {
          in_plane.push_back(i);
        }
      }
      const std::size_t count {in_plane.size()};
      const std::size_t size {count + 2};
      const Field acceleration {
        (loading.thrust - loading.drag) / integrals.mass};
      if (!(acceleration > zero))
      {
        throw StarshipException {StarshipError::InvalidLoading};
      }
      axial_acceleration_ = acceleration;
      mass_ = DenseMatrix<Field>::zeros(size, size);
      damping_ = DenseMatrix<Field>::zeros(size, size);
      elastic_ = DenseMatrix<Field>::zeros(size, size);
      stiffness_ = DenseMatrix<Field>::zeros(size, size);
      mass_.set(0, 0, integrals.mass);
      mass_.set(0, 1, -integrals.first_moment[0]);
      mass_.set(1, 0, -integrals.first_moment[0]);
      mass_.set(1, 1, integrals.inertia[1][1]);
      for (std::size_t k {0}; k < count; ++k)
      {
        const int i {in_plane[k]};
        const std::size_t row {k + 2};
        const Field translation {integrals.translation_coupling[i][2]};
        const Field rotation {integrals.rotation_coupling[i][1]};
        mass_.set(0, row, translation);
        mass_.set(row, 0, translation);
        mass_.set(1, row, rotation);
        mass_.set(row, 1, rotation);
        stiffness_.set(1, row, acceleration * translation);
        for (std::size_t m {0}; m < count; ++m)
        {
          const int j {in_plane[m]};
          const std::size_t column {m + 2};
          mass_.set(row, column, integrals.modal_mass[i][j]);
          damping_.set(row, column, vehicle.structural_model.damping[i][j]);
          const Field structure {vehicle.structural_model.stiffness[i][j]};
          elastic_.set(row, column, structure);
          stiffness_.set(
            row, column, structure - acceleration * geometric[i][j]);
        }
        for (const Spring& spring : springs)
        {
          if (spring.coordinate == i)
          {
            const Field root {std::sqrt(acceleration)};
            stiffness_.add_to(row, row, spring.stiffness * acceleration);
            damping_.add_to(
              row, row,
              spring.viscous * std::sqrt(root) + spring.baffle * root);
          }
        }
      }

      // The engines: equations (10.4) and (10.5).
      control_.assign(size, zero);
      if (vehicle.engine_section_count > 0)
      {
        const auto& first = vehicle.engine_sections[0];
        const auto& section = first.section;
        // What a unit of lateral force there does to each equation.
        std::vector<Field> lever {one, -section.station};
        for (const int i : in_plane)
        {
          lever.push_back(section.lateral_z[i]);
        }
        for (std::size_t m {0}; m < count; ++m)
        {
          const int j {in_plane[m]};
          const std::size_t column {m + 2};
          stiffness_.add_to(
            1, column, -(loading.thrust * section.lateral_z[j]));
          for (std::size_t row {0}; row < size; ++row)
          {
            stiffness_.add_to(
              row, column,
              -(loading.thrust * section.slope_z[j] * lever[row]));
          }
          for (std::size_t k {0}; k < count; ++k)
          {
            stiffness_.add_to(
              k + 2, column,
              loading.thrust * first.slope_products[in_plane[k]][j]);
          }
        }
        for (std::size_t row {0}; row < size; ++row)
        {
          control_[row] = -(loading.gimballed_thrust * lever[row]);
        }
      }

      // The air: equation (10.6).
      aerodynamic_.assign(size, zero);
      if (air.has_value() && vehicle.has_aerodynamics)
      {
        for (const auto& element : Details::aerodynamic_elements(vehicle, *air))
        {
          std::vector<Field> lever {one, -element.station};
          std::vector<Field> turn {zero, one};
          for (const int i : in_plane)
          {
            lever.push_back(element.section.lateral_z[i]);
            turn.push_back(-element.section.slope_z[i]);
          }
          for (std::size_t row {0}; row < size; ++row)
          {
            const Field force {element.force_slope * lever[row] +
              element.moment_slope * turn[row]};
            aerodynamic_[row] = aerodynamic_[row] + force;
            for (std::size_t column {2}; column < size; ++column)
            {
              stiffness_.add_to(row, column, -(force * turn[column]));
            }
          }
        }
      }
      sensor_ = {zero, zero};
      for (const int i : in_plane)
      {
        sensor_.push_back(vehicle.sensor_section.slope_z[i]);
      }
    }

    /// Number of equations.
    std::size_t size() const { return control_.size(); }

    bool is_in_air() const { return speed_.has_value(); }

    /// m/s^2.
    Field axial_acceleration() const { return axial_acceleration_; }

    /// Station of the centre of mass, m.
    Field center_of_mass() const
    {
      return -mass_.get(0, 1) / mass_.get(0, 0);
    }

    /// About the centre of mass, kg m^2.
    Field inertia() const
    {
      const Field arm {center_of_mass()};
      return mass_.get(1, 1) - mass_.get(0, 0) * arm * arm;
    }

    /// Side force per rad of angle of attack, N, and the station where it acts,
    /// m: the centre of pressure for small angles.
    std::pair<Field, Field> normal_force_slope() const
    {
      const Field force {-aerodynamic_[0]};
      return {force, aerodynamic_[1] / force};
    }

    /// Pitch acceleration per rad of angle of attack, 1/s^2; positive if the
    /// air turns the vehicle farther.
    Field aerodynamic_instability() const
    {
      return (aerodynamic_[1] + center_of_mass() * aerodynamic_[0]) / inertia();
    }

    /// Pitch acceleration per rad of gimbal deflection against it, 1/s^2.
    Field control_effectiveness() const
    {
      return -(control_[1] + center_of_mass() * control_[0]) / inertia();
    }

    /// Angular frequencies of the free vehicle in the assumed shapes, liquid
    /// frozen, no thrust, rad/s, ascending. The first two are those of rigid
    /// motion: zero but for rounding.
    /// \throws StarshipException.
    std::vector<Field> free_angular_frequencies() const
    {
      const Field zero {static_cast<Field>(0)};
      std::vector<std::size_t> elastic;
      for (std::size_t i {0}; i < size(); ++i)
      {
        if (i < 2 || elastic_.get(i, i) > zero)
        {
          elastic.push_back(i);
        }
      }
      const auto part = [&elastic](const DenseMatrix<Field>& matrix)
      {
        auto small = DenseMatrix<Field>::zeros(elastic.size(), elastic.size());
        for (std::size_t i {0}; i < elastic.size(); ++i)
        {
          for (std::size_t j {0}; j < elastic.size(); ++j)
          {
            small.set(i, j, matrix.get(elastic[i], elastic[j]));
          }
        }
        return small;
      };
      std::vector<Field> values {
        Details::eigenvalues(part(elastic_), part(mass_))};
      for (Field& value : values)
      {
        value = std::sqrt(std::max(value, zero));
      }
      return values;
    }

    /// `-theta_m / delta` at an angular frequency in rad/s: the attitude that
    /// the sensor sees per rad of deflection, with the sign of negative
    /// feedback.
    Complex<Field> attitude_response(const Field angular_frequency) const
    {
      return sensed_attitude(
        Complex<Field>::from_angular_frequency(angular_frequency)).first;
    }

    /// The same at any `s`, and the determinant of the equations.
    std::pair<Complex<Field>, Complex<Field>> sensed_attitude(
      const Complex<Field>& s) const
    {
      const Field zero {static_cast<Field>(0)};
      std::vector<Complex<Field>> right;
      for (const Field value : control_)
      {
        right.push_back(Complex<Field> {value, zero});
      }
      const auto result = Details::eliminated(matrix_at(s), std::move(right));
      Complex<Field> measured {zero, zero};
      for (std::size_t i {1}; i < size(); ++i)
      {
        const Field weight {i == 1 ? static_cast<Field>(1) : -sensor_[i]};
        measured =
          measured + Complex<Field> {weight, zero} * result.solution[i];
      }
      return {Complex<Field> {zero, zero} - measured, result.determinant};
    }

  private:

    /// The matrix of the equations at `s` with the columns of (10.1).
    std::vector<std::vector<Complex<Field>>> matrix_at(
      const Complex<Field>& s) const
    {
      const Field zero {static_cast<Field>(0)};
      const auto real = [zero](const Field x)
      {
        return Complex<Field> {x, zero};
      };
      std::vector<std::vector<Complex<Field>>> matrix(
        size(), std::vector<Complex<Field>>(size(), real(zero)));
      for (std::size_t i {0}; i < size(); ++i)
      {
        // alpha = theta + (a_z - a theta) / (s V)
        matrix[i][0] = real(mass_.get(i, 0));
        if (speed_.has_value())
        {
          matrix[i][0] =
            matrix[i][0] - real(aerodynamic_[i]) / (real(*speed_) * s);
        }
        for (std::size_t j {1}; j < size(); ++j)
        {
          matrix[i][j] = real(mass_.get(i, j)) * s * s +
            real(damping_.get(i, j)) * s + real(stiffness_.get(i, j));
        }
        if (speed_.has_value())
        {
          matrix[i][1] = matrix[i][1] - real(aerodynamic_[i]) *
            (real(static_cast<Field>(1)) -
              real(axial_acceleration_) / (real(*speed_) * s));
        }
      }
      return matrix;
    }

    static DenseMatrix<Field> empty_matrix()
    {
      return DenseMatrix<Field>::zeros(1, 1);
    }

    /// Over O along z, pitch, coordinates; the coordinates' units.
    DenseMatrix<Field> mass_ {empty_matrix()};
    DenseMatrix<Field> damping_ {empty_matrix()};
    /// Of the coordinates alone, without any acceleration.
    DenseMatrix<Field> elastic_ {empty_matrix()};
    /// All that is proportional to pitch or the coordinates, in flight.
    DenseMatrix<Field> stiffness_ {empty_matrix()};
    /// Per unit of angle of attack.
    std::vector<Field> aerodynamic_;
    /// Per rad of gimbal deflection.
    std::vector<Field> control_;
    /// Slope at the sensor per unit coordinate; zero for the rigid ones.
    std::vector<Field> sensor_;
    Field axial_acceleration_ {};
    /// Empty at rest.
    std::optional<Field> speed_;
};

/// The highest angular frequency of the free vehicle with these masses in its
/// tanks (kg), rad/s: bending in both planes and along the axis, with all six
/// rigid motions, equation (10.7). Drained tanks give the highest.
///
/// The classical Runge-Kutta method follows it for steps below 2.8 over this
/// number.
/// \throws StarshipException.
template <std::floating_point Field, int N>
Field highest_angular_frequency(
  const FlightVehicle<Field, N>& vehicle,
  const std::vector<Field>& tank_masses)
{
  const Field zero {static_cast<Field>(0)};
  if (tank_masses.size() != static_cast<std::size_t>(vehicle.tank_count))
  {
    throw StarshipException {StarshipError::InvalidLoading};
  }
  auto integrals = vehicle.structure_integrals;
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    const auto& tank = vehicle.tanks[k];
    const auto place = tank.locate(tank_masses[static_cast<std::size_t>(k)]);
    integrals = integrals.add(tank.knots[place.index].integrals.blend(
      tank.knots[place.index + 1].integrals, place.fraction));
  }
  std::vector<int> elastic;
  for (int i {0}; i < N; ++i)
  {
    if (vehicle.structural_model.stiffness[i][i] > zero)
    {
      elastic.push_back(i);
    }
  }
  const std::size_t size {6 + elastic.size()};
  auto mass = DenseMatrix<Field>::zeros(size, size);
  auto stiffness = DenseMatrix<Field>::zeros(size, size);
  const auto set_pair = [&mass](
    const std::size_t row,
    const std::size_t column,
    const Field value)
  {
    mass.set(row, column, value);
    mass.set(column, row, value);
  };
  for (int i {0}; i < 3; ++i)
  {
    const auto r = static_cast<std::size_t>(i);
    mass.set(r, r, integrals.mass);
    for (int j {0}; j < 3; ++j)
    {
      mass.set(3 + r, 3 + static_cast<std::size_t>(j), integrals.inertia[i][j]);
    }
    // e_i x s, the velocity that a unit of rotation gives the mass.
    const int next {(i + 1) % 3};
    const int last {(i + 2) % 3};
    set_pair(
      static_cast<std::size_t>(next), 3 + r, -integrals.first_moment[last]);
    set_pair(
      static_cast<std::size_t>(last), 3 + r, integrals.first_moment[next]);
  }
  for (std::size_t k {0}; k < elastic.size(); ++k)
  {
    const int i {elastic[k]};
    const std::size_t row {6 + k};
    for (int axis {0}; axis < 3; ++axis)
    {
      const auto rigid = static_cast<std::size_t>(axis);
      set_pair(row, rigid, integrals.translation_coupling[i][axis]);
      set_pair(row, 3 + rigid, integrals.rotation_coupling[i][axis]);
    }
    for (std::size_t m {0}; m < elastic.size(); ++m)
    {
      const int j {elastic[m]};
      mass.set(row, 6 + m, integrals.modal_mass[i][j]);
      stiffness.set(row, 6 + m, vehicle.structural_model.stiffness[i][j]);
    }
  }
  return std::sqrt(Details::eigenvalues(stiffness, mass).back());
}

/// The attitude controller as the linear analysis sees it.
template <std::floating_point Field = double>
struct ControlDesign
{
  /// Of the rigid vehicle in the closed loop, rad/s.
  Field natural_frequency;
  Field damping_ratio;
  /// On the commanded deflection.
  std::vector<SecondOrderFilter<Field>> filters;
  Dynamics::Gimbal::GimbalActuator<Field> actuator;
  /// From the measurement to the command, s.
  Field delay;

  /// The design of one phase with the actuator of the estimates. `sample_time`
  /// is that of the autopilot, s: the command waits one and a half samples, one
  /// for the computation and half for the hold.
  /// \throws std::invalid_argument.
  static ControlDesign make(
    const ControlData<Field>& data,
    const UnpublishedData<Field>& unpublished,
    const Field sample_time)
  {
    const auto is_positive = [](const Field x)
    {
      return x > static_cast<Field>(0) && std::isfinite(x);
    };
    if (!is_positive(data.natural_frequency) ||
      !is_positive(data.damping_ratio))
    {
      throw std::invalid_argument(
        "Natural frequency and damping ratio must be positive and finite");
    }
    return ControlDesign {
      data.natural_frequency,
      data.damping_ratio,
      {SecondOrderFilter<Field>::low_pass(
        data.low_pass_frequency, data.low_pass_damping, sample_time)},
      Dynamics::Gimbal::GimbalActuator<Field>::make(
        unpublished.gimbal_natural_frequency,
        unpublished.gimbal_damping_ratio,
        unpublished.gimbal_angle_limit,
        unpublished.gimbal_rate_limit),
      static_cast<Field>(1.5) * sample_time};
  }
};

/// The same design for the simulation, on all three axes. The largest angular
/// velocity (rad/s) and acceleration (rad/s^2) that the error may ask for are
/// limits of the mission, not of the loop.
/// \throws std::invalid_argument.
template <std::floating_point Field>
Simulation::AttitudeController<Field> attitude_controller(
  const ControlData<Field>& data,
  const Field sample_time,
  const Vector3<Field>& largest_angular_velocity,
  const Vector3<Field>& largest_angular_acceleration)
{
  const auto same = [](const Field value)
  {
    return Vector3<Field> {{value, value, value}};
  };
  auto controller = Simulation::AttitudeController<Field>::without_filters(
    Dynamics::AttitudeControl::QuaternionFeedback<Field>::make(
      same(data.natural_frequency), same(data.damping_ratio),
      largest_angular_velocity, largest_angular_acceleration));
  const auto filter = SecondOrderFilter<Field>::low_pass(
    data.low_pass_frequency, data.low_pass_damping, sample_time);
  for (int axis {0}; axis < 3; ++axis)
  {
    controller.set_filter(axis, 0, filter);
  }
  return controller;
}

/// How far a loop is from instability.
template <std::floating_point Field = double>
struct StabilityMargins
{
  /// Ascending in frequency.
  std::vector<Dynamics::AttitudeControl::GainCrossing<Field>> gain_crossings;
  /// Ascending in frequency.
  std::vector<Dynamics::AttitudeControl::PhaseCrossing<Field>> phase_crossings;
  /// Of the closed loop, in the right half of the plane. All poles count if the
  /// loop has a number that is not finite: it is not known to be stable.
  int unstable_poles;

  /// The smallest phase, either way, that takes the loop to -1, rad.
  std::optional<Field> phase_margin() const
  {
    std::optional<Field> least;
    for (const auto& crossing : gain_crossings)
    {
      const Field margin {std::abs(crossing.phase_margin)};
      least = least.has_value() ? std::min(*least, margin) : margin;
    }
    return least;
  }

  /// The least factor above one, and the least reduction, by which the gain may
  /// change before the loop reaches -1. Empty where there is no such factor.
  std::pair<std::optional<Field>, std::optional<Field>> gain_margins() const
  {
    const Field one {static_cast<Field>(1)};
    std::optional<Field> up;
    std::optional<Field> down;
    for (const auto& crossing : phase_crossings)
    {
      const Field magnitude {crossing.magnitude};
      if (magnitude < one)
      {
        const Field factor {one / magnitude};
        up = up.has_value() ? std::min(*up, factor) : factor;
      }
      else
      {
        down = down.has_value() ? std::min(*down, magnitude) : magnitude;
      }
    }
    return {up, down};
  }
};

/// The loop of vehicle and controller, broken at the gimbal command.
template <std::floating_point Field = double>
struct PitchLoop
{
  PitchPlane<Field> plane;
  ControlDesign<Field> control;

  /// Deflection commanded per rad of sensed attitude, equation (10.8).
  Complex<Field> controller_response(const Field angular_frequency) const
  {
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Field w {control.natural_frequency};
    const Field effectiveness {plane.control_effectiveness()};
    Complex<Field> response {
      w * w / effectiveness,
      two * control.damping_ratio * w * angular_frequency / effectiveness};
    for (const SecondOrderFilter<Field>& filter : control.filters)
    {
      const auto factor = filter.frequency_response(angular_frequency);
      response = response * factor;
    }
    const Field lag {angular_frequency * control.delay};
    const Complex<Field> delay {std::cos(lag), -std::sin(lag)};
    const Field ratio {
      angular_frequency / control.actuator.natural_frequency()};
    const Complex<Field> actuator {
      one - ratio * ratio, two * control.actuator.damping_ratio() * ratio};
    return response * delay / actuator;
  }

  /// The loop gain at an angular frequency in rad/s; -1 is the boundary of
  /// stability.
  Complex<Field> loop_gain(const Field angular_frequency) const
  {
    return controller_response(angular_frequency) *
      plane.attitude_response(angular_frequency);
  }

  /// Margins between 0.01 and 100 rad/s.
  StabilityMargins<Field> margins() const
  {
    const Field lowest {static_cast<Field>(0.01)};
    const Field highest {static_cast<Field>(100.0)};
    const auto gain = [this](const Field w) { return loop_gain(w); };
    return StabilityMargins<Field> {
      Dynamics::AttitudeControl::gain_crossings<Field>(
        gain, lowest, highest, FREQUENCY_SAMPLES),
      Dynamics::AttitudeControl::phase_crossings<Field>(
        gain, lowest, highest, FREQUENCY_SAMPLES),
      unstable_poles()};
  }

  private:

    /// Closed-loop poles with a positive real part, by the argument principle:
    /// equation (10.9).
    int unstable_poles() const
    {
      const Field one {static_cast<Field>(1)};
      const Field zero {static_cast<Field>(0)};
      const bool in_air {plane.is_in_air()};
      // The characteristic function over a polynomial of its degree with all
      // its roots at -1 rad/s: constant at infinity, no poles on the right.
      const std::size_t degree {2 * (plane.size() - 1) + (in_air ? 1u : 0u)};
      const auto function = [&](const Field w)
      {
        const auto s = Complex<Field>::from_angular_frequency(w);
        const auto [attitude, determinant] = plane.sensed_attitude(s);
        Complex<Field> value {determinant *
          (Complex<Field> {one, zero} + controller_response(w) * attitude)};
        if (in_air)
        {
          value = value * s;
        }
        const Complex<Field> divisor {one, w};
        for (std::size_t i {0}; i < degree; ++i)
        {
          value = value / divisor;
        }
        return value;
      };
      // From almost zero to far above everything, in equal steps of the
      // logarithm.
      const double lowest {1.0e-5};
      const double highest {1.0e4};
      const int samples {4 * FREQUENCY_SAMPLES};
      const double step {std::log(highest / lowest) / samples};
      Field turned {zero};
      Complex<Field> last {function(static_cast<Field>(lowest))};
      for (int i {1}; i <= samples; ++i)
      {
        const Complex<Field> next {
          function(static_cast<Field>(lowest * std::exp(step * i)))};
        turned += (next / last).argument();
        last = next;
      }
      if (!std::isfinite(turned))
      {
        return static_cast<int>(degree);
      }
      // Both halves of the axis: 2 turned = -2 pi Z.
      return static_cast<int>(std::max(
        std::round(-static_cast<double>(turned) / std::numbers::pi), 0.0));
    }
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_LINEAR_STABILITY_H
