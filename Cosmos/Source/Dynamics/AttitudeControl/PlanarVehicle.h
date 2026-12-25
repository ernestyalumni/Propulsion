//------------------------------------------------------------------------------
/// \file PlanarVehicle.h
/// \brief Linear motion in one plane of a vehicle steered by turning its
///   thrust, with one slosh mass and one bending mode. For analysis on the
///   host.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 9. With
/// the slosh mass alone it is Wie (9.2) to (9.4), p. 537. Coordinates: theta
/// turns the axis towards a lateral direction n, delta turns the thrust towards
/// n, eta is the displacement of the slosh mass, q that of the bending mode:
///
///   J theta'' + m_s x_s eta'' - m_s a eta + T (phi_e + L phi_e') q
///     = -T L delta
///   x_s theta'' + (1 - mu) eta'' + 2 z_s w_s eta' + w_s^2 eta + phi_s q''
///     + a (phi_e' - phi_s') q = -a delta
///   m_s phi_s eta'' - m_s a phi_s' eta + m_q (q'' + 2 z_q w_q q')
///     + (m_q w_q^2 + K_g - T phi_e phi_e') q = T phi_e delta
///
/// Stations are measured from the centre of mass, positive forward.
///
/// Rust twin: cosmos_dynamics::attitude_control, planar_vehicle.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_ATTITUDE_CONTROL_PLANAR_VEHICLE_H
#define DYNAMICS_ATTITUDE_CONTROL_PLANAR_VEHICLE_H

#include "Dynamics/AttitudeControl/TransferFunction.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>
#include <stdexcept>

namespace Dynamics
{
namespace AttitudeControl
{

/// A particle on a lateral spring and damper.
template <std::floating_point Field = double>
struct SloshMass
{
  Field mass;              // kg, part of the vehicle's mass
  Field station;           // m from the centre of mass, positive forward
  Field natural_frequency; // rad/s
  Field damping_ratio;
};

/// One bending mode whose shape is orthogonal to rigid motion.
template <std::floating_point Field = double>
struct BendingMode
{
  Field generalized_mass;    // kg
  Field natural_frequency;   // rad/s, without axial load
  Field damping_ratio;
  Field geometric_stiffness; // N/m, negative in compression
  Field gimbal_displacement; // shape at the gimbal
  Field gimbal_slope;        // 1/m
  Field slosh_displacement;  // shape at the slosh mass
  Field slosh_slope;         // 1/m
  Field sensor_slope;        // 1/m
};

/// Proportional gain, and rate gain in s, of delta = K_p theta + K_d theta'.
template <std::floating_point Field = double>
struct AttitudeGains
{
  Field proportional;
  Field rate;
};

/// The stations between which an undamped slosh mass is unstable, m.
template <std::floating_point Field = double>
struct SloshStations
{
  Field aft;
  Field forward;
};

template <std::floating_point Field = double>
class PlanarVehicle
{
  public:

    /// Mass, kg, with the slosh mass; inertia about the centre of mass, kg m^2,
    /// with the slosh mass at rest; thrust, N; distance from the gimbal forward
    /// to the centre of mass, m. Throws std::invalid_argument for numbers that
    /// are not finite, are out of range, or give a mass matrix that is not
    /// positive definite.
    PlanarVehicle(
      const Field mass,
      const Field inertia,
      const Field thrust,
      const Field gimbal_arm,
      const std::optional<SloshMass<Field>>& slosh,
      const std::optional<BendingMode<Field>>& bending
      ):
      mass_{mass},
      inertia_{inertia},
      thrust_{thrust},
      gimbal_arm_{gimbal_arm},
      slosh_{slosh},
      bending_{bending}
    {
      const Field zero {static_cast<Field>(0)};
      require(is_positive(mass), "The mass must be positive");
      require(is_positive(inertia), "The inertia must be positive");
      require(is_positive(thrust), "The thrust must be positive");
      require(is_positive(gimbal_arm), "The gimbal arm must be positive");
      // The lateral displacement eliminated, the mass matrix is
      // [J, m_s x_s, 0; m_s x_s, m_s (1 - mu), m_s phi_s; 0, m_s phi_s, m_q].
      if (slosh_.has_value())
      {
        const SloshMass<Field>& s {*slosh_};
        require(
          std::isfinite(s.mass) && s.mass >= zero && s.mass < mass,
          "The slosh mass must be at least zero and below the vehicle's mass");
        require(std::isfinite(s.station), "The slosh station must be finite");
        require(
          is_positive(s.natural_frequency),
          "The slosh frequency must be positive");
        require(
          std::isfinite(s.damping_ratio) && s.damping_ratio >= zero,
          "The slosh damping must not be negative");
      }
      if (bending_.has_value())
      {
        const BendingMode<Field>& b {*bending_};
        require(
          is_positive(b.generalized_mass),
          "The generalized mass must be positive");
        require(
          is_positive(b.natural_frequency),
          "The bending frequency must be positive");
        require(
          std::isfinite(b.damping_ratio) && b.damping_ratio >= zero,
          "The bending damping must not be negative");
        for (const Field value : {
          b.geometric_stiffness,
          b.gimbal_displacement,
          b.gimbal_slope,
          b.slosh_displacement,
          b.slosh_slope,
          b.sensor_slope})
        {
          require(std::isfinite(value), "The bending data must be finite");
        }
      }
      if (slosh_.has_value())
      {
        const SloshMass<Field>& s {*slosh_};
        // The Schur complement of the eta entry, divided by m_s.
        Field complement {
          static_cast<Field>(1) - s.mass / mass -
            s.mass * s.station * s.station / inertia};
        if (bending_.has_value())
        {
          complement -= s.mass * bending_->slosh_displacement *
            bending_->slosh_displacement / bending_->generalized_mass;
        }
        require(
          complement > zero,
          "The mass matrix must be positive definite: the inertia or the "
            "generalized mass is too small for this slosh mass");
      }
    }

    /// a = T/m, m/s^2.
    Field axial_acceleration() const
    {
      return thrust_ / mass_;
    }

    /// J/(m L), m ahead of the centre of mass: the point that a side force at
    /// the gimbal does not accelerate sideways at first.
    Field center_of_percussion() const
    {
      return inertia_ / (mass_ * gimbal_arm_);
    }

    /// (9.9): the stations at which this slosh mass, without damping and
    /// without bending, makes any attitude loop of the form (9.6) unstable.
    std::optional<SloshStations<Field>> unstable_slosh_stations() const
    {
      if (!slosh_.has_value())
      {
        return std::nullopt;
      }
      const Field rest {static_cast<Field>(1) - slosh_->mass / mass_};
      const Field w {slosh_->natural_frequency};
      return SloshStations<Field> {
        -(rest * axial_acceleration()) / (w * w),
        center_of_percussion()};
    }

    /// The bending frequency under thrust, rad/s: the square root of
    /// (m_q w_q^2 + K_g - T phi_e phi_e')/m_q. Nothing without a bending mode
    /// or when the thrust buckles it.
    std::optional<Field> bending_frequency() const
    {
      if (!bending_.has_value())
      {
        return std::nullopt;
      }
      const Field stiffness {bending_stiffness()};
      if (!(stiffness > static_cast<Field>(0)))
      {
        return std::nullopt;
      }
      return std::sqrt(stiffness / bending_->generalized_mass);
    }

    /// (9.6): the gains that give the rigid vehicle this natural frequency,
    /// rad/s, and damping ratio.
    AttitudeGains<Field> attitude_gains(
      const Field natural_frequency,
      const Field damping_ratio) const
    {
      const Field effectiveness {thrust_ * gimbal_arm_ / inertia_};
      return AttitudeGains<Field> {
        natural_frequency * natural_frequency / effectiveness,
        static_cast<Field>(2) * damping_ratio * natural_frequency /
          effectiveness};
    }

    /// (9.4): G(s) = -theta_m/delta, from the deflection of the engine to the
    /// attitude the sensor reads. With delta = C(s) theta_m the loop gain is C
    /// G.
    TransferFunction<Field> sensed_attitude_response() const
    {
      using P = Polynomial<Field>;
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field a {axial_acceleration()};
      const P nothing {{}};
      const P unity {{one}};
      std::array<std::array<P, 3>, 3> m {{
        {P {{zero, zero, inertia_}}, nothing, nothing},
        {nothing, unity, nothing},
        {nothing, nothing, unity}}};
      std::array<P, 3> b {P {{-thrust_ * gimbal_arm_}}, nothing, nothing};
      if (slosh_.has_value())
      {
        const SloshMass<Field>& s {*slosh_};
        const Field w {s.natural_frequency};
        m[0][1] = P {{-s.mass * a, zero, s.mass * s.station}};
        m[1][0] = P {{zero, zero, s.station}};
        m[1][1] = P {{
          w * w, two * s.damping_ratio * w, one - s.mass / mass_}};
        b[1] = P {{-a}};
      }
      if (bending_.has_value())
      {
        const BendingMode<Field>& f {*bending_};
        m[0][2] = P {{thrust_ *
          (f.gimbal_displacement + gimbal_arm_ * f.gimbal_slope)}};
        m[2][2] = P {{
          bending_stiffness(),
          two * f.damping_ratio * f.natural_frequency * f.generalized_mass,
          f.generalized_mass}};
        b[2] = P {{thrust_ * f.gimbal_displacement}};
      }
      if (slosh_.has_value() && bending_.has_value())
      {
        const BendingMode<Field>& f {*bending_};
        m[1][2] = P {{
          a * (f.gimbal_slope - f.slosh_slope), zero, f.slosh_displacement}};
        m[2][1] = P {{
          -slosh_->mass * a * f.slosh_slope,
          zero,
          slosh_->mass * f.slosh_displacement}};
      }
      std::array<std::array<P, 3>, 3> with_theta {m};
      std::array<std::array<P, 3>, 3> with_bending {m};
      for (std::size_t i {0}; i < 3; ++i)
      {
        with_theta[i][0] = b[i];
        with_bending[i][2] = b[i];
      }
      P numerator {determinant(with_theta)};
      if (bending_.has_value())
      {
        numerator = numerator.sum(
          determinant(with_bending).scaled(bending_->sensor_slope));
      }
      return TransferFunction<Field> {numerator.scaled(-one), determinant(m)};
    }

  private:

    static bool is_positive(const Field value)
    {
      return std::isfinite(value) && value > static_cast<Field>(0);
    }

    static void require(const bool condition, const char* message)
    {
      if (!condition)
      {
        throw std::invalid_argument(message);
      }
    }

    /// m_q w_q^2 + K_g - T phi_e phi_e', N/m.
    Field bending_stiffness() const
    {
      const BendingMode<Field>& f {*bending_};
      return f.generalized_mass * f.natural_frequency * f.natural_frequency +
        f.geometric_stiffness -
        thrust_ * f.gimbal_displacement * f.gimbal_slope;
    }

    static Polynomial<Field> determinant(
      const std::array<std::array<Polynomial<Field>, 3>, 3>& m)
    {
      const auto minor = [&m](const std::size_t j, const std::size_t k)
      {
        return m[1][j].product(m[2][k]).sum(
          m[1][k].product(m[2][j]).scaled(static_cast<Field>(-1)));
      };
      return m[0][0].product(minor(1, 2))
        .sum(m[0][1].product(minor(0, 2)).scaled(static_cast<Field>(-1)))
        .sum(m[0][2].product(minor(0, 1)));
    }

    Field mass_;
    Field inertia_;
    Field thrust_;
    Field gimbal_arm_;
    std::optional<SloshMass<Field>> slosh_;
    std::optional<BendingMode<Field>> bending_;
};

} // namespace AttitudeControl
} // namespace Dynamics

#endif // DYNAMICS_ATTITUDE_CONTROL_PLANAR_VEHICLE_H
