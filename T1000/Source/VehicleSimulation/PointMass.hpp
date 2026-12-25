#pragma once

#include "OrbitalMechanics/TwoBody.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace VehicleSimulation {

// Three translational DoF, six scalar states; no attitude or angular velocity.
// All vectors use the SAME right-handed, nonrotating Cartesian frame.
// SI: position [m], velocity [m/s], mass [kg], thrust [N], acceleration [m/s^2].
using State = OrbitalMechanics::StateVector6;
using Vector3 = std::array<double, 3>;

namespace detail {
inline void require_finite_vector(const Vector3& vector)
{
  for (double component : vector)
    if (!std::isfinite(component))
      throw std::invalid_argument("Vehicle vector must have finite components");
}

inline void require_finite_state(const State& state)
{
  for (double component : state)
    if (!std::isfinite(component))
      throw std::domain_error("Vehicle state must have finite components");
}
} // namespace detail

// A prescribed uniform field; zero by default (vacuum with no gravity).
// For a local vertical check, choose z up and acceleration {0,0,-g}.
class UniformGravity
{
public:
  explicit UniformGravity(Vector3 acceleration = {}) : acceleration_{acceleration}
  {
    detail::require_finite_vector(acceleration_);
  }

  Vector3 operator()(const State&) const { return acceleration_; }

private:
  Vector3 acceleration_;
};

// Origin must be the gravitating body's center, with inertial position/velocity.
// Delegate to the existing gravity law, including its radius >= 1 m domain guard.
class TwoBodyGravity
{
public:
  explicit TwoBodyGravity(double mu) : eom_{mu}
  {
    if (!std::isfinite(mu) || mu <= 0.)
      throw std::invalid_argument("Gravitational parameter must be finite and positive");
  }

  Vector3 operator()(const State& state) const
  {
    const auto derivative = eom_(0., state);
    return {derivative[3], derivative[4], derivative[5]};
  }

private:
  OrbitalMechanics::TwoBodyEOM eom_;
};

// Cannonball drag in a non-rotating atmosphere of constant density.
// Acceleration is -1/2 rho Cd A / m |v| v, with v the inertial velocity.
// Zero density, coefficient, or area contributes nothing. Mass stays constant.
struct CannonballDrag
{
  double density_kg_m3{0.};
  double coefficient{0.};
  double area_m2{0.};
};

// Constant-mass translation:
// r_dot = v, v_dot = gravity(r) + thrust/mass + drag(v).
// Thrust is a CONSTANT VECTOR in the state frame, NOT body-frame thrust.
// Mass is a model parameter, never an integrated state. No fuel consumption,
// rotating-frame terms, attitude, events, or guidance.
// Gravity is a value-type callable: Vector3 operator()(const State&) const.
template<class Gravity>
class PointMass
{
public:
  PointMass(double mass_kg, Gravity gravity, Vector3 thrust_newtons = {},
    CannonballDrag drag = {})
    : mass_kg_{mass_kg}, gravity_{std::move(gravity)}, thrust_newtons_{thrust_newtons},
      drag_{drag}
  {
    if (!std::isfinite(mass_kg_) || mass_kg_ <= 0.)
      throw std::invalid_argument("Vehicle mass must be finite and positive");
    detail::require_finite_vector(thrust_newtons_);
    if (!std::isfinite(drag_.density_kg_m3) || drag_.density_kg_m3 < 0. ||
        !std::isfinite(drag_.coefficient) || drag_.coefficient < 0. ||
        !std::isfinite(drag_.area_m2) || drag_.area_m2 < 0.)
      throw std::invalid_argument("Drag density, coefficient, and area must be finite and non-negative");
  }

  double mass_kg() const { return mass_kg_; }

  State operator()(double /*time*/, const State& state) const
  {
    detail::require_finite_state(state);
    const Vector3 gravity = gravity_(state);
    const double speed = std::sqrt(
      state[3]*state[3] + state[4]*state[4] + state[5]*state[5]);
    const double drag_scale = drag_.density_kg_m3 > 0. && drag_.coefficient > 0. &&
        drag_.area_m2 > 0. && speed > 0.
      ? -0.5*drag_.density_kg_m3*drag_.coefficient*drag_.area_m2/mass_kg_*speed
      : 0.;
    State derivative{state[3], state[4], state[5], 0., 0., 0.};
    for (std::size_t i=0; i<3; ++i)
      derivative[i+3] = gravity[i] + thrust_newtons_[i]/mass_kg_ + drag_scale*state[i+3];
    detail::require_finite_state(derivative);
    return derivative;
  }

private:
  double mass_kg_;
  Gravity gravity_;
  Vector3 thrust_newtons_;
  CannonballDrag drag_;
};

} // namespace VehicleSimulation
