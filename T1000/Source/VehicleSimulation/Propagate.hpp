#pragma once

#include "PointMass.hpp"
#include "Numerical/ODE/RKMethods/IntegrateWithPIControl.h"
#include "Numerical/ODE/RKMethods/Coefficients/DOPRI5Coefficients.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace VehicleSimulation {

struct IntegrationOptions
{
  // Scalar atol applies to each SI position/velocity component, as in the
  // existing orbit propagator. Mixed-unit scaling is not normalized here.
  double atol{1e-9};
  double rtol{1e-10};
  double initial_step{0.}; // zero selects |tf-t0|/100; otherwise positive [s]
  std::size_t max_steps{1000000};
};

struct Trajectory
{
  // Initial state followed by every accepted endpoint, including tf exactly.
  std::vector<double> times;
  std::vector<State> states;
  std::size_t accepted_steps{0};
};

// Thin application adapter, not an integrator implementation. Cosmos owns the
// tableau, stages, local error, PI controller, FSAL and endpoint clipping.
// Supports forward, backward and zero-duration runs. Failures throw; a partial
// trajectory is never returned as a successful completed run.
template<class Gravity>
Trajectory propagate(const PointMass<Gravity>& model, const State& initial,
  double t0, double tf, const IntegrationOptions& options = {})
{
  if (!std::isfinite(t0) || !std::isfinite(tf) || !std::isfinite(tf-t0))
    throw std::invalid_argument("Vehicle interval must be finite and representable");
  if (!std::isfinite(options.atol) || options.atol <= 0. ||
      !std::isfinite(options.rtol) || options.rtol <= 0. ||
      !std::isfinite(options.initial_step) || options.initial_step < 0. ||
      options.max_steps == 0)
    throw std::invalid_argument("Invalid vehicle integration options");
  detail::require_finite_state(initial);
  // Validate the force model even for a zero-duration request.
  model(t0, initial);

  namespace RK = Numerical::ODE::RKMethods;
  namespace DP = RK::DOPRI5Coefficients;
  RK::IntegrateWithPIControl integrate{
    RK::CalculateNewYAndError<DP::s, PointMass<Gravity>>{
      PointMass<Gravity>{model}, DP::a_coefficients, DP::c_coefficients, DP::delta_coefficients},
    RK::CalculateScaledError{options.atol, options.rtol},
    RK::ComputePIStepSize{0.7/5.0, 0.4/5.0},
    options.max_steps};

  Trajectory result{{t0}, {initial}, 0};
  const double step = options.initial_step == 0. ? std::abs(tf-t0)/100. : options.initial_step;
  const auto [final_time, final_state, count] = integrate.template integrate_with_observer<6>(
    RK::IntegrationInputs{initial, t0, tf, step},
    [&](double time, const State& state, double)
    {
      result.times.push_back(time);
      result.states.push_back(state);
    }, 100, 1e-12);
  (void)final_state;
  if (final_time != tf)
    throw std::runtime_error("Vehicle integration did not reach requested endpoint");
  result.accepted_steps = count;
  return result;
}

} // namespace VehicleSimulation
