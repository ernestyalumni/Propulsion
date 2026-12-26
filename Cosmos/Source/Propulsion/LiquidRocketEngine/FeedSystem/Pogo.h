//------------------------------------------------------------------------------
/// \file Pogo.h
/// \brief The loop of axial structural mode, feed line, cavitating pump and
///   thrust: is it stable, how much structural damping does it need, and what
///   does an accumulator change.
///
/// One mode and one propellant, small perturbations of steady flow. Everything
/// about the vehicle is input. The mode is that with the liquid in the tank,
/// the outlet closed, and without the liquid in the line.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, section 8; an
/// equation number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::pogo.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_POGO_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_POGO_H

#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/RootFinding/BracketedRoot.h"
#include "Numerical/RootFinding/NewtonSystem.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/LineDynamics.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/Polynomial.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

template <std::floating_point Field = double>
struct StructuralMode
{
  Field angular_frequency; ///< rad/s
  Field damping_ratio; ///< Of critical damping.
  Field modal_mass; ///< kg
  /// Forward displacement of the tank's outlet per generalized displacement.
  Field tank_outlet_displacement;
  Field pump_displacement; ///< The same of the pump.
  Field thrust_displacement; ///< The same of the point where thrust acts.
  /// Pressure at the closed outlet of the tank per generalized acceleration,
  /// Pa s^2/m. Density times depth times displacement for a rigid tank.
  Field tank_pressure_gain;
};

template <std::floating_point Field = double>
struct OscillatingLine
{
  LiquidLine<Field> line;
  Field resistance; ///< Slope of its pressure loss with mass flow, Pa s/kg.
  std::size_t segments; ///< Pieces of the line; 0 for a rigid column.
};

/// Quasi-steady cavities at the inlet of the pump, (8.2).
template <std::floating_point Field = double>
struct CavitationDynamics
{
  Field compliance; ///< kg/Pa
  Field mass_flow_gain_factor; ///< s
};

/// A volume of gas beside the pump inlet.
template <std::floating_point Field = double>
struct Accumulator
{
  Field compliance; ///< kg/Pa
  Field inertance; ///< Of its neck, 1/m.
  Field resistance; ///< Of its neck, Pa s/kg.

  /// \param gas_volume m^3.
  /// \param gas_pressure Pa.
  /// \param exponent Of the polytrope, 1 to the heat capacity ratio.
  /// \param liquid_density kg/m^3.
  /// \param inertance 1/m.
  /// \param resistance Pa s/kg.
  /// \throws FeedSystemError<Field>::InvalidArgument.
  static Accumulator of_gas(
    const Field gas_volume,
    const Field gas_pressure,
    const Field exponent,
    const Field liquid_density,
    const Field inertance,
    const Field resistance)
  {
    Details::positive("accumulator gas volume", gas_volume);
    Details::positive("accumulator gas pressure", gas_pressure);
    Details::positive("polytropic exponent", exponent);
    Details::positive("liquid density", liquid_density);
    return Accumulator {
      liquid_density * gas_volume / (exponent * gas_pressure),
      inertance,
      resistance};
  }
};

/// Pump, discharge line, chamber and thrust, (8.3).
template <std::floating_point Field = double>
struct EngineResponse
{
  Field pump_gain; ///< Slope of discharge with inlet pressure, 1 + m.
  /// From pump to chamber, with the slope of the pump's head, Pa s/kg.
  Field resistance;
  Field discharge_inertance; ///< 1/m
  Field chamber_pressure_per_flow; ///< Pa s/kg
  Field chamber_time_constant; ///< s
  Field thrust_per_chamber_pressure; ///< m^2
};

/// A root of the coupled system.
template <std::floating_point Field = double>
struct ClosedLoopMode
{
  Field growth_rate; ///< Negative if the vibration dies out, 1/s.
  Field angular_frequency; ///< rad/s

  Field damping_ratio() const
  {
    return -growth_rate / std::hypot(growth_rate, angular_frequency);
  }
};

/// Where the loop is neutral.
template <std::floating_point Field = double>
struct NeutralDamping
{
  /// The structural damping ratio that the vehicle must have. Negative if the
  /// engines damp the mode.
  Field damping_ratio;
  Field angular_frequency; ///< rad/s
};

template <std::floating_point Field = double>
class PogoLoop
{
  public:

    /// \throws FeedSystemError<Field>::InvalidArgument, also for a modal mass
    ///   with which the kinetic energy is not positive (note 8.3).
    PogoLoop(
      const StructuralMode<Field>& mode,
      const OscillatingLine<Field>& line,
      const CavitationDynamics<Field>& inlet,
      const std::optional<Accumulator<Field>>& accumulator,
      const EngineResponse<Field>& engine
      ):
      mode_{mode},
      feed_{Polynomial<Field>::zero()},
      rest_{Polynomial<Field>::zero()},
      thrust_{Polynomial<Field>::zero()}
    {
      check(mode, line, inlet, accumulator, engine);
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field omega {mode.angular_frequency};
      const Field area {line.line.area()};
      const Field density {line.line.density()};
      const Field gain {mode.tank_pressure_gain};
      const Field tank {mode.tank_outlet_displacement};
      const Field pump {mode.pump_displacement};

      // Polynomials in s over omega. first(a, b) is a + b s.
      const auto first = [omega](const Field a, const Field b)
      {
        return Polynomial<Field> {{a, b * omega}};
      };
      const Accumulator<Field> store {
        accumulator.value_or(Accumulator<Field> {zero, zero, zero})};
      const Polynomial<Field> neck {{
        one,
        store.resistance * store.compliance * omega,
        store.inertance * store.compliance * omega * omega}};
      const Polynomial<Field> cavities {
        first(one, -inlet.mass_flow_gain_factor)};
      const Polynomial<Field> chamber {
        first(one, engine.chamber_time_constant)};
      const Polynomial<Field> discharge {
        first(engine.resistance, engine.discharge_inertance)
          .times(chamber)
          .plus(Polynomial<Field>::constant(
            engine.chamber_pressure_per_flow))};

      // (8.5), per unit of the unknown.
      const Polynomial<Field> inlet_pressure {
        discharge.times(cavities).times(neck)};
      const Polynomial<Field> inflow {
        chamber.scaled(engine.pump_gain)
          .plus(first(zero, inlet.compliance).times(discharge))
          .times(neck)
          .plus(first(zero, store.compliance)
            .times(discharge)
            .times(cavities))};
      const Polynomial<Field> end_pressure {
        inlet_pressure.plus(inflow.scaled(line.resistance))};
      const Polynomial<Field> thrust {
        cavities.times(neck).scaled(
          mode.thrust_displacement * engine.thrust_per_chamber_pressure *
          engine.chamber_pressure_per_flow * engine.pump_gain)};

      // From the lower end of the line to the tank, (8.6).
      auto a = Polynomial<Field>::constant(one);
      auto b = Polynomial<Field>::zero();
      auto c = Polynomial<Field>::zero();
      auto d = Polynomial<Field>::constant(one);
      const auto rise = [&](const Field inertance)
      {
        const Polynomial<Field> push {first(zero, inertance)};
        a = a.plus(push.times(c));
        b = b.plus(push.times(d));
      };
      if (line.segments == 0)
      {
        rise(line.line.inertance());
      }
      else
      {
        const Polynomial<Field> swell {first(
          zero,
          line.line.compliance() / static_cast<Field>(line.segments))};
        for (std::size_t i {0}; i < line.segments; ++i)
        {
          rise(first_inertance(line));
          c = c.plus(swell.times(a));
          d = d.plus(swell.times(b));
          rise(first_inertance(line));
        }
      }
      feed_ = a.times(end_pressure).plus(b.times(inflow));
      const Polynomial<Field> outflow {
        c.times(end_pressure).plus(d.times(inflow))};

      // (8.8) without the structure and without thrust.
      const Polynomial<Field> square {{zero, zero, omega * omega}};
      const Polynomial<Field> cube {{zero, zero, zero, omega * omega * omega}};
      const Polynomial<Field> pump_push {
        first(zero, density * area * pump).times(b)};
      rest_ = square
        .times(end_pressure.scaled(area * pump).minus(
          feed_.scaled(area * tank)))
        .scaled(two * gain)
        .minus(cube.times(outflow).scaled(gain * gain / density))
        .plus(pump_push.times(end_pressure).scaled(area * pump));
      thrust_ = square.scaled(gain).plus(pump_push).times(thrust).scaled(-one);
    }

    const StructuralMode<Field>& mode() const
    {
      return mode_;
    }

    /// P of the note: its roots are those of the feed system in a vehicle that
    /// does not move. In powers of s over the frequency of the mode.
    const Polynomial<Field>& feed_polynomial() const
    {
      return feed_;
    }

    /// Delta of (8.8), in powers of s over the frequency of the mode.
    Polynomial<Field> characteristic_polynomial() const
    {
      return structure(mode_.damping_ratio).plus(rest_).plus(thrust_);
    }

    /// The number of roots that grow. Empty if the loop is neutral to working
    /// precision.
    std::optional<std::size_t> unstable_root_count() const
    {
      return characteristic_polynomial().right_half_plane_roots();
    }

    /// The root that belongs to the structure, followed from the mode alone
    /// while the coupling grows.
    /// \throws FeedSystemError<Field>::DidNotConverge, ::InvalidArgument for a
    ///   mode that does not vibrate.
    ClosedLoopMode<Field> structural_root() const
    {
      const Field one {static_cast<Field>(1)};
      const Field zeta {mode_.damping_ratio};
      if (!(zeta < one))
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "mode damping ratio",
          zeta};
      }
      const Polynomial<Field> alone {structure(zeta)};
      const Polynomial<Field> coupling {rest_.plus(thrust_)};
      std::complex<Field> root {-zeta, std::sqrt(one - zeta * zeta)};
      for (int i {1}; i <= continuation_steps; ++i)
      {
        root = nearest_root(
          alone.plus(coupling.scaled(
            static_cast<Field>(i) / static_cast<Field>(continuation_steps))),
          root);
      }
      return ClosedLoopMode<Field> {
        root.real() * mode_.angular_frequency,
        root.imag() * mode_.angular_frequency};
    }

    /// The structural damping above which the loop is stable. Below it the loop
    /// is unstable, except that a very large thrust gain can leave a stable
    /// range further down; ask unstable_root_count then.
    /// \throws FeedSystemError<Field>::FeedSystemUnstable, ::DidNotConverge.
    NeutralDamping<Field> neutral_damping() const
    {
      const Field zero {static_cast<Field>(0)};
      if (feed_.right_half_plane_roots() != std::size_t {0})
      {
        throw typename FeedSystemError<Field>::FeedSystemUnstable {};
      }
      const Polynomial<Field> undamped {
        structure(zero).plus(rest_).plus(thrust_)};
      std::optional<NeutralDamping<Field>> largest {};
      for (const auto& [factor, frequency] : crossings(undamped, per_damping()))
      {
        if (!largest || factor > largest->damping_ratio)
        {
          largest = NeutralDamping<Field> {
            factor,
            frequency * mode_.angular_frequency};
        }
      }
      if (!largest)
      {
        throw typename FeedSystemError<Field>::DidNotConverge {};
      }
      const Field above {largest->damping_ratio + std::max(
        static_cast<Field>(verification_margin) *
          std::abs(largest->damping_ratio),
        static_cast<Field>(verification_rounding) *
          std::numeric_limits<Field>::epsilon())};
      if (undamped.plus(per_damping().scaled(above))
        .right_half_plane_roots() != std::size_t {0})
      {
        throw typename FeedSystemError<Field>::DidNotConverge {};
      }
      return *largest;
    }

    /// SP-8055 Eq. 2, dB: positive if the mode has more damping than it needs,
    /// infinite if it needs none.
    /// \throws as neutral_damping.
    Field damping_gain_margin() const
    {
      const Field needed {neutral_damping().damping_ratio};
      if (!(needed > static_cast<Field>(0)))
      {
        return std::numeric_limits<Field>::infinity();
      }
      return static_cast<Field>(20) *
        std::log10(mode_.damping_ratio / needed);
    }

    /// The factor on the thrust per chamber pressure up to which the loop is
    /// stable: empty if no boundary was found, zero if the loop is unstable
    /// without any thrust. The roots are counted just below the factor, or at
    /// the thrust as it is if there is none.
    /// \throws FeedSystemError<Field>::FeedSystemUnstable, ::DidNotConverge.
    std::optional<Field> critical_thrust_factor() const
    {
      if (feed_.right_half_plane_roots() != std::size_t {0})
      {
        throw typename FeedSystemError<Field>::FeedSystemUnstable {};
      }
      const Polynomial<Field> without {
        structure(mode_.damping_ratio).plus(rest_)};
      if (without.right_half_plane_roots() != std::size_t {0})
      {
        return static_cast<Field>(0);
      }
      if (!thrust_.degree())
      {
        return std::nullopt;
      }
      std::optional<Field> smallest {};
      for (const auto& [factor, frequency] : crossings(without, thrust_))
      {
        if (factor > static_cast<Field>(0) &&
          (!smallest || factor < *smallest))
        {
          smallest = factor;
        }
      }
      const Field below {smallest ?
        *smallest * static_cast<Field>(1.0 - verification_margin) :
        static_cast<Field>(1)};
      if (without.plus(thrust_.scaled(below)).right_half_plane_roots() !=
        std::size_t {0})
      {
        throw typename FeedSystemError<Field>::DidNotConverge {};
      }
      return smallest;
    }

  private:

    static constexpr int continuation_steps {64};
    static constexpr int newton_iterations {50};
    static constexpr int root_iterations {200};

    /// The search for the boundary, in frequencies of the mode.
    static constexpr double lowest_frequency {0.1};
    static constexpr double highest_frequency {1000.0};
    static constexpr int search_steps {8000};

    /// How far above the neutral damping the roots are counted: this part of
    /// it, and at least so many machine epsilons. Chosen. Closer to the
    /// boundary, rounding hides on which side the root is.
    static constexpr double verification_margin {1.0e-3};
    static constexpr double verification_rounding {1.0e4};

    /// Of the line, up to its first compliance.
    static Field first_inertance(const OscillatingLine<Field>& line)
    {
      return line.segments == 0 ?
        line.line.inertance() :
        line.line.inertance() / static_cast<Field>(2 * line.segments);
    }

    static void check(
      const StructuralMode<Field>& mode,
      const OscillatingLine<Field>& line,
      const CavitationDynamics<Field>& inlet,
      const std::optional<Accumulator<Field>>& accumulator,
      const EngineResponse<Field>& engine)
    {
      using Invalid = typename FeedSystemError<Field>::InvalidArgument;
      Details::positive("mode frequency", mode.angular_frequency);
      Details::not_negative("mode damping ratio", mode.damping_ratio);
      Details::positive("modal mass", mode.modal_mass);
      Details::finite(
        "tank outlet displacement",
        mode.tank_outlet_displacement);
      Details::finite("pump displacement", mode.pump_displacement);
      Details::finite("thrust displacement", mode.thrust_displacement);
      Details::finite("tank pressure gain", mode.tank_pressure_gain);
      Details::not_negative("line resistance", line.resistance);
      Details::not_negative("cavitation compliance", inlet.compliance);
      Details::not_negative(
        "mass flow gain factor",
        inlet.mass_flow_gain_factor);
      if (accumulator)
      {
        Details::positive("accumulator compliance", accumulator->compliance);
        Details::not_negative("accumulator inertance", accumulator->inertance);
        Details::not_negative(
          "accumulator resistance",
          accumulator->resistance);
      }
      Details::not_negative("pump gain", engine.pump_gain);
      Details::positive("engine resistance", engine.resistance);
      Details::not_negative("discharge inertance", engine.discharge_inertance);
      Details::not_negative(
        "chamber gain",
        engine.chamber_pressure_per_flow);
      Details::not_negative(
        "chamber time constant",
        engine.chamber_time_constant);
      Details::not_negative(
        "thrust gain",
        engine.thrust_per_chamber_pressure);
      const Field gain {mode.tank_pressure_gain};
      const Field least {
        gain * gain / (line.line.density() * first_inertance(line)) +
        static_cast<Field>(2) * line.line.area() *
          mode.tank_outlet_displacement * gain};
      if (!(mode.modal_mass > least))
      {
        throw Invalid {"modal mass", mode.modal_mass};
      }
    }

    /// The first term of (8.8).
    Polynomial<Field> structure(const Field damping_ratio) const
    {
      const Field one {static_cast<Field>(1)};
      const Field omega {mode_.angular_frequency};
      return Polynomial<Field> {{
        one,
        static_cast<Field>(2) * damping_ratio,
        one}}.times(feed_).scaled(mode_.modal_mass * omega * omega);
    }

    /// What one unit of the damping ratio adds to Delta.
    Polynomial<Field> per_damping() const
    {
      const Field omega {mode_.angular_frequency};
      return Polynomial<Field> {{
        static_cast<Field>(0),
        static_cast<Field>(2)}}.times(feed_).scaled(
          mode_.modal_mass * omega * omega);
    }

    /// Real factors x and frequencies y for which constant + x slope is zero at
    /// i y.
    static std::vector<std::pair<Field, Field>> crossings(
      const Polynomial<Field>& constant,
      const Polynomial<Field>& slope)
    {
      const Field zero {static_cast<Field>(0)};
      const auto product = [&](const Field logarithm)
      {
        const std::complex<Field> s {zero, std::exp(logarithm)};
        return -constant.evaluate(s) * std::conj(slope.evaluate(s));
      };
      const auto imaginary = [&](const Field logarithm)
      {
        return product(logarithm).imag();
      };
      const Field lowest {std::log(static_cast<Field>(lowest_frequency))};
      const Field highest {std::log(static_cast<Field>(highest_frequency))};
      std::vector<std::pair<Field, Field>> result {};
      Field left {lowest};
      Field at_left {imaginary(left)};
      for (int i {1}; i <= search_steps; ++i)
      {
        const Field right {lowest + (highest - lowest) *
          (static_cast<Field>(i) / static_cast<Field>(search_steps))};
        const Field at_right {imaginary(right)};
        if ((at_left > zero) != (at_right > zero))
        {
          const Field root {bracketed(imaginary, left, right)};
          const std::complex<Field> s {zero, std::exp(root)};
          const Field factor {
            product(root).real() / std::norm(slope.evaluate(s))};
          if (std::isfinite(factor))
          {
            result.emplace_back(factor, s.imag());
          }
        }
        left = right;
        at_left = at_right;
      }
      return result;
    }

    template <typename Function>
    static Field bracketed(
      const Function& function,
      const Field lower,
      const Field upper)
    {
      try
      {
        return Numerical::RootFinding::brent_root(
          function,
          lower,
          upper,
          std::numeric_limits<Field>::epsilon(),
          root_iterations);
      }
      catch (const std::exception&)
      {
        throw typename FeedSystemError<Field>::DidNotConverge {};
      }
    }

    static std::complex<Field> nearest_root(
      const Polynomial<Field>& polynomial,
      const std::complex<Field> start)
    {
      using namespace Numerical;
      const Polynomial<Field> slope {polynomial.derivative()};
      const Field distance {std::abs(start)};
      const Field size {polynomial.magnitude(distance)};
      const auto residual = [&polynomial](const std::vector<Field>& x)
      {
        const std::complex<Field> value {
          polynomial.evaluate(std::complex<Field> {x[0], x[1]})};
        return std::vector<Field> {value.real(), value.imag()};
      };
      const auto jacobian = [&slope](const std::vector<Field>& x)
      {
        const std::complex<Field> value {
          slope.evaluate(std::complex<Field> {x[0], x[1]})};
        return LinearAlgebra::DenseMatrix<Field>::from_rows({
          {value.real(), -value.imag()},
          {value.imag(), value.real()}});
      };
      try
      {
        const RootFinding::NewtonSolution<Field> solution {
          RootFinding::solve_system_with_jacobian(
            residual,
            jacobian,
            std::vector<Field> {start.real(), start.imag()},
            RootFinding::NewtonScales<Field> {
              {distance, distance},
              {size, size}},
            RootFinding::NewtonSettings<Field>::to_working_precision(
              newton_iterations))};
        return std::complex<Field> {solution.unknowns[0], solution.unknowns[1]};
      }
      catch (const std::exception&)
      {
        throw typename FeedSystemError<Field>::DidNotConverge {};
      }
    }

    StructuralMode<Field> mode_;
    Polynomial<Field> feed_;
    /// Delta without its first term and without thrust.
    Polynomial<Field> rest_;
    /// The term with thrust.
    Polynomial<Field> thrust_;
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_POGO_H
