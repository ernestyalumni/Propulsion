//------------------------------------------------------------------------------
/// \file LineDynamics.h
/// \brief Pressure waves in a line full of liquid: wave speed in an elastic
///   pipe, water hammer, natural frequencies, and the method of
///   characteristics.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, section 7.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::line_dynamics.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_LINE_DYNAMICS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_LINE_DYNAMICS_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedLine.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

/// How a pipe is held along its axis.
template <std::floating_point Field = double>
struct PipeRestraint
{
  /// It is free to change its length.
  struct ExpansionJoints
  {};

  /// It cannot change its length.
  struct Anchored
  {
    Field poisson_ratio;
  };

  using Any = std::variant<ExpansionJoints, Anchored>;
};

/// A thin elastic wall.
template <std::floating_point Field = double>
class PipeWall
{
  public:

    /// \param thickness m.
    /// \param elastic_modulus Pa.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    PipeWall(
      const Field thickness,
      const Field elastic_modulus,
      const typename PipeRestraint<Field>::Any& restraint
      ):
      thickness_{Details::positive("wall thickness", thickness)},
      elastic_modulus_{Details::positive("elastic modulus", elastic_modulus)},
      restraint_{restraint}
    {
      if (const auto* const held {
        std::get_if<typename PipeRestraint<Field>::Anchored>(&restraint_)})
      {
        Details::not_negative("Poisson ratio", held->poisson_ratio);
        if (held->poisson_ratio > static_cast<Field>(1.0 / 2.0))
        {
          throw typename FeedSystemError<Field>::InvalidArgument {
            "Poisson ratio",
            held->poisson_ratio};
        }
      }
    }

    Field thickness() const
    {
      return thickness_;
    }

    Field elastic_modulus() const
    {
      return elastic_modulus_;
    }

    const typename PipeRestraint<Field>::Any& restraint() const
    {
      return restraint_;
    }

    /// Of a pressure wave in the filled pipe, m/s, (7.1).
    /// \param sound_speed Of the liquid, m/s.
    /// \param density Of the liquid, kg/m^3.
    /// \param diameter m.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    Field wave_speed(
      const Field sound_speed,
      const Field density,
      const Field diameter) const
    {
      Details::positive("sound speed", sound_speed);
      Details::positive("liquid density", density);
      Details::positive("line diameter", diameter);
      const Field one {static_cast<Field>(1)};
      Field restraint_factor {one};
      if (const auto* const held {
        std::get_if<typename PipeRestraint<Field>::Anchored>(&restraint_)})
      {
        restraint_factor = one - held->poisson_ratio * held->poisson_ratio;
      }
      return sound_speed / std::sqrt(one +
        density * sound_speed * sound_speed * restraint_factor * diameter /
        (elastic_modulus_ * thickness_));
    }

  private:

    Field thickness_;
    Field elastic_modulus_;
    typename PipeRestraint<Field>::Any restraint_;
};

/// A uniform column of liquid that carries waves, without friction.
template <std::floating_point Field = double>
class LiquidLine
{
  public:

    /// \param length m.
    /// \param area m^2.
    /// \param density kg/m^3.
    /// \param wave_speed m/s.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    LiquidLine(
      const Field length,
      const Field area,
      const Field density,
      const Field wave_speed
      ):
      length_{Details::positive("line length", length)},
      area_{Details::positive("line area", area)},
      density_{Details::positive("liquid density", density)},
      wave_speed_{Details::positive("wave speed", wave_speed)}
    {}

    Field length() const
    {
      return length_;
    }

    Field area() const
    {
      return area_;
    }

    Field density() const
    {
      return density_;
    }

    Field wave_speed() const
    {
      return wave_speed_;
    }

    /// 1/m.
    Field inertance() const
    {
      return length_ / area_;
    }

    /// Mass that the line takes up per pressure, kg/Pa.
    Field compliance() const
    {
      return area_ * length_ / (wave_speed_ * wave_speed_);
    }

    /// Pressure over mass flow in a wave, 1/(m s).
    Field impedance() const
    {
      return wave_speed_ / area_;
    }

    /// From end to end, s.
    Field travel_time() const
    {
      return length_ / wave_speed_;
    }

    /// Joukowsky's surge, Pa.
    /// \param mass_flow_reduction kg/s.
    Field sudden_closure_pressure_rise(const Field mass_flow_reduction) const
    {
      return impedance() * mass_flow_reduction;
    }

    /// The highest surge when the flow falls linearly, Pa.
    /// \param closing_time s.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    Field linear_closure_pressure_rise(
      const Field mass_flow_reduction,
      const Field closing_time) const
    {
      Details::not_negative("closing time", closing_time);
      const Field reflection_time {static_cast<Field>(2) * travel_time()};
      const Field sudden {sudden_closure_pressure_rise(mass_flow_reduction)};
      return closing_time > reflection_time ?
        sudden * (reflection_time / closing_time) :
        sudden;
    }

    /// Of the line between a tank and a compliance, rad/s, (7.6).
    /// \param mode From 1.
    /// \param end_compliance kg/Pa, zero for a closed end.
    /// \throws FeedSystemError<Field>::InvalidArgument, ::DidNotConverge.
    Field natural_frequency(
      const std::size_t mode,
      const Field end_compliance) const
    {
      Details::not_negative("end compliance", end_compliance);
      if (mode == 0)
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "mode",
          static_cast<Field>(0)};
      }
      const Field zero {static_cast<Field>(0)};
      const Field pi {std::numbers::pi_v<Field>};
      const Field half {static_cast<Field>(1.0 / 2.0)};
      const Field below {static_cast<Field>(mode - 1) * pi};
      Field beyond {half * pi};
      if (end_compliance > zero)
      {
        const Field ratio {compliance() / end_compliance};
        try
        {
          beyond = Numerical::RootFinding::brent_root(
            [below, ratio](const Field x)
            {
              return (below + x) * std::sin(x) - ratio * std::cos(x);
            },
            zero,
            beyond,
            std::numeric_limits<Field>::min(),
            root_iterations);
        }
        catch (const std::exception&)
        {
          throw typename FeedSystemError<Field>::DidNotConverge {};
        }
      }
      return (below + beyond) / travel_time();
    }

  private:

    static constexpr int root_iterations {200};

    Field length_;
    Field area_;
    Field density_;
    Field wave_speed_;
};

/// What the lower end of a line does.
template <std::floating_point Field = double>
struct LineOutlet
{
  /// A pump or valve that passes this, kg/s.
  struct MassFlow
  {
    Field value;
  };

  /// An opening to a pressure that does not change.
  struct Orifice
  {
    Field effective_area; ///< Discharge coefficient included, m^2.
    Field back_pressure; ///< Pa
  };

  using Any = std::variant<MassFlow, Orifice>;
};

/// Pressure and flow along a line in time, on the characteristics (7.4).
template <std::floating_point Field = double>
class LineTransient
{
  public:

    /// Steady flow.
    /// \param wave_speed m/s.
    /// \param segments The number of pieces of the line, from 1.
    /// \param inlet_pressure At the tank's outlet, Pa.
    /// \param axial_acceleration m/s^2.
    /// \param mass_flow kg/s.
    /// \throws FeedSystemError<Field>::InvalidArgument, ::ColumnSeparation.
    static LineTransient steady(
      const FeedLine<Field>& pipe,
      const LineLiquid<Field>& liquid,
      const Field wave_speed,
      const std::size_t segments,
      const Field inlet_pressure,
      const Field axial_acceleration,
      const Field mass_flow)
    {
      if (segments == 0)
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "number of segments",
          static_cast<Field>(0)};
      }
      Details::not_negative("inlet pressure", inlet_pressure);
      Details::finite("axial acceleration", axial_acceleration);
      LineTransient line {pipe, liquid, wave_speed, segments};
      const Field fall {line.pressure_fall(mass_flow, axial_acceleration)};
      for (std::size_t i {0}; i <= segments; ++i)
      {
        line.pressure_.push_back(
          inlet_pressure - static_cast<Field>(i) * fall);
        line.mass_flow_.push_back(mass_flow);
      }
      line.check(line.pressure_);
      return line;
    }

    /// The time in which a wave crosses one piece, s.
    Field time_step() const
    {
      return line_.travel_time() / static_cast<Field>(segments_);
    }

    /// At the ends of the pieces, from the tank to the pump, Pa.
    const std::vector<Field>& pressure() const
    {
      return pressure_;
    }

    /// At the same points, kg/s.
    const std::vector<Field>& mass_flow() const
    {
      return mass_flow_;
    }

    /// Goes on by time_step(). On an error the state stays as it was.
    /// \param inlet_pressure At the tank's outlet after the step, Pa.
    /// \param axial_acceleration During the step, m/s^2.
    /// \throws FeedSystemError<Field>::InvalidArgument, ::ColumnSeparation.
    void step(
      const Field inlet_pressure,
      const Field axial_acceleration,
      const typename LineOutlet<Field>::Any& outlet)
    {
      Details::not_negative("inlet pressure", inlet_pressure);
      Details::finite("axial acceleration", axial_acceleration);
      const Field half {static_cast<Field>(1.0 / 2.0)};
      const Field impedance {line_.impedance()};
      const std::size_t last {segments_};
      std::vector<Field> down(last + 1);
      std::vector<Field> up(last + 1);
      for (std::size_t i {0}; i < last; ++i)
      {
        down[i + 1] = pressure_[i] + impedance * mass_flow_[i] -
          pressure_fall(mass_flow_[i], axial_acceleration);
        up[i] = pressure_[i + 1] - impedance * mass_flow_[i + 1] +
          pressure_fall(mass_flow_[i + 1], axial_acceleration);
      }
      std::vector<Field> pressure(last + 1);
      std::vector<Field> mass_flow(last + 1);
      pressure[0] = inlet_pressure;
      mass_flow[0] = (inlet_pressure - up[0]) / impedance;
      for (std::size_t i {1}; i < last; ++i)
      {
        pressure[i] = half * (down[i] + up[i]);
        mass_flow[i] = half * (down[i] - up[i]) / impedance;
      }
      mass_flow[last] = outflow(outlet, down[last]);
      pressure[last] = down[last] - impedance * mass_flow[last];
      check(pressure);
      pressure_ = std::move(pressure);
      mass_flow_ = std::move(mass_flow);
    }

  private:

    LineTransient(
      const FeedLine<Field>& pipe,
      const LineLiquid<Field>& liquid,
      const Field wave_speed,
      const std::size_t segments
      ):
      pipe_{pipe},
      liquid_{liquid},
      line_{pipe.length(), pipe.area(), liquid.density(), wave_speed},
      segments_{segments},
      pressure_{},
      mass_flow_{}
    {}

    /// Along one piece in steady flow: Delta x phi, Pa.
    Field pressure_fall(const Field mass_flow, const Field acceleration) const
    {
      return (pipe_.pressure_loss(liquid_, mass_flow) -
        liquid_.density() * acceleration * pipe_.drop()) /
        static_cast<Field>(segments_);
    }

    /// (7.5). \param arriving p + Z mdot of the wave that comes down, Pa.
    Field outflow(
      const typename LineOutlet<Field>::Any& outlet,
      const Field arriving) const
    {
      if (const auto* const flow {
        std::get_if<typename LineOutlet<Field>::MassFlow>(&outlet)})
      {
        return Details::finite("outlet mass flow", flow->value);
      }
      const auto& orifice {
        std::get<typename LineOutlet<Field>::Orifice>(outlet)};
      const Field zero {static_cast<Field>(0)};
      const Field two {static_cast<Field>(2)};
      const Field area {
        Details::not_negative("orifice area", orifice.effective_area)};
      Details::not_negative("back pressure", orifice.back_pressure);
      if (area == zero)
      {
        return zero;
      }
      const Field impedance {line_.impedance()};
      const Field drive {arriving - orifice.back_pressure};
      return two * drive / (impedance + std::sqrt(impedance * impedance +
        two * std::abs(drive) / (liquid_.density() * area * area)));
    }

    void check(const std::vector<Field>& pressure) const
    {
      for (std::size_t i {0}; i < pressure.size(); ++i)
      {
        if (!(pressure[i] >= liquid_.vapor_pressure()))
        {
          throw typename FeedSystemError<Field>::ColumnSeparation {
            i,
            pressure[i]};
        }
      }
    }

    FeedLine<Field> pipe_;
    LineLiquid<Field> liquid_;
    LiquidLine<Field> line_;
    std::size_t segments_;
    std::vector<Field> pressure_;
    std::vector<Field> mass_flow_;
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_LINE_DYNAMICS_H
