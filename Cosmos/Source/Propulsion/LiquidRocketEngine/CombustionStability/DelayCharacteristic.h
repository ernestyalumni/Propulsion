//------------------------------------------------------------------------------
/// \file DelayCharacteristic.h
/// \brief The characteristic function of a linear equation with delays: how
///   many roots grow, and which one grows fastest.
///
/// Derivation: documents/derivations/CombustionStability.md, section 8.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::combustion_stability::delay_characteristic.
///
/// F(s) = P_0(s) + sum_j P_j(s) e^(-s tau_j) with real coefficients, given in
/// ascending powers, and with every P_j of lower degree than P_0. The number of
/// roots right of a line comes from the argument principle with a step that
/// cannot lose a turn, so a dominant root carries a proof that no other root
/// lies to the right of it, up to rounding.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_DELAY_CHARACTERISTIC_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_DELAY_CHARACTERISTIC_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace CombustionStability
{

using ThrustChamber::require;

/// Steps along the imaginary axis after which a count gives up. An estimate:
/// it is reached at some hundred thousand unstable roots.
inline constexpr std::size_t maximum_contour_steps {1000000};

/// Newton steps toward a root. Ordinary roots take fewer than ten, double
/// roots one for every bit.
inline constexpr std::size_t maximum_newton_steps {60};

/// Halvings of the bracket around the growth rate.
inline constexpr std::size_t maximum_halvings {200};

/// F counts as zero below this many rounding errors of its largest terms.
inline constexpr double rounding_allowance {64.0};

/// P(s) e^(-s delay).
template <std::floating_point Field = double>
struct DelayTerm
{
  Field delay; ///< s
  std::vector<Field> coefficients; ///< of ascending powers of s
};

template <std::floating_point Field = double>
class DelayCharacteristic
{
  public:

    using Complex = std::complex<Field>;

    /// Throws std::invalid_argument unless every number is finite, no delay is
    /// negative, the undelayed polynomial has at least degree 1 and every
    /// delayed one a lower degree. Zeros of the highest powers do not count.
    DelayCharacteristic(
      std::vector<Field> undelayed,
      std::vector<DelayTerm<Field>> delayed
      ):
      undelayed_{std::move(undelayed)},
      delayed_{}
    {
      drop_leading_zeros(undelayed_);
      require(
        undelayed_.size() >= 2,
        "the undelayed polynomial must contain the variable");
      for (DelayTerm<Field>& term : delayed)
      {
        require(
          term.delay >= static_cast<Field>(0) && std::isfinite(term.delay),
          "a delay must be finite and not negative");
        drop_leading_zeros(term.coefficients);
        require(
          term.coefficients.size() < undelayed_.size(),
          "a delayed polynomial must have a lower degree than the undelayed");
        if (!term.coefficients.empty())
        {
          delayed_.push_back(std::move(term));
        }
      }
    }

    const std::vector<Field>& undelayed() const
    {
      return undelayed_;
    }

    const std::vector<DelayTerm<Field>>& delayed() const
    {
      return delayed_;
    }

    /// F(s)
    Complex value(const Complex& s) const
    {
      Complex sum {horner(undelayed_, s)};
      for (const DelayTerm<Field>& term : delayed_)
      {
        sum += horner(term.coefficients, s) * std::exp(-s * term.delay);
      }
      return sum;
    }

    /// F'(s)
    Complex derivative(const Complex& s) const
    {
      Complex sum {horner_derivative(undelayed_, s)};
      for (const DelayTerm<Field>& term : delayed_)
      {
        sum += (horner_derivative(term.coefficients, s) -
          term.delay * horner(term.coefficients, s)) *
          std::exp(-s * term.delay);
      }
      return sum;
    }

    /// Every root whose real part is not negative lies inside this circle
    /// about the origin.
    Field root_radius() const
    {
      const std::size_t degree {undelayed_.size() - 1};
      const Field leading {std::abs(undelayed_.back())};
      Field radius {static_cast<Field>(0)};
      for (std::size_t k {0}; k < degree; ++k)
      {
        Field sum {std::abs(undelayed_[k])};
        for (const DelayTerm<Field>& term : delayed_)
        {
          if (k < term.coefficients.size())
          {
            sum += std::abs(term.coefficients[k]);
          }
        }
        radius = std::max(radius, std::pow(
          sum / leading,
          static_cast<Field>(1) / static_cast<Field>(degree - k)));
      }
      return static_cast<Field>(2) * radius;
    }

    /// The number of roots with a real part above `real_part`, with their
    /// multiplicity. Throws std::invalid_argument if a root lies on the line,
    /// within rounding, and if the count takes too many steps.
    std::size_t roots_right_of(const Field real_part) const
    {
      require(std::isfinite(real_part), "the real part must be finite");
      const Count count {count_right_of(real_part)};
      require(
        count.outcome != Outcome::root_on_line,
        "a root lies on the line that is to divide the roots");
      require(
        count.outcome == Outcome::counted,
        "the count of the roots takes too many steps");
      return count.roots;
    }

    /// Newton's method. Empty if it does not end at a root.
    std::optional<Complex> root_near(const Complex& start) const
    {
      Complex s {start};
      Complex best {start};
      Field best_excess {std::numeric_limits<Field>::infinity()};
      Field last_step {std::numeric_limits<Field>::infinity()};
      for (std::size_t i {0}; i <= maximum_newton_steps; ++i)
      {
        const Complex f {value(s)};
        const Field excess {std::abs(f) / magnitude(s)};
        if (!std::isfinite(excess))
        {
          break;
        }
        if (excess < best_excess)
        {
          best = s;
          best_excess = excess;
        }
        const Complex slope {derivative(s)};
        if (f == Complex{} || slope == Complex{})
        {
          break;
        }
        const Complex step {f / slope};
        const Field length {std::abs(step)};
        const bool at_rounding {length <=
          static_cast<Field>(1.0e4) * std::numeric_limits<Field>::epsilon() *
            std::abs(s)};
        if (at_rounding && length >= last_step)
        {
          break;
        }
        last_step = length;
        s -= step;
      }
      return best_excess <= residual_tolerance() ?
        std::optional<Complex>{best} : std::nullopt;
    }

    /// The root with the largest real part, the one with a nonnegative
    /// imaginary part of a pair. Throws std::invalid_argument if it cannot be
    /// isolated.
    Complex dominant_root() const
    {
      const Field zero {static_cast<Field>(0)};
      const Field radius {root_radius()};
      if (radius == zero)
      {
        return Complex{};
      }
      const Field epsilon {std::numeric_limits<Field>::epsilon()};
      const Field margin {radius * std::max(
        static_cast<Field>(1.0e-9), static_cast<Field>(1000) * epsilon)};
      const Field wide_margin {
        radius * std::sqrt(static_cast<Field>(1000) * epsilon)};

      Bracket bracket {first_bracket(radius)};
      for (std::size_t i {0}; i < maximum_halvings; ++i)
      {
        const std::optional<Complex> root {
          certified_root(bracket, margin)};
        if (root)
        {
          return *root;
        }
        if (bracket.upper - bracket.lower <= margin ||
          !halve(bracket))
        {
          break;
        }
      }
      const std::optional<Complex> root {certified_root(bracket, wide_margin)};
      require(root.has_value(), "the dominant root cannot be isolated");
      return *root;
    }

  private:

    enum class Outcome
    {
      counted,
      root_on_line,
      too_hard
    };

    struct Count
    {
      Outcome outcome;
      std::size_t roots;
      /// Where on the line the step was shortest, so near which a root is.
      Field closest_frequency;
    };

    /// At least one root lies between the two real parts, none right of upper.
    struct Bracket
    {
      Field lower;
      Field upper;
      Field closest_frequency;
    };

    static void drop_leading_zeros(std::vector<Field>& coefficients)
    {
      for (const Field coefficient : coefficients)
      {
        require(
          std::isfinite(coefficient),
          "the coefficients must be finite");
      }
      while (!coefficients.empty() &&
        coefficients.back() == static_cast<Field>(0))
      {
        coefficients.pop_back();
      }
    }

    static Field residual_tolerance()
    {
      return static_cast<Field>(rounding_allowance) *
        std::numeric_limits<Field>::epsilon();
    }

    static Complex horner(
      const std::vector<Field>& coefficients,
      const Complex& s)
    {
      Complex sum {};
      for (std::size_t k {coefficients.size()}; k-- > 0;)
      {
        sum = sum * s + coefficients[k];
      }
      return sum;
    }

    static Complex horner_derivative(
      const std::vector<Field>& coefficients,
      const Complex& s)
    {
      Complex sum {};
      for (std::size_t k {coefficients.size()}; k-- > 1;)
      {
        sum = sum * s + static_cast<Field>(k) * coefficients[k];
      }
      return sum;
    }

    static Field absolute_sum(
      const std::vector<Field>& coefficients,
      const Field modulus)
    {
      Field sum {static_cast<Field>(0)};
      for (std::size_t k {coefficients.size()}; k-- > 0;)
      {
        sum = sum * modulus + std::abs(coefficients[k]);
      }
      return sum;
    }

    /// Sum of the absolute values of all terms of F(s).
    Field magnitude(const Complex& s) const
    {
      const Field modulus {std::abs(s)};
      Field sum {absolute_sum(undelayed_, modulus)};
      for (const DelayTerm<Field>& term : delayed_)
      {
        sum += absolute_sum(term.coefficients, modulus) *
          std::exp(-s.real() * term.delay);
      }
      return sum;
    }

    /// An upper bound of |F''(i w)| that grows with w.
    Field curvature_bound(const Field frequency) const
    {
      Field sum {polynomial_curvature(
        undelayed_, static_cast<Field>(0), frequency)};
      for (const DelayTerm<Field>& term : delayed_)
      {
        sum += polynomial_curvature(term.coefficients, term.delay, frequency);
      }
      return sum;
    }

    static Field polynomial_curvature(
      const std::vector<Field>& coefficients,
      const Field delay,
      const Field frequency)
    {
      // Horner for sum |p_k| w^k and its first two derivatives.
      const Field two {static_cast<Field>(2)};
      Field value {static_cast<Field>(0)};
      Field first {static_cast<Field>(0)};
      Field half_second {static_cast<Field>(0)};
      for (std::size_t k {coefficients.size()}; k-- > 0;)
      {
        half_second = half_second * frequency + first;
        first = first * frequency + value;
        value = value * frequency + std::abs(coefficients[k]);
      }
      return two * half_second + two * delay * first + delay * delay * value;
    }

    /// F(real_part + z) as a function of z.
    DelayCharacteristic shifted(const Field real_part) const
    {
      DelayCharacteristic result {*this};
      translate(result.undelayed_, real_part);
      for (DelayTerm<Field>& term : result.delayed_)
      {
        translate(term.coefficients, real_part);
        const Field factor {std::exp(-real_part * term.delay)};
        for (Field& coefficient : term.coefficients)
        {
          coefficient *= factor;
        }
      }
      return result;
    }

    /// The coefficients of P(shift + z) by repeated Horner steps.
    static void translate(std::vector<Field>& coefficients, const Field shift)
    {
      for (std::size_t i {0}; i + 1 < coefficients.size(); ++i)
      {
        for (std::size_t k {coefficients.size() - 1}; k-- > i;)
        {
          coefficients[k] += shift * coefficients[k + 1];
        }
      }
    }

    Count count_right_of(const Field real_part) const
    {
      return real_part == static_cast<Field>(0) ?
        count_right_of_axis() : shifted(real_part).count_right_of_axis();
    }

    Count count_right_of_axis() const
    {
      const Field zero {static_cast<Field>(0)};
      const Field pi {std::numbers::pi_v<Field>};
      const Field radius {root_radius()};
      Count count {Outcome::too_hard, 0, zero};
      if (!std::isfinite(radius))
      {
        return count;
      }
      if (radius == zero)
      {
        // F = p s^N, whose roots all lie on the axis.
        count.outcome = Outcome::root_on_line;
        return count;
      }

      Field frequency {zero};
      Field turned {zero};
      Field shortest_step {std::numeric_limits<Field>::infinity()};
      Complex f {value(Complex{zero, frequency})};
      for (std::size_t steps {0}; frequency < radius; ++steps)
      {
        if (steps == maximum_contour_steps)
        {
          return count;
        }
        const Complex s {zero, frequency};
        const Field distance {std::abs(f)};
        const Field slope {std::abs(derivative(s))};
        if (!(distance > residual_tolerance() * magnitude(s)))
        {
          count.outcome = Outcome::root_on_line;
          count.closest_frequency = frequency;
          return count;
        }
        const auto safe_step = [&](const Field curvature)
        {
          return distance / (slope +
            std::sqrt(slope * slope + curvature * distance));
        };
        const Field first_step {safe_step(curvature_bound(frequency))};
        if (first_step < shortest_step)
        {
          shortest_step = first_step;
          count.closest_frequency = frequency;
        }
        const Field remaining {radius - frequency};
        const Field farthest {std::min(first_step, remaining)};
        const Field step {std::min(
          safe_step(curvature_bound(frequency + farthest)), remaining)};
        const Field next {step >= remaining ? radius : frequency + step};
        if (!(next > frequency))
        {
          return count;
        }
        const Complex f_next {value(Complex{zero, next})};
        turned += std::arg(f_next * std::conj(f));
        frequency = next;
        f = f_next;
      }

      // F over its leading term on the arc stays within 1 of 1.
      const std::size_t degree {undelayed_.size() - 1};
      Complex leading {undelayed_.back()};
      for (std::size_t k {0}; k < degree; ++k)
      {
        leading *= Complex{zero, radius};
      }
      const Field excess {std::arg(f / leading)};
      const Field roots {static_cast<Field>(degree) / static_cast<Field>(2) +
        (excess - turned) / pi};
      const Field whole {std::round(roots)};
      if (std::abs(roots - whole) > static_cast<Field>(0.1) ||
        whole < zero)
      {
        return count;
      }
      count.outcome = Outcome::counted;
      count.roots = static_cast<std::size_t>(whole);
      return count;
    }

    /// Around the largest real part: right of zero up to the radius that holds
    /// all such roots, or left of zero as far as the first root.
    Bracket first_bracket(const Field radius) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field two {static_cast<Field>(2)};
      const Count at_zero {count_right_of(zero)};
      require(
        at_zero.outcome != Outcome::too_hard,
        "the roots right of zero cannot be counted");
      if (at_zero.outcome == Outcome::counted && at_zero.roots > 0)
      {
        return Bracket{zero, radius, count_right_of(radius).closest_frequency};
      }
      // A root on the axis itself may have others to the right of it.
      const Field upper {
        at_zero.outcome == Outcome::root_on_line ? radius : zero};
      const Field closest {at_zero.closest_frequency};
      Field distance {static_cast<Field>(1.0e-3) * radius};
      for (const DelayTerm<Field>& term : delayed_)
      {
        // Roots that a delay makes lie a few times its inverse from the axis,
        // and e^(-s delay) must not grow without need.
        distance = std::min(distance, static_cast<Field>(1) / term.delay);
      }
      while (true)
      {
        const Count count {count_right_of(-distance)};
        if (count.outcome == Outcome::root_on_line)
        {
          distance *= static_cast<Field>(1.1);
          continue;
        }
        require(
          count.outcome == Outcome::counted,
          "the roots left of zero cannot be counted");
        if (count.roots > 0)
        {
          return Bracket{-distance, upper, closest};
        }
        distance *= two;
      }
    }

    /// Moves one end of the bracket. False if roots lie on both lines tried.
    bool halve(Bracket& bracket) const
    {
      for (const double fraction : {0.5, 0.6})
      {
        const Field line {bracket.lower + static_cast<Field>(fraction) *
          (bracket.upper - bracket.lower)};
        const Count count {count_right_of(line)};
        if (count.outcome != Outcome::counted)
        {
          continue;
        }
        if (count.roots > 0)
        {
          bracket.lower = line;
        }
        else
        {
          bracket.upper = line;
          bracket.closest_frequency = count.closest_frequency;
        }
        return true;
      }
      return false;
    }

    /// Newton's root from the right end of the bracket, if it lies in the
    /// bracket and no root lies more than `margin` to the right of it.
    std::optional<Complex> certified_root(
      const Bracket& bracket,
      const Field margin) const
    {
      const std::optional<Complex> root {
        root_near(Complex{bracket.upper, bracket.closest_frequency})};
      if (!root ||
        root->real() < bracket.lower - margin ||
        root->real() > bracket.upper + margin)
      {
        return std::nullopt;
      }
      const Count beyond {count_right_of(root->real() + margin)};
      if (beyond.outcome != Outcome::counted || beyond.roots > 0)
      {
        return std::nullopt;
      }
      return Complex{root->real(), std::abs(root->imag())};
    }

    std::vector<Field> undelayed_;
    std::vector<DelayTerm<Field>> delayed_;
};

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_DELAY_CHARACTERISTIC_H
