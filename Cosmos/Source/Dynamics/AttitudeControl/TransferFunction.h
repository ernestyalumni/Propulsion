//------------------------------------------------------------------------------
/// \file TransferFunction.h
/// \brief Frequency-domain analysis on the host: complex numbers, real
///   polynomials with Routh's stability test, transfer functions, and the gain
///   and phase crossings of a loop.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, sections 5.7, 9.3
/// and 11. None of this runs in flight, so it may allocate.
///
/// Rust twin: cosmos_dynamics::attitude_control, transfer_function.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_ATTITUDE_CONTROL_TRANSFER_FUNCTION_H
#define DYNAMICS_ATTITUDE_CONTROL_TRANSFER_FUNCTION_H

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Dynamics
{
namespace AttitudeControl
{

template <std::floating_point Field = double>
struct Complex
{
  Field real;
  Field imaginary;

  /// j omega, a point of the imaginary axis.
  static Complex from_angular_frequency(const Field angular_frequency)
  {
    return Complex {static_cast<Field>(0), angular_frequency};
  }

  Field magnitude() const
  {
    return std::sqrt(real * real + imaginary * imaginary);
  }

  /// The angle from the positive real axis, rad, in (-pi, pi].
  Field argument() const
  {
    return std::atan2(imaginary, real);
  }

  friend Complex operator+(const Complex& a, const Complex& b)
  {
    return Complex {a.real + b.real, a.imaginary + b.imaginary};
  }

  friend Complex operator-(const Complex& a, const Complex& b)
  {
    return Complex {a.real - b.real, a.imaginary - b.imaginary};
  }

  friend Complex operator*(const Complex& a, const Complex& b)
  {
    return Complex {
      a.real * b.real - a.imaginary * b.imaginary,
      a.real * b.imaginary + a.imaginary * b.real};
  }

  friend Complex operator/(const Complex& a, const Complex& b)
  {
    const Field square {b.real * b.real + b.imaginary * b.imaginary};
    return Complex {
      (a.real * b.real + a.imaginary * b.imaginary) / square,
      (a.imaginary * b.real - a.real * b.imaginary) / square};
  }
};

/// A real polynomial, coefficients in ascending powers of s.
template <std::floating_point Field = double>
class Polynomial
{
  public:

    /// Leading zeros are dropped.
    explicit Polynomial(std::vector<Field> ascending_coefficients):
      coefficients_{std::move(ascending_coefficients)}
    {
      while (!coefficients_.empty() &&
        coefficients_.back() == static_cast<Field>(0))
      {
        coefficients_.pop_back();
      }
    }

    const std::vector<Field>& coefficients() const
    {
      return coefficients_;
    }

    /// Nothing for the zero polynomial.
    std::optional<std::size_t> degree() const
    {
      if (coefficients_.empty())
      {
        return std::nullopt;
      }
      return coefficients_.size() - 1;
    }

    Polynomial sum(const Polynomial& other) const
    {
      std::vector<Field> result(
        std::max(coefficients_.size(), other.coefficients_.size()),
        static_cast<Field>(0));
      for (std::size_t i {0}; i < coefficients_.size(); ++i)
      {
        result[i] += coefficients_[i];
      }
      for (std::size_t i {0}; i < other.coefficients_.size(); ++i)
      {
        result[i] += other.coefficients_[i];
      }
      return Polynomial {std::move(result)};
    }

    Polynomial scaled(const Field factor) const
    {
      std::vector<Field> result {coefficients_};
      for (Field& coefficient : result)
      {
        coefficient *= factor;
      }
      return Polynomial {std::move(result)};
    }

    Polynomial product(const Polynomial& other) const
    {
      if (coefficients_.empty() || other.coefficients_.empty())
      {
        return Polynomial {{}};
      }
      std::vector<Field> result(
        coefficients_.size() + other.coefficients_.size() - 1,
        static_cast<Field>(0));
      for (std::size_t i {0}; i < coefficients_.size(); ++i)
      {
        for (std::size_t j {0}; j < other.coefficients_.size(); ++j)
        {
          result[i + j] += coefficients_[i] * other.coefficients_[j];
        }
      }
      return Polynomial {std::move(result)};
    }

    /// Horner's rule.
    Complex<Field> value(const Complex<Field>& s) const
    {
      const Field zero {static_cast<Field>(0)};
      Complex<Field> result {zero, zero};
      for (std::size_t i {coefficients_.size()}; i > 0; --i)
      {
        result = result * s + Complex<Field> {coefficients_[i - 1], zero};
      }
      return result;
    }

    /// Whether every root has a negative real part, from the signs of the first
    /// column of the Routh array.
    ///
    /// A zero in that column means a root on the imaginary axis or in the right
    /// half plane, so the answer is false. A nonzero constant has no roots and
    /// is Hurwitz; the zero polynomial is not.
    bool is_hurwitz() const
    {
      if (coefficients_.empty() || !std::isfinite(coefficients_.back()))
      {
        return false;
      }
      // Normalizing makes every entry of the first column positive for a
      // Hurwitz polynomial.
      const Field leading {coefficients_.back()};
      std::vector<Field> upper;
      std::vector<Field> lower;
      for (std::size_t i {0}; i < coefficients_.size(); ++i)
      {
        const Field entry {
          coefficients_[coefficients_.size() - 1 - i] / leading};
        (i % 2 == 0 ? upper : lower).push_back(entry);
      }
      while (!lower.empty())
      {
        const Field pivot {lower.front()};
        if (!(pivot > static_cast<Field>(0)))
        {
          return false;
        }
        std::vector<Field> next;
        for (std::size_t i {1}; i < upper.size(); ++i)
        {
          next.push_back(i < lower.size() ?
            upper[i] - upper[0] * lower[i] / pivot : upper[i]);
        }
        upper = std::move(lower);
        lower = std::move(next);
      }
      return true;
    }

  private:

    std::vector<Field> coefficients_;
};

template <std::floating_point Field = double>
struct TransferFunction
{
  Polynomial<Field> numerator;
  Polynomial<Field> denominator;

  Complex<Field> value(const Complex<Field>& s) const
  {
    return numerator.value(s) / denominator.value(s);
  }

  Complex<Field> frequency_response(const Field angular_frequency) const
  {
    return value(Complex<Field>::from_angular_frequency(angular_frequency));
  }

  TransferFunction in_series_with(const TransferFunction& next) const
  {
    return TransferFunction {
      numerator.product(next.numerator),
      denominator.product(next.denominator)};
  }

  /// denominator + numerator: its roots are the poles of the loop closed with
  /// this as the loop gain, under negative feedback, (9.5). Nothing is
  /// cancelled.
  Polynomial<Field> closed_loop_polynomial() const
  {
    return denominator.sum(numerator);
  }
};

/// Where the magnitude of a loop gain passes through one.
template <std::floating_point Field = double>
struct GainCrossing
{
  /// rad/s.
  Field angular_frequency;
  /// pi plus the argument of the loop gain, in (-pi, pi], rad. For negative
  /// feedback this is the phase the loop may lose (if positive) or gain (if
  /// negative) before it reaches -1.
  Field phase_margin;
};

/// Where a loop gain is real and negative.
template <std::floating_point Field = double>
struct PhaseCrossing
{
  /// rad/s.
  Field angular_frequency;
  /// The magnitude of the loop gain there. Its reciprocal is the gain margin.
  Field magnitude;
};

/// Halvings of a bracket around a crossing. 60 of them shrink any bracket by
/// 2^60, below the spacing of double-precision numbers.
inline constexpr int CROSSING_BISECTIONS {60};

/// The sign changes of `function` between neighbours of samples + 1
/// logarithmically spaced points from lowest to highest, both included, refined
/// by bisection.
template <std::floating_point Field, typename Function>
std::vector<Field> sign_changes(
  const Function& function,
  const Field lowest,
  const Field highest,
  const int samples)
{
  const Field zero {static_cast<Field>(0)};
  if (!(lowest > zero && highest > lowest && std::isfinite(highest)) ||
    samples < 1)
  {
    throw std::invalid_argument(
      "A crossing search needs 0 < lowest < highest and at least one interval");
  }
  const Field ratio {highest / lowest};
  std::vector<Field> found;
  Field left {lowest};
  bool left_is_positive {function(left) > zero};
  for (int i {1}; i <= samples; ++i)
  {
    const Field right {lowest * std::pow(
      ratio, static_cast<Field>(i) / static_cast<Field>(samples))};
    const bool right_is_positive {function(right) > zero};
    if (right_is_positive != left_is_positive)
    {
      Field a {left};
      Field b {right};
      for (int k {0}; k < CROSSING_BISECTIONS; ++k)
      {
        const Field middle {(a + b) / static_cast<Field>(2)};
        if ((function(middle) > zero) == left_is_positive)
        {
          a = middle;
        }
        else
        {
          b = middle;
        }
      }
      found.push_back((a + b) / static_cast<Field>(2));
    }
    left = right;
    left_is_positive = right_is_positive;
  }
  return found;
}

/// The gain crossings of `loop_gain`, a function from rad/s to Complex, between
/// `lowest` and `highest`, rad/s. Throws std::invalid_argument unless
/// 0 < lowest < highest and samples is positive.
///
/// Two crossings between neighbouring samples are missed: a mode with damping
/// ratio zeta is resolved by a spacing well below zeta relative.
template <std::floating_point Field, typename LoopGain>
std::vector<GainCrossing<Field>> gain_crossings(
  const LoopGain& loop_gain,
  const Field lowest,
  const Field highest,
  const int samples)
{
  const auto indicator = [&loop_gain](const Field angular_frequency)
  {
    return loop_gain(angular_frequency).magnitude() - static_cast<Field>(1);
  };
  std::vector<GainCrossing<Field>> crossings;
  for (const Field w : sign_changes(indicator, lowest, highest, samples))
  {
    // The argument of -L: pi away from that of L, already in (-pi, pi].
    const Complex<Field> gain {loop_gain(w)};
    crossings.push_back(GainCrossing<Field> {
      w,
      Complex<Field> {-gain.real, -gain.imaginary}.argument()});
  }
  return crossings;
}

/// The phase crossings of `loop_gain` in the same sense: its imaginary part
/// changes sign while its real part is negative.
template <std::floating_point Field, typename LoopGain>
std::vector<PhaseCrossing<Field>> phase_crossings(
  const LoopGain& loop_gain,
  const Field lowest,
  const Field highest,
  const int samples)
{
  const auto indicator = [&loop_gain](const Field angular_frequency)
  {
    return loop_gain(angular_frequency).imaginary;
  };
  std::vector<PhaseCrossing<Field>> crossings;
  for (const Field w : sign_changes(indicator, lowest, highest, samples))
  {
    const Complex<Field> gain {loop_gain(w)};
    if (gain.real < static_cast<Field>(0))
    {
      crossings.push_back(PhaseCrossing<Field> {w, gain.magnitude()});
    }
  }
  return crossings;
}

} // namespace AttitudeControl
} // namespace Dynamics

#endif // DYNAMICS_ATTITUDE_CONTROL_TRANSFER_FUNCTION_H
