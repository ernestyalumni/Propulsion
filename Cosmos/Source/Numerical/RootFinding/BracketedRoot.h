//------------------------------------------------------------------------------
/// \file BracketedRoot.h
/// \brief One equation f(x) = 0 between two points where f has opposite signs:
///   Brent's method.
///
/// b is the best point, a the one before it, and c lies across the root. With
/// m = (c - b) / 2, s = f_b / f_a, u = f_a / f_c and r = f_b / f_c the inverse
/// parabola through the three points crosses zero at b + p / q,
///   -p = s (2 m u (u - r) - (b - a) (r - 1)),   q = (u - 1) (r - 1) (s - 1).
/// The step is taken only if it stays within 3/4 of the way to c and is under
/// half the step before last. Otherwise the bracket is halved, so the search
/// cannot fail to end, whatever f is.
///
/// A pole looks like a root: 1/x on [-1, 1.5] returns a point next to 0. Where
/// that can happen the caller checks f at the result.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 5.
/// Rust twin: cosmos_numerical::root_finding::bracketed.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_ROOT_FINDING_BRACKETED_ROOT_H
#define NUMERICAL_ROOT_FINDING_BRACKETED_ROOT_H

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <string>

namespace Numerical
{
namespace RootFinding
{

/// Why no root was returned. Input that is merely out of range throws a plain
/// std::invalid_argument.
template <std::floating_point Field = double>
struct BracketedRootError
{
  /// f has the same sign at both ends.
  struct NotBracketed : public std::invalid_argument
  {
    NotBracketed(const Field at_lower, const Field at_upper):
      std::invalid_argument{
        "brent_root: no change of sign between " + std::to_string(at_lower) +
        " and " + std::to_string(at_upper)},
      value_at_lower{at_lower},
      value_at_upper{at_upper}
    {}

    Field value_at_lower;
    Field value_at_upper;
  };

  /// f(abscissa) is NaN.
  struct NotANumber : public std::runtime_error
  {
    explicit NotANumber(const Field x):
      std::runtime_error{
        "brent_root: the function is NaN at " + std::to_string(x)},
      abscissa{x}
    {}

    Field abscissa;
  };

  /// The iterations are used up. estimate is the best point so far.
  struct DidNotConverge : public std::runtime_error
  {
    explicit DidNotConverge(const Field x):
      std::runtime_error{
        "brent_root: no convergence, best point " + std::to_string(x)},
      estimate{x}
    {}

    Field estimate;
  };
};

/// \param f Continuous on [lower, upper]. An infinite value has a sign and is
///   allowed.
/// \param tolerance Absolute, in the unit of x. Zero asks for full precision;
///   if the root may be 0, give a positive one.
/// \param maximum_iterations Allow four times
///   log2((upper - lower) / tolerance).
/// \return b with |b - root| <= tolerance + 4 eps |b|.
/// \throws std::invalid_argument if lower < upper fails, an end is not finite,
///   or the tolerance is negative or not finite.
/// \throws BracketedRootError<Field>::NotBracketed, ::NotANumber,
///   ::DidNotConverge.
template <std::floating_point Field, typename Function>
requires std::invocable<Function&, Field>
Field brent_root(
  Function&& f,
  const Field lower,
  const Field upper,
  const Field tolerance,
  const int maximum_iterations)
{
  using Error = BracketedRootError<Field>;
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field three {static_cast<Field>(3)};
  const Field half {one / two};
  const Field epsilon {std::numeric_limits<Field>::epsilon()};

  if (!std::isfinite(lower) || !std::isfinite(upper) || !(lower < upper))
  {
    throw std::invalid_argument("brent_root: the interval is not valid");
  }
  if (!std::isfinite(tolerance) || !(tolerance >= zero))
  {
    throw std::invalid_argument("brent_root: the tolerance is not valid");
  }
  const auto value_at = [&f](const Field x) -> Field
  {
    const Field value {static_cast<Field>(f(x))};
    if (std::isnan(value))
    {
      throw typename Error::NotANumber {x};
    }
    return value;
  };

  Field a {lower};
  Field b {upper};
  Field f_a {value_at(a)};
  Field f_b {value_at(b)};
  if (f_a == zero)
  {
    return a;
  }
  if (f_b == zero)
  {
    return b;
  }
  if ((f_a > zero) == (f_b > zero))
  {
    throw typename Error::NotBracketed {f_a, f_b};
  }

  Field c {a};
  Field f_c {f_a};
  // The last step and the one before it.
  Field d {b - a};
  Field e {d};
  for (int iteration {0}; ; ++iteration)
  {
    if (std::abs(f_c) < std::abs(f_b))
    {
      a = b;
      b = c;
      c = a;
      f_a = f_b;
      f_b = f_c;
      f_c = f_a;
    }
    const Field shortest_step {two * epsilon * std::abs(b) + half * tolerance};
    // The halves first: the distance itself may overflow.
    const Field m {half * c - half * b};
    if (std::abs(m) <= shortest_step || f_b == zero)
    {
      return b;
    }
    if (iteration >= maximum_iterations)
    {
      throw typename Error::DidNotConverge {b};
    }

    if (std::abs(e) < shortest_step || std::abs(f_a) <= std::abs(f_b))
    {
      d = m;
      e = m;
    }
    else
    {
      const Field s {f_b / f_a};
      Field p {zero};
      Field q {zero};
      if (a == c)
      {
        p = two * m * s;
        q = one - s;
      }
      else
      {
        const Field u {f_a / f_c};
        const Field r {f_b / f_c};
        p = s * (two * m * u * (u - r) - (b - a) * (r - one));
        q = (u - one) * (r - one) * (s - one);
      }
      if (p > zero)
      {
        q = -q;
      }
      else
      {
        p = -p;
      }
      if (two * p < std::min(
        three * m * q - std::abs(shortest_step * q),
        std::abs(e * q)))
      {
        e = d;
        d = p / q;
      }
      else
      {
        d = m;
        e = m;
      }
    }

    a = b;
    f_a = f_b;
    if (std::abs(d) > shortest_step)
    {
      b += d;
    }
    else
    {
      b += m > zero ? shortest_step : -shortest_step;
    }
    f_b = value_at(b);
    if ((f_b > zero) == (f_c > zero) && f_b != zero)
    {
      c = a;
      f_c = f_a;
      d = b - a;
      e = d;
    }
  }
}

} // namespace RootFinding
} // namespace Numerical

#endif // NUMERICAL_ROOT_FINDING_BRACKETED_ROOT_H
