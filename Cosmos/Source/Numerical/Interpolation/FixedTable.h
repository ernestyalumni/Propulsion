//------------------------------------------------------------------------------
/// \file FixedTable.h
/// \brief A piecewise linear table of at most CAPACITY knots, for use inside
///   CUDA kernels.
///
/// A plain aggregate: two arrays and the number of places in use. It is the
/// same function as PiecewiseLinear, bit for bit. A table that nobody filled
/// has count = 0; it returns NaN and reads nothing.
///
/// The ends are held constant. That suits a drag coefficient above the last
/// Mach number and is wrong for an enthalpy: the caller has to know which.
///
/// Derivation: documents/derivations/NumericalFoundations.md, sections 7.1 and
/// 7.3. Rust twin: cosmos_numerical::interpolation::fixed_table.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_INTERPOLATION_FIXED_TABLE_H
#define NUMERICAL_INTERPOLATION_FIXED_TABLE_H

#include "Numerical/Interpolation/Knots.h"
#include "Utilities/HostDevice.h"

#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace Numerical
{
namespace Interpolation
{

namespace Details
{

/// A variable, because nvcc does not call numeric_limits in device code.
template <std::floating_point Field>
inline constexpr Field not_a_number {std::numeric_limits<Field>::quiet_NaN()};

} // namespace Details

template <std::floating_point Field, int CAPACITY>
struct FixedTable
{
  static_assert(CAPACITY > 0);

  Field abscissae[CAPACITY];
  Field ordinates[CAPACITY];
  int count;

  /// Host only. The places that are not used are zero.
  /// \throws std::invalid_argument for the knots PiecewiseLinear refuses, and
  ///   for more of them than CAPACITY.
  static FixedTable from_knots(
    const std::vector<Field>& abscissae,
    const std::vector<Field>& ordinates)
  {
    check_knots(abscissae, ordinates, 1);
    if (abscissae.size() > static_cast<std::size_t>(CAPACITY))
    {
      throw std::invalid_argument(
        "FixedTable: " + std::to_string(abscissae.size()) +
        " knots in a table for " + std::to_string(CAPACITY));
    }
    FixedTable table {};
    table.count = static_cast<int>(abscissae.size());
    for (int i {0}; i < table.count; ++i)
    {
      table.abscissae[i] = abscissae[static_cast<std::size_t>(i)];
      table.ordinates[i] = ordinates[static_cast<std::size_t>(i)];
    }
    return table;
  }

  COSMOS_HOST_DEVICE Field value(const Field x) const
  {
    if (count < 1 || count > CAPACITY)
    {
      return Details::not_a_number<Field>;
    }
    const Location<Field> at {locate(abscissae, count, x)};
    return between(ordinates[at.lower], ordinates[at.upper], at.fraction);
  }
};

} // namespace Interpolation
} // namespace Numerical

#endif // NUMERICAL_INTERPOLATION_FIXED_TABLE_H
