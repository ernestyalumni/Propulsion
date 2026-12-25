//------------------------------------------------------------------------------
/// \file BilinearTable.h
/// \brief A map of two variables known on a grid, for example an aerodynamic
///   coefficient of Mach number and angle of attack.
///
/// Rows follow the first variable, columns the second. Linear along the two
/// rows, then linear between them. The result a + b x + c y + d x y of one cell
/// meets its neighbours without a jump, and each variable is held at its ends.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 7.2.
/// Rust twin: cosmos_numerical::interpolation::bilinear_table.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_INTERPOLATION_BILINEAR_TABLE_H
#define NUMERICAL_INTERPOLATION_BILINEAR_TABLE_H

#include "Numerical/Interpolation/Knots.h"
#include "Numerical/LinearAlgebra/DenseMatrix.h"

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Numerical
{
namespace Interpolation
{

template <std::floating_point Field = double>
class BilinearTable
{
  public:

    /// \param values Entry (i, j) belongs to first[i] and second[j].
    /// \throws std::invalid_argument if the shape does not fit, a variable does
    ///   not increase, or a number is not finite.
    BilinearTable(
      std::vector<Field> first,
      std::vector<Field> second,
      LinearAlgebra::DenseMatrix<Field> values
      ):
      first_{std::move(first)},
      second_{std::move(second)},
      values_{std::move(values)}
    {
      check_abscissae(first_, 1);
      check_abscissae(second_, 1);
      if (values_.rows() != first_.size() ||
        values_.columns() != second_.size())
      {
        throw std::invalid_argument(
          "BilinearTable: " + std::to_string(values_.rows()) + " x " +
          std::to_string(values_.columns()) + " values on a grid of " +
          std::to_string(first_.size()) + " x " +
          std::to_string(second_.size()));
      }
      std::vector<Field> row_by_row;
      row_by_row.reserve(values_.rows() * values_.columns());
      for (std::size_t i {0}; i < values_.rows(); ++i)
      {
        for (std::size_t j {0}; j < values_.columns(); ++j)
        {
          row_by_row.push_back(values_.get(i, j));
        }
      }
      check_values(row_by_row);
    }

    Field value(const Field first, const Field second) const
    {
      const Location<Field> row {
        locate(first_.data(), static_cast<int>(first_.size()), first)};
      const Location<Field> column {
        locate(second_.data(), static_cast<int>(second_.size()), second)};
      return between(
        along_row(row.lower, column),
        along_row(row.upper, column),
        row.fraction);
    }

  private:

    Field along_row(const int row, const Location<Field>& column) const
    {
      return between(
        values_.get(
          static_cast<std::size_t>(row),
          static_cast<std::size_t>(column.lower)),
        values_.get(
          static_cast<std::size_t>(row),
          static_cast<std::size_t>(column.upper)),
        column.fraction);
    }

    std::vector<Field> first_;
    std::vector<Field> second_;
    LinearAlgebra::DenseMatrix<Field> values_;
};

} // namespace Interpolation
} // namespace Numerical

#endif // NUMERICAL_INTERPOLATION_BILINEAR_TABLE_H
