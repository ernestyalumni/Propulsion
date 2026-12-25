//------------------------------------------------------------------------------
/// \file DenseMatrix.h
/// \brief A real matrix, row by row in one vector, for problems whose size is
///   known only at run time.
///
/// Host only, because it allocates. A CUDA kernel uses Algebra::FixedSize or
/// CholeskyFactorization.
///
/// A wrong index or shape is a mistake in the calling code. It throws in every
/// build: an assert is gone in Release, and what follows is then undefined.
///
/// Derivation: documents/derivations/NumericalFoundations.md, sections 2 and 9.
/// Rust twin: cosmos_numerical::linear_algebra::dense_matrix.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_LINEAR_ALGEBRA_DENSE_MATRIX_H
#define NUMERICAL_LINEAR_ALGEBRA_DENSE_MATRIX_H

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace Numerical
{
namespace LinearAlgebra
{

template <std::floating_point Field = double>
class DenseMatrix
{
  public:

    static DenseMatrix zeros(const std::size_t rows, const std::size_t columns)
    {
      return DenseMatrix {rows, columns};
    }

    static DenseMatrix identity(const std::size_t size)
    {
      DenseMatrix result {size, size};
      for (std::size_t i {0}; i < size; ++i)
      {
        result.set(i, i, static_cast<Field>(1));
      }
      return result;
    }

    /// \throws std::invalid_argument if there is no row, no column, or a row of
    ///   another length than the first.
    static DenseMatrix from_rows(const std::vector<std::vector<Field>>& rows)
    {
      if (rows.empty() || rows.front().empty())
      {
        throw std::invalid_argument("DenseMatrix: no entries");
      }
      DenseMatrix result {rows.size(), rows.front().size()};
      for (std::size_t i {0}; i < rows.size(); ++i)
      {
        if (rows[i].size() != result.columns_)
        {
          throw std::invalid_argument(
            "DenseMatrix: row " + std::to_string(i) + " has " +
            std::to_string(rows[i].size()) + " entries, the first has " +
            std::to_string(result.columns_));
        }
        for (std::size_t j {0}; j < result.columns_; ++j)
        {
          result.set(i, j, rows[i][j]);
        }
      }
      return result;
    }

    std::size_t rows() const
    {
      return rows_;
    }

    std::size_t columns() const
    {
      return columns_;
    }

    bool is_square() const
    {
      return rows_ == columns_;
    }

    Field get(const std::size_t row, const std::size_t column) const
    {
      return entries_[index(row, column)];
    }

    void set(const std::size_t row, const std::size_t column, const Field value)
    {
      entries_[index(row, column)] = value;
    }

    /// The step of an assembly: entry += value.
    void add_to(
      const std::size_t row,
      const std::size_t column,
      const Field value)
    {
      entries_[index(row, column)] += value;
    }

    std::vector<Field> row(const std::size_t row) const
    {
      std::vector<Field> result(columns_, static_cast<Field>(0));
      for (std::size_t j {0}; j < columns_; ++j)
      {
        result[j] = get(row, j);
      }
      return result;
    }

    std::vector<Field> column(const std::size_t column) const
    {
      std::vector<Field> result(rows_, static_cast<Field>(0));
      for (std::size_t i {0}; i < rows_; ++i)
      {
        result[i] = get(i, column);
      }
      return result;
    }

    DenseMatrix transpose() const
    {
      DenseMatrix result {columns_, rows_};
      for (std::size_t i {0}; i < rows_; ++i)
      {
        for (std::size_t j {0}; j < columns_; ++j)
        {
          result.set(j, i, get(i, j));
        }
      }
      return result;
    }

    /// (*this) right.
    /// \throws std::invalid_argument if right has not as many rows as this has
    ///   columns.
    DenseMatrix multiply(const DenseMatrix& right) const
    {
      if (columns_ != right.rows_)
      {
        throw std::invalid_argument(
          "DenseMatrix: " + std::to_string(columns_) + " columns times " +
          std::to_string(right.rows_) + " rows");
      }
      DenseMatrix result {rows_, right.columns_};
      for (std::size_t i {0}; i < rows_; ++i)
      {
        for (std::size_t j {0}; j < right.columns_; ++j)
        {
          Field sum {static_cast<Field>(0)};
          for (std::size_t k {0}; k < columns_; ++k)
          {
            sum += get(i, k) * right.get(k, j);
          }
          result.set(i, j, sum);
        }
      }
      return result;
    }

    std::vector<Field> multiply_vector(const std::vector<Field>& vector) const
    {
      if (columns_ != vector.size())
      {
        throw std::invalid_argument(
          "DenseMatrix: " + std::to_string(columns_) + " columns times " +
          std::to_string(vector.size()) + " components");
      }
      std::vector<Field> result(rows_, static_cast<Field>(0));
      for (std::size_t i {0}; i < rows_; ++i)
      {
        for (std::size_t j {0}; j < columns_; ++j)
        {
          result[i] += get(i, j) * vector[j];
        }
      }
      return result;
    }

    /// max |a_ij|, 0 without entries, or the magnitude of the first entry that
    /// is not finite: a norm must not hide a NaN.
    Field maximum_absolute_entry() const
    {
      Field largest {static_cast<Field>(0)};
      for (const Field entry : entries_)
      {
        const Field magnitude {std::abs(entry)};
        if (!std::isfinite(magnitude))
        {
          return magnitude;
        }
        largest = std::max(largest, magnitude);
      }
      return largest;
    }

    bool operator==(const DenseMatrix&) const = default;

  private:

    DenseMatrix(const std::size_t rows, const std::size_t columns):
      rows_{rows},
      columns_{columns},
      entries_(rows * columns, static_cast<Field>(0))
    {}

    std::size_t index(const std::size_t row, const std::size_t column) const
    {
      if (row >= rows_ || column >= columns_)
      {
        throw std::out_of_range(
          "DenseMatrix: entry (" + std::to_string(row) + ", " +
          std::to_string(column) + ") of a " + std::to_string(rows_) + " x " +
          std::to_string(columns_) + " matrix");
      }
      return row * columns_ + column;
    }

    std::size_t rows_;
    std::size_t columns_;
    std::vector<Field> entries_;
};

/// Shared by the factorizations.
/// \throws std::invalid_argument if the matrix has no entries, is not square,
///   or has an entry that is not finite.
template <std::floating_point Field>
void check_square_and_finite(
  const DenseMatrix<Field>& matrix,
  const std::string& name)
{
  if (matrix.rows() == 0 || matrix.columns() == 0)
  {
    throw std::invalid_argument(name + " has no entries");
  }
  if (!matrix.is_square())
  {
    throw std::invalid_argument(
      name + " is " + std::to_string(matrix.rows()) + " x " +
      std::to_string(matrix.columns()) + ", not square");
  }
  for (std::size_t i {0}; i < matrix.rows(); ++i)
  {
    for (std::size_t j {0}; j < matrix.columns(); ++j)
    {
      if (!std::isfinite(matrix.get(i, j)))
      {
        throw std::invalid_argument(
          name + " has an entry that is not finite in row " +
          std::to_string(i) + ", column " + std::to_string(j));
      }
    }
  }
}

} // namespace LinearAlgebra
} // namespace Numerical

#endif // NUMERICAL_LINEAR_ALGEBRA_DENSE_MATRIX_H
