//------------------------------------------------------------------------------
/// \file LuFactorization.h
/// \brief P A = L U with partial pivoting, for a general square system.
///
/// L is unit lower triangular with |l_ij| <= 1, U upper triangular, and P a
/// permutation of the rows. Partial pivoting compares entries of one column,
/// hence of different rows: rows in different units have to be scaled first.
///
/// A matrix that is singular in exact arithmetic usually is not after rounding.
/// So success does not prove that A is well conditioned, and the solution has a
/// relative error up to about n eps times the condition number.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 3.
/// Rust twin: cosmos_numerical::linear_algebra::lu.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_LINEAR_ALGEBRA_LU_FACTORIZATION_H
#define NUMERICAL_LINEAR_ALGEBRA_LU_FACTORIZATION_H

#include "Numerical/LinearAlgebra/DenseMatrix.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Numerical
{
namespace LinearAlgebra
{

/// The largest entry left in this column is zero, or a number overflowed on the
/// way to it.
class SingularMatrix : public std::invalid_argument
{
  public:

    explicit SingularMatrix(const std::size_t pivot_index):
      std::invalid_argument{
        "LuFactorization: no pivot in column " + std::to_string(pivot_index)},
      pivot_index_{pivot_index}
    {}

    std::size_t pivot_index() const
    {
      return pivot_index_;
    }

  private:

    std::size_t pivot_index_;
};

template <std::floating_point Field = double>
class LuFactorization
{
  public:

    /// \throws std::invalid_argument if a is empty, not square or not finite.
    /// \throws SingularMatrix with the column that has no pivot.
    static LuFactorization factorize(const DenseMatrix<Field>& a)
    {
      check_square_and_finite(a, "LuFactorization: the matrix");
      return LuFactorization {a};
    }

    std::size_t size() const
    {
      return factors_.rows();
    }

    /// Row i of P A is row permutation()[i] of A.
    const std::vector<std::size_t>& permutation() const
    {
      return permutation_;
    }

    DenseMatrix<Field> lower() const
    {
      DenseMatrix<Field> result {DenseMatrix<Field>::identity(size())};
      for (std::size_t i {0}; i < size(); ++i)
      {
        for (std::size_t j {0}; j < i; ++j)
        {
          result.set(i, j, factors_.get(i, j));
        }
      }
      return result;
    }

    DenseMatrix<Field> upper() const
    {
      DenseMatrix<Field> result {DenseMatrix<Field>::zeros(size(), size())};
      for (std::size_t i {0}; i < size(); ++i)
      {
        for (std::size_t j {i}; j < size(); ++j)
        {
          result.set(i, j, factors_.get(i, j));
        }
      }
      return result;
    }

    /// Solve A x = b through L y = P b and U x = y.
    /// \throws std::invalid_argument if b has not size() components.
    std::vector<Field> solve(const std::vector<Field>& b) const
    {
      if (b.size() != size())
      {
        throw std::invalid_argument(
          "LuFactorization: " + std::to_string(b.size()) +
          " components for a system of " + std::to_string(size()));
      }
      std::vector<Field> x(size(), static_cast<Field>(0));
      for (std::size_t i {0}; i < size(); ++i)
      {
        Field sum {b[permutation_[i]]};
        for (std::size_t k {0}; k < i; ++k)
        {
          sum -= factors_.get(i, k) * x[k];
        }
        x[i] = sum;
      }
      for (std::size_t i {size()}; i-- > 0;)
      {
        Field sum {x[i]};
        for (std::size_t k {i + 1}; k < size(); ++k)
        {
          sum -= factors_.get(i, k) * x[k];
        }
        x[i] = sum / factors_.get(i, i);
      }
      return x;
    }

    /// The product of the pivots, with a change of sign for every exchange.
    Field determinant() const
    {
      Field product {sign_};
      for (std::size_t i {0}; i < size(); ++i)
      {
        product *= factors_.get(i, i);
      }
      return product;
    }

  private:

    explicit LuFactorization(const DenseMatrix<Field>& a):
      factors_{a},
      permutation_(a.rows()),
      sign_{static_cast<Field>(1)}
    {
      std::iota(permutation_.begin(), permutation_.end(), std::size_t {0});
      for (std::size_t k {0}; k < size(); ++k)
      {
        const std::size_t pivot_row {largest_in_column(k)};
        const Field pivot_size {std::abs(factors_.get(pivot_row, k))};
        if (!(pivot_size > static_cast<Field>(0)) ||
          !std::isfinite(pivot_size))
        {
          throw SingularMatrix {k};
        }
        if (pivot_row != k)
        {
          exchange_rows(k, pivot_row);
        }
        eliminate_below(k);
      }
    }

    /// The first row at or below the diagonal with the largest |a_ik|. A NaN
    /// from an overflow is taken at once, so that it is reported.
    std::size_t largest_in_column(const std::size_t k) const
    {
      std::size_t pivot_row {k};
      Field largest {std::abs(factors_.get(k, k))};
      for (std::size_t i {k + 1}; i < size(); ++i)
      {
        const Field candidate {std::abs(factors_.get(i, k))};
        if (candidate > largest || std::isnan(candidate))
        {
          pivot_row = i;
          largest = candidate;
        }
      }
      return pivot_row;
    }

    /// Whole rows, multipliers included.
    void exchange_rows(const std::size_t first, const std::size_t second)
    {
      for (std::size_t j {0}; j < size(); ++j)
      {
        const Field held {factors_.get(first, j)};
        factors_.set(first, j, factors_.get(second, j));
        factors_.set(second, j, held);
      }
      std::swap(permutation_[first], permutation_[second]);
      sign_ = -sign_;
    }

    void eliminate_below(const std::size_t k)
    {
      const Field pivot {factors_.get(k, k)};
      for (std::size_t i {k + 1}; i < size(); ++i)
      {
        const Field multiplier {factors_.get(i, k) / pivot};
        factors_.set(i, k, multiplier);
        for (std::size_t j {k + 1}; j < size(); ++j)
        {
          factors_.add_to(i, j, -(multiplier * factors_.get(k, j)));
        }
      }
    }

    /// U on and above the diagonal, the multipliers of L below it.
    DenseMatrix<Field> factors_;
    std::vector<std::size_t> permutation_;
    Field sign_;
};

} // namespace LinearAlgebra
} // namespace Numerical

#endif // NUMERICAL_LINEAR_ALGEBRA_LU_FACTORIZATION_H
