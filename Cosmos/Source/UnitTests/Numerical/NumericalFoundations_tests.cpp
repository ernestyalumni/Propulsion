//------------------------------------------------------------------------------
/// The numerical foundations against mathematics they were not built from:
/// factorizations in integers, sums over permutations, Sylvester's law of
/// inertia, momentum balances, orthogonality. The Rust twins have their own
/// tests; the golden vectors compare the two.
///
/// Derivation: documents/derivations/NumericalFoundations.md.
//------------------------------------------------------------------------------
#include "Numerical/Interpolation/BilinearTable.h"
#include "Numerical/Interpolation/FixedTable.h"
#include "Numerical/Interpolation/MonotoneCubic.h"
#include "Numerical/Interpolation/PiecewiseLinear.h"
#include "Numerical/LinearAlgebra/CholeskyFactorization.h"
#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/LinearAlgebra/LuFactorization.h"
#include "Numerical/LinearAlgebra/SymmetricEigen.h"
#include "Numerical/Quadrature/GaussLegendre.h"
#include "Numerical/RootFinding/BracketedRoot.h"
#include "Numerical/RootFinding/NewtonSystem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using Numerical::Interpolation::BilinearTable;
using Numerical::Interpolation::FixedTable;
using Numerical::Interpolation::Location;
using Numerical::Interpolation::MonotoneCubic;
using Numerical::Interpolation::PiecewiseLinear;
using Numerical::LinearAlgebra::CholeskyFactorization;
using Numerical::LinearAlgebra::DenseMatrix;
using Numerical::LinearAlgebra::generalized_symmetric_eigen_decomposition;
using Numerical::LinearAlgebra::LuFactorization;
using Numerical::LinearAlgebra::MassNotPositiveDefinite;
using Numerical::LinearAlgebra::NotPositiveDefinite;
using Numerical::LinearAlgebra::SingularMatrix;
using Numerical::LinearAlgebra::symmetric_eigen_decomposition;
using Numerical::Quadrature::GaussLegendreRule;
using Numerical::Quadrature::integrate;
using Numerical::RootFinding::brent_root;
using Numerical::RootFinding::BracketedRootError;
using Numerical::RootFinding::NewtonError;
using Numerical::RootFinding::NewtonScales;
using Numerical::RootFinding::NewtonSettings;
using Numerical::RootFinding::NewtonSolution;
using Numerical::RootFinding::solve_system;
using Numerical::RootFinding::solve_system_with_jacobian;

namespace GoogleUnitTests
{
namespace NumericalFoundations
{

// A CUDA kernel receives these by memcpy.
static_assert(std::is_trivially_copyable_v<CholeskyFactorization<double, 6>>);
static_assert(std::is_trivially_copyable_v<CholeskyFactorization<float, 3>>);
static_assert(std::is_standard_layout_v<CholeskyFactorization<double, 6>>);
static_assert(std::is_aggregate_v<CholeskyFactorization<double, 6>>);
static_assert(std::is_trivially_copyable_v<NotPositiveDefinite<double>>);
static_assert(std::is_trivially_copyable_v<FixedTable<double, 32>>);
static_assert(std::is_trivially_copyable_v<FixedTable<float, 8>>);
static_assert(std::is_standard_layout_v<FixedTable<double, 32>>);
static_assert(std::is_aggregate_v<FixedTable<double, 32>>);
static_assert(std::is_trivially_copyable_v<Location<double>>);

namespace
{

constexpr double epsilon {std::numeric_limits<double>::epsilon()};
constexpr double infinity {std::numeric_limits<double>::infinity()};
constexpr double not_a_number {std::numeric_limits<double>::quiet_NaN()};
constexpr double pi {std::numbers::pi};

using Matrix = DenseMatrix<double>;
using Vector = std::vector<double>;

/// Knuth's MMIX linear congruential generator, so that a test repeats bit for
/// bit.
class Random
{
  public:

    explicit Random(const std::uint64_t seed):
      state_{seed}
    {}

    /// Uniform in [0, 1).
    double uniform()
    {
      state_ = state_ * 6364136223846793005u + 1442695040888963407u;
      return static_cast<double>(state_ >> 11) * 0x1.0p-53;
    }

    double between(const double lower, const double upper)
    {
      return lower + (upper - lower) * uniform();
    }

    Matrix matrix(const std::size_t rows, const std::size_t columns)
    {
      Matrix result {Matrix::zeros(rows, columns)};
      for (std::size_t i {0}; i < rows; ++i)
      {
        for (std::size_t j {0}; j < columns; ++j)
        {
          result.set(i, j, between(-1.0, 1.0));
        }
      }
      return result;
    }

    Matrix symmetric(const std::size_t size)
    {
      const Matrix a {matrix(size, size)};
      Matrix result {a};
      for (std::size_t i {0}; i < size; ++i)
      {
        for (std::size_t j {0}; j < size; ++j)
        {
          result.set(i, j, a.get(i, j) + a.get(j, i));
        }
      }
      return result;
    }

    /// B B^T + 1.
    Matrix positive_definite(const std::size_t size)
    {
      const Matrix b {matrix(size, size)};
      Matrix result {b.multiply(b.transpose())};
      for (std::size_t i {0}; i < size; ++i)
      {
        result.add_to(i, i, 1.0);
      }
      return result;
    }

  private:

    std::uint64_t state_;
};

double largest_difference(const Matrix& a, const Matrix& b)
{
  double largest {0.0};
  for (std::size_t i {0}; i < a.rows(); ++i)
  {
    for (std::size_t j {0}; j < a.columns(); ++j)
    {
      largest = std::max(largest, std::abs(a.get(i, j) - b.get(i, j)));
    }
  }
  return largest;
}

double dot(const Vector& a, const Vector& b)
{
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

/// a - shift b.
Matrix shifted(const Matrix& a, const double shift, const Matrix& b)
{
  Matrix result {a};
  for (std::size_t i {0}; i < a.rows(); ++i)
  {
    for (std::size_t j {0}; j < a.columns(); ++j)
    {
      result.add_to(i, j, -(shift * b.get(i, j)));
    }
  }
  return result;
}

/// sum of phi_i phi_i^T over columns first to last: all that a repeated
/// eigenvalue determines.
Matrix projector(
  const Matrix& vectors,
  const std::size_t first,
  const std::size_t last)
{
  Matrix result {Matrix::zeros(vectors.rows(), vectors.rows())};
  for (std::size_t k {first}; k <= last; ++k)
  {
    for (std::size_t i {0}; i < vectors.rows(); ++i)
    {
      for (std::size_t j {0}; j < vectors.rows(); ++j)
      {
        result.add_to(i, j, vectors.get(i, k) * vectors.get(j, k));
      }
    }
  }
  return result;
}

double binomial(const int n, const int k)
{
  double result {1.0};
  for (int i {1}; i <= k; ++i)
  {
    result = result * (n - k + i) / i;
  }
  return result;
}

} // namespace

//------------------------------------------------------------------------------
// Cholesky
//------------------------------------------------------------------------------

TEST(CholeskyFactorizationTests, ThePascalMatrixHasBinomialFactors)
{
  // C(i + j, i) = sum_k C(i, k) C(j, k), Vandermonde's identity: every number
  // on the way is an integer, so the arithmetic is exact.
  double a[7][7];
  for (int i {0}; i < 7; ++i)
  {
    for (int j {0}; j < 7; ++j)
    {
      a[i][j] = binomial(i + j, i);
    }
  }
  const auto factors = CholeskyFactorization<double, 7>::factorize(a);
  ASSERT_TRUE(factors.is_positive_definite());
  double back[7][7];
  factors.reconstruct(back);
  for (int i {0}; i < 7; ++i)
  {
    for (int j {0}; j < 7; ++j)
    {
      EXPECT_EQ(factors.lower[i][j], j <= i ? binomial(i, j) : 0.0);
      EXPECT_EQ(back[i][j], a[i][j]);
    }
  }
  EXPECT_EQ(factors.log_determinant(), 0.0);

  // An integer solution comes back exactly.
  const double x[7] {3.0, -1.0, 4.0, -1.0, 5.0, -9.0, 2.0};
  double b[7] {};
  for (int i {0}; i < 7; ++i)
  {
    for (int j {0}; j < 7; ++j)
    {
      b[i] += a[i][j] * x[j];
    }
  }
  double solution[7];
  factors.solve(b, solution);
  for (int i {0}; i < 7; ++i)
  {
    EXPECT_EQ(solution[i], x[i]);
  }
}

TEST(CholeskyFactorizationTests, ARandomWalkIsWhitenedIntoItsIncrements)
{
  // The covariance of a walk after steps 1 to 5 is min(i, j). Its factor is
  // the sum over the increments, so L^-1 b are the differences of b, and the
  // Mahalanobis norm b^T A^-1 b is the sum of their squares.
  double a[5][5];
  for (int i {0}; i < 5; ++i)
  {
    for (int j {0}; j < 5; ++j)
    {
      // The upper triangle is not read.
      a[i][j] = j <= i ? j + 1.0 : not_a_number;
    }
  }
  const auto factors = CholeskyFactorization<double, 5>::factorize(a);
  ASSERT_TRUE(factors.is_positive_definite());
  const double b[5] {2.0, 7.0, 1.0, 8.0, -2.0};
  const double increments[5] {2.0, 5.0, -6.0, 7.0, -10.0};
  double whitened[5];
  factors.solve_lower(b, whitened);
  double walk[5];
  factors.transform(increments, walk);
  double x[5];
  factors.solve(b, x);
  double norm {0.0};
  for (int i {0}; i < 5; ++i)
  {
    EXPECT_EQ(whitened[i], increments[i]);
    EXPECT_EQ(walk[i], b[i]);
    norm += b[i] * x[i];
  }
  EXPECT_EQ(norm, 4.0 + 25.0 + 36.0 + 49.0 + 100.0);
}

TEST(CholeskyFactorizationTests, ACorrelationBelowOneIsPositiveDefinite)
{
  for (const double rho : {0.0, 0.6, -0.96, std::nextafter(1.0, 0.0)})
  {
    const double a[2][2] {{1.0, rho}, {rho, 1.0}};
    const auto factors = CholeskyFactorization<double, 2>::factorize(a);
    ASSERT_TRUE(factors.is_positive_definite()) << rho;
    EXPECT_NEAR(
      factors.log_determinant(),
      std::log((1.0 - rho) * (1.0 + rho)),
      1.0e-15 / (1.0 - rho * rho));
  }
  for (const double rho : {1.0, -1.0, 1.5})
  {
    const double a[2][2] {{1.0, rho}, {rho, 1.0}};
    const auto factors = CholeskyFactorization<double, 2>::factorize(a);
    EXPECT_FALSE(factors.is_positive_definite());
    EXPECT_EQ(factors.failure.pivot_index, 1);
    EXPECT_EQ(factors.failure.pivot_value, 1.0 - rho * rho);
  }
}

TEST(CholeskyFactorizationTests, AFailureNamesThePivotAndLeavesNoNumber)
{
  // L D L^T with D = (1, 4, -3, 4) and integer L.
  const double l[4][4] {
    {1.0, 0.0, 0.0, 0.0},
    {2.0, 1.0, 0.0, 0.0},
    {-1.0, 3.0, 1.0, 0.0},
    {5.0, -2.0, 1.0, 1.0}};
  const double d[4] {1.0, 4.0, -3.0, 4.0};
  double a[4][4] {};
  for (int i {0}; i < 4; ++i)
  {
    for (int j {0}; j < 4; ++j)
    {
      for (int k {0}; k < 4; ++k)
      {
        a[i][j] += l[i][k] * d[k] * l[j][k];
      }
    }
  }
  const auto factors = CholeskyFactorization<double, 4>::factorize(a);
  EXPECT_FALSE(factors.is_positive_definite());
  EXPECT_EQ(factors.failure.pivot_index, 2);
  EXPECT_EQ(factors.failure.pivot_value, -3.0);
  const double b[4] {1.0, 1.0, 1.0, 1.0};
  double x[4];
  factors.solve(b, x);
  for (const double component : x)
  {
    EXPECT_TRUE(std::isnan(component));
  }
  EXPECT_TRUE(std::isnan(factors.log_determinant()));

  a[1][1] = not_a_number;
  EXPECT_EQ(
    (CholeskyFactorization<double, 4>::factorize(a).failure.pivot_index),
    1);
  a[0][0] = infinity;
  EXPECT_EQ(
    (CholeskyFactorization<double, 4>::factorize(a).failure.pivot_index),
    0);
}

TEST(CholeskyFactorizationTests, ItAgreesWithTheGeneralFactorization)
{
  Random random {11};
  for (int trial {0}; trial < 20; ++trial)
  {
    const Matrix a {random.positive_definite(6)};
    double fixed[6][6];
    double b[6];
    Vector right_side(6);
    for (std::size_t i {0}; i < 6; ++i)
    {
      for (std::size_t j {0}; j < 6; ++j)
      {
        fixed[i][j] = a.get(i, j);
      }
      b[i] = random.between(-1.0, 1.0);
      right_side[i] = b[i];
    }
    const auto symmetric = CholeskyFactorization<double, 6>::factorize(fixed);
    ASSERT_TRUE(symmetric.is_positive_definite());
    const auto general = LuFactorization<double>::factorize(a);
    EXPECT_NEAR(
      symmetric.log_determinant(),
      std::log(general.determinant()),
      1.0e-14 * 6.0);
    // The solves may overwrite their input. The smallest eigenvalue is 1.
    symmetric.solve(b, b);
    const Vector x {general.solve(right_side)};
    for (std::size_t i {0}; i < 6; ++i)
    {
      EXPECT_NEAR(b[i], x[i], 1.0e-14);
      // Round-off leaves nothing above the diagonal.
      for (std::size_t j {i + 1}; j < 6; ++j)
      {
        EXPECT_EQ(symmetric.lower[i][j], 0.0);
      }
    }
  }
}

//------------------------------------------------------------------------------
// Dense matrices and LU
//------------------------------------------------------------------------------

TEST(DenseMatrixTests, ProductsFollowTheRowsAndColumns)
{
  const Matrix a {Matrix::from_rows({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}})};
  EXPECT_EQ(a.transpose().get(2, 0), 3.0);
  EXPECT_EQ(
    a.multiply(a.transpose()),
    Matrix::from_rows({{14.0, 32.0}, {32.0, 77.0}}));
  EXPECT_EQ(a.multiply(Matrix::identity(3)), a);
  EXPECT_EQ(a.multiply_vector({1.0, 0.0, -1.0}), (Vector {-2.0, -2.0}));
  EXPECT_EQ(a.row(1), (Vector {4.0, 5.0, 6.0}));
  EXPECT_EQ(a.column(1), (Vector {2.0, 5.0}));
  Matrix b {a};
  b.add_to(0, 1, -9.0);
  EXPECT_EQ(b.maximum_absolute_entry(), 7.0);
  b.set(0, 0, not_a_number);
  EXPECT_TRUE(std::isnan(b.maximum_absolute_entry()));

  EXPECT_THROW(a.multiply(a), std::invalid_argument);
  EXPECT_THROW(a.multiply_vector({1.0, 2.0}), std::invalid_argument);
  EXPECT_THROW(a.get(0, 3), std::out_of_range);
  EXPECT_THROW(a.get(2, 0), std::out_of_range);
  EXPECT_THROW(Matrix::from_rows({}), std::invalid_argument);
  EXPECT_THROW(Matrix::from_rows({{1.0, 2.0}, {3.0}}), std::invalid_argument);
}

TEST(LuFactorizationTests, TheRowsOfAAreTheRowsOfLU)
{
  // |P A - L U| <= n eps |L| |U| entry by entry, note 3.3.
  Random random {3};
  for (const std::size_t n : {1u, 2u, 5u, 12u, 40u})
  {
    Matrix a {random.matrix(n, n)};
    for (std::size_t i {0}; i < n; ++i)
    {
      // Rows of very different size force exchanges.
      const double size {std::pow(10.0, random.between(-6.0, 6.0))};
      for (std::size_t j {0}; j < n; ++j)
      {
        a.set(i, j, size * a.get(i, j));
      }
    }
    const auto factors = LuFactorization<double>::factorize(a);
    const Matrix l {factors.lower()};
    const Matrix u {factors.upper()};
    for (std::size_t i {0}; i < n; ++i)
    {
      for (std::size_t j {0}; j < n; ++j)
      {
        double product {0.0};
        double sizes {0.0};
        for (std::size_t k {0}; k < n; ++k)
        {
          product += l.get(i, k) * u.get(k, j);
          sizes += std::abs(l.get(i, k) * u.get(k, j));
        }
        EXPECT_NEAR(
          a.get(factors.permutation()[i], j),
          product,
          static_cast<double>(n) * epsilon * sizes);
        EXPECT_LE(std::abs(l.get(i, j)), 1.0);
      }
    }
  }
}

TEST(LuFactorizationTests, WilkinsonsMatrixDoublesInEveryStep)
{
  // Ones on the diagonal and in the last column, -1 below: the last column of
  // U is 1, 2, 4, ..., the largest growth that partial pivoting allows. All
  // numbers are powers of two, so this is exact.
  const std::size_t n {50};
  Matrix a {Matrix::identity(n)};
  for (std::size_t i {0}; i < n; ++i)
  {
    a.set(i, n - 1, 1.0);
    for (std::size_t j {0}; j < i; ++j)
    {
      a.set(i, j, -1.0);
    }
  }
  const auto factors = LuFactorization<double>::factorize(a);
  const Matrix u {factors.upper()};
  for (std::size_t i {0}; i < n; ++i)
  {
    EXPECT_EQ(u.get(i, n - 1), std::ldexp(1.0, static_cast<int>(i)));
  }
  EXPECT_EQ(factors.determinant(), std::ldexp(1.0, static_cast<int>(n) - 1));
}

TEST(LuFactorizationTests, TheDeterminantIsLeibnizsSum)
{
  // The sum over all 120 permutations of products of integers is exact.
  Random random {17};
  for (int trial {0}; trial < 30; ++trial)
  {
    std::array<std::array<long long, 5>, 5> integers {};
    Matrix a {Matrix::zeros(5, 5)};
    for (std::size_t i {0}; i < 5; ++i)
    {
      for (std::size_t j {0}; j < 5; ++j)
      {
        integers[i][j] = static_cast<long long>(random.between(-9.0, 10.0));
        a.set(i, j, static_cast<double>(integers[i][j]));
      }
    }
    std::array<std::size_t, 5> order {0, 1, 2, 3, 4};
    long long exact {0};
    do
    {
      long long product {1};
      for (std::size_t i {0}; i < 5; ++i)
      {
        product *= integers[i][order[i]];
        for (std::size_t j {0}; j < i; ++j)
        {
          product = order[j] > order[i] ? -product : product;
        }
      }
      exact += product;
    }
    while (std::next_permutation(order.begin(), order.end()));
    if (exact != 0)
    {
      EXPECT_NEAR(
        LuFactorization<double>::factorize(a).determinant() /
          static_cast<double>(exact),
        1.0,
        1.0e-11);
    }
  }
}

TEST(LuFactorizationTests, TheHilbertMatrixHasAnIntegerInverse)
{
  // (H^-1)_ij = (-1)^(i+j) (i + j + 1) C(n+i, n-j-1) C(n+j, n-i-1) C(i+j, i)^2
  // for indices from 0. The error of a solution is at most of order
  // n eps kappa, and kappa follows from the integers.
  for (const int n : {3, 6, 9})
  {
    const std::size_t size {static_cast<std::size_t>(n)};
    Matrix hilbert {Matrix::zeros(size, size)};
    Matrix inverse {Matrix::zeros(size, size)};
    double norm {0.0};
    double norm_of_inverse {0.0};
    for (int i {0}; i < n; ++i)
    {
      double row {0.0};
      double row_of_inverse {0.0};
      for (int j {0}; j < n; ++j)
      {
        const double sign {(i + j) % 2 == 0 ? 1.0 : -1.0};
        const double middle {binomial(i + j, i)};
        const double entry {
          sign * (i + j + 1) * binomial(n + i, n - j - 1) *
            binomial(n + j, n - i - 1) * middle * middle};
        hilbert.set(
          static_cast<std::size_t>(i),
          static_cast<std::size_t>(j),
          1.0 / (i + j + 1));
        inverse.set(
          static_cast<std::size_t>(i),
          static_cast<std::size_t>(j),
          entry);
        row += 1.0 / (i + j + 1);
        row_of_inverse += std::abs(entry);
      }
      norm = std::max(norm, row);
      norm_of_inverse = std::max(norm_of_inverse, row_of_inverse);
    }
    const double allowed {n * epsilon * norm * norm_of_inverse};
    const auto factors = LuFactorization<double>::factorize(hilbert);
    for (std::size_t j {0}; j < size; ++j)
    {
      const Vector x {factors.solve(Matrix::identity(size).column(j))};
      for (std::size_t i {0}; i < size; ++i)
      {
        EXPECT_NEAR(x[i], inverse.get(i, j), allowed * norm_of_inverse);
      }
    }
  }
}

TEST(LuFactorizationTests, ARankOneChangeObeysTheDeterminantLemma)
{
  // det(A + u v^T) = det(A) (1 + v^T A^-1 u): solutions and determinants of
  // two factorizations in one identity.
  Random random {23};
  for (int trial {0}; trial < 20; ++trial)
  {
    Matrix a {random.positive_definite(8)};
    Vector u(8);
    Vector v(8);
    for (std::size_t i {0}; i < 8; ++i)
    {
      u[i] = random.between(-1.0, 1.0);
      v[i] = random.between(-1.0, 1.0);
    }
    const auto before = LuFactorization<double>::factorize(a);
    const double factor {1.0 + dot(v, before.solve(u))};
    for (std::size_t i {0}; i < 8; ++i)
    {
      for (std::size_t j {0}; j < 8; ++j)
      {
        a.add_to(i, j, u[i] * v[j]);
      }
    }
    EXPECT_NEAR(
      LuFactorization<double>::factorize(a).determinant() /
        before.determinant(),
      factor,
      1.0e-12);
  }
}

TEST(LuFactorizationTests, AMatrixOfLowerRankIsReported)
{
  // Row 1 is twice row 0; all operations on the way are exact.
  const Matrix dependent {
    Matrix::from_rows({{1.0, 2.0, 3.0}, {2.0, 4.0, 6.0}, {1.0, 1.0, 1.0}})};
  try
  {
    LuFactorization<double>::factorize(dependent);
    FAIL() << "a singular matrix was factored";
  }
  catch (const SingularMatrix& error)
  {
    EXPECT_EQ(error.pivot_index(), 2u);
  }
  // The Schur complement 2e308 is not a number.
  EXPECT_THROW(
    LuFactorization<double>::factorize(
      Matrix::from_rows({{1.0e308, 1.0e308}, {-1.0e308, 1.0e308}})),
    SingularMatrix);
  EXPECT_THROW(
    LuFactorization<double>::factorize(Matrix::zeros(2, 3)),
    std::invalid_argument);
  EXPECT_THROW(
    LuFactorization<double>::factorize(Matrix::zeros(0, 0)),
    std::invalid_argument);
  EXPECT_THROW(
    LuFactorization<double>::factorize(
      Matrix::from_rows({{1.0, not_a_number}, {0.0, 1.0}})),
    std::invalid_argument);
  EXPECT_THROW(
    LuFactorization<double>::factorize(Matrix::identity(2)).solve({1.0}),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// Symmetric eigenproblems
//------------------------------------------------------------------------------

namespace
{

/// The first component of every column that is more than round-off beside the
/// largest one is positive (note, section 4.6).
void expect_sign_rule(const Matrix& vectors)
{
  for (std::size_t j {0}; j < vectors.columns(); ++j)
  {
    const Vector column {vectors.column(j)};
    double largest {0.0};
    for (const double component : column)
    {
      largest = std::max(largest, std::abs(component));
    }
    const auto first = std::find_if(
      column.begin(),
      column.end(),
      [largest](const double component)
      {
        return std::abs(component) > 0x1.0p-26 * largest;
      });
    ASSERT_NE(first, column.end());
    EXPECT_GT(*first, 0.0) << "column " << j;
  }
}

} // namespace

TEST(SymmetricEigenTests, TheSecondDifferenceMatrixHasItsAnalyticSpectrum)
{
  // Rows (-1, 2, -1): 4 sin^2(k pi / (2 (n + 1))), k = 1 ... n.
  for (const std::size_t n : {1u, 2u, 9u, 60u})
  {
    Matrix a {Matrix::zeros(n, n)};
    for (std::size_t i {0}; i < n; ++i)
    {
      a.set(i, i, 2.0);
      if (i > 0)
      {
        a.set(i, i - 1, -1.0);
        a.set(i - 1, i, -1.0);
      }
    }
    const auto solution = symmetric_eigen_decomposition(a);
    for (std::size_t k {0}; k < n; ++k)
    {
      const double sine {std::sin(
        static_cast<double>(k + 1) * pi / (2.0 * static_cast<double>(n + 1)))};
      EXPECT_NEAR(
        solution.values[k],
        4.0 * sine * sine,
        4.0 * static_cast<double>(n) * epsilon);
    }
  }
}

TEST(SymmetricEigenTests, TheMatrixOfASpinHasIntegerEigenvalues)
{
  // Off the diagonal sqrt(k (n - k)): twice the x component of an angular
  // momentum (n - 1) / 2, so the eigenvalues are -(n-1), -(n-3), ..., n - 1.
  // The first component of vector k is sqrt(C(n-1, k) / 2^(n-1)), positive for
  // every k, which the sign rule has to deliver.
  for (const int n : {2, 5, 12, 25})
  {
    const std::size_t size {static_cast<std::size_t>(n)};
    Matrix a {Matrix::zeros(size, size)};
    for (int k {1}; k < n; ++k)
    {
      const std::size_t row {static_cast<std::size_t>(k)};
      const double entry {std::sqrt(static_cast<double>(k * (n - k)))};
      a.set(row, row - 1, entry);
      a.set(row - 1, row, entry);
    }
    const auto solution = symmetric_eigen_decomposition(a);
    for (int k {0}; k < n; ++k)
    {
      const std::size_t column {static_cast<std::size_t>(k)};
      EXPECT_NEAR(solution.values[column], 2 * k - n + 1, 4 * n * n * epsilon);
      EXPECT_NEAR(
        solution.vectors.get(0, column),
        std::sqrt(std::ldexp(binomial(n - 1, k), 1 - n)),
        4 * n * n * epsilon);
    }
    EXPECT_LE(
      largest_difference(
        solution.vectors.transpose().multiply(solution.vectors),
        Matrix::identity(size)),
      4 * n * epsilon);
  }
}

TEST(SymmetricEigenTests, ARingOfMassesMovesInWaves)
{
  // n equal masses on a ring of equal springs: 2 - 2 cos(2 pi k / n), each
  // value but the first (and for even n the last) twice. Of a pair only the
  // plane is determined: (2/n) cos(2 pi k (i - j) / n).
  const std::size_t n {8};
  Matrix a {Matrix::zeros(n, n)};
  for (std::size_t i {0}; i < n; ++i)
  {
    a.set(i, i, 2.0);
    a.set(i, (i + 1) % n, -1.0);
    a.set((i + 1) % n, i, -1.0);
  }
  const auto solution = symmetric_eigen_decomposition(a);
  EXPECT_NEAR(solution.values[0], 0.0, 32.0 * epsilon);
  EXPECT_NEAR(solution.values[7], 4.0, 32.0 * epsilon);
  for (std::size_t k {1}; k < n / 2; ++k)
  {
    const double angle {2.0 * pi * static_cast<double>(k) / n};
    const double value {2.0 - 2.0 * std::cos(angle)};
    EXPECT_NEAR(solution.values[2 * k - 1], value, 32.0 * epsilon);
    EXPECT_NEAR(solution.values[2 * k], value, 32.0 * epsilon);
    const Matrix plane {projector(solution.vectors, 2 * k - 1, 2 * k)};
    for (std::size_t i {0}; i < n; ++i)
    {
      for (std::size_t j {0}; j < n; ++j)
      {
        const double distance {
          static_cast<double>(i) - static_cast<double>(j)};
        EXPECT_NEAR(
          plane.get(i, j),
          2.0 / n * std::cos(angle * distance),
          64.0 * epsilon);
      }
    }
  }
}

TEST(SymmetricEigenTests, ThePencilIsSingularAtEveryEigenvalue)
{
  // det(K - mu M) = det(M) prod (lambda_i - mu) for every mu, and the modes
  // are complete: Phi Phi^T = M^-1.
  Random random {29};
  for (const std::size_t n : {2u, 4u, 7u})
  {
    const Matrix stiffness {random.symmetric(n)};
    const Matrix mass {random.positive_definite(n)};
    const auto solution =
      generalized_symmetric_eigen_decomposition(stiffness, mass);
    const auto of_mass = LuFactorization<double>::factorize(mass);
    for (const double mu : {-3.0, -0.4, 0.0, 0.7, 2.5})
    {
      double product {of_mass.determinant()};
      for (const double lambda : solution.values)
      {
        product *= lambda - mu;
      }
      const double determinant {
        LuFactorization<double>::factorize(shifted(stiffness, mu, mass))
          .determinant()};
      EXPECT_NEAR(
        determinant,
        product,
        1.0e-12 * of_mass.determinant() * std::pow(4.0, n));
    }
    const Matrix completeness {projector(solution.vectors, 0, n - 1)};
    for (std::size_t j {0}; j < n; ++j)
    {
      const Vector column {of_mass.solve(Matrix::identity(n).column(j))};
      for (std::size_t i {0}; i < n; ++i)
      {
        EXPECT_NEAR(completeness.get(i, j), column[i], 1.0e-14);
      }
    }
  }
}

TEST(SymmetricEigenTests, TheLowestValueIsWhereTheShiftedMatrixTurnsIndefinite)
{
  // K - mu M is positive definite exactly for mu < lambda_1. Halve the
  // interval with the Cholesky test, which knows nothing of rotations.
  Random random {31};
  for (int trial {0}; trial < 10; ++trial)
  {
    const Matrix stiffness {random.symmetric(5)};
    const Matrix mass {random.positive_definite(5)};
    double lower {-20.0};
    double upper {20.0};
    while (upper - lower > 1.0e-13)
    {
      const double middle {0.5 * (lower + upper)};
      const Matrix difference {shifted(stiffness, middle, mass)};
      double fixed[5][5];
      for (std::size_t i {0}; i < 5; ++i)
      {
        for (std::size_t j {0}; j < 5; ++j)
        {
          fixed[i][j] = difference.get(i, j);
        }
      }
      if (CholeskyFactorization<double, 5>::factorize(fixed)
        .is_positive_definite())
      {
        lower = middle;
      }
      else
      {
        upper = middle;
      }
    }
    EXPECT_NEAR(
      generalized_symmetric_eigen_decomposition(stiffness, mass).values[0],
      lower,
      2.0e-13);
  }
}

TEST(SymmetricEigenTests, HoldingACoordinateRaisesEveryFrequency)
{
  // Rayleigh's theorem on constraints: the values of the matrix without its
  // last row and column lie between those of the whole. And the powers of a
  // matrix have the traces sum lambda^k.
  Random random {37};
  const Matrix a {random.symmetric(9)};
  Matrix held {Matrix::zeros(8, 8)};
  for (std::size_t i {0}; i < 8; ++i)
  {
    for (std::size_t j {0}; j < 8; ++j)
    {
      held.set(i, j, a.get(i, j));
    }
  }
  const auto whole = symmetric_eigen_decomposition(a);
  const auto part = symmetric_eigen_decomposition(held);
  for (std::size_t i {0}; i < 8; ++i)
  {
    EXPECT_LE(whole.values[i], part.values[i]);
    EXPECT_LE(part.values[i], whole.values[i + 1]);
  }
  Matrix power {Matrix::identity(9)};
  for (int exponent {1}; exponent <= 5; ++exponent)
  {
    power = power.multiply(a);
    double trace {0.0};
    double sum {0.0};
    double sizes {0.0};
    for (std::size_t i {0}; i < 9; ++i)
    {
      trace += power.get(i, i);
      sum += std::pow(whole.values[i], exponent);
      sizes += std::pow(std::abs(whole.values[i]), exponent);
    }
    EXPECT_NEAR(trace, sum, 1.0e-14 * sizes) << exponent;
  }
}

TEST(SymmetricEigenTests, ThreeUnequalMassesOnTwoSprings)
{
  // The free chain of Wie (1.232), printed p. 113, with masses 2, 3, 5 kg and
  // springs 7, 11 N/m. det(K - lambda M) = 0 is lambda times
  //   m1 m2 m3 lambda^2 - (k1 m3 (m1 + m2) + k2 m1 (m2 + m3)) lambda
  //     + k1 k2 (m1 + m2 + m3).
  const double k1 {7.0};
  const double k2 {11.0};
  const Matrix stiffness {
    Matrix::from_rows({{k1, -k1, 0.0}, {-k1, k1 + k2, -k2}, {0.0, -k2, k2}})};
  const Matrix mass {
    Matrix::from_rows({{2.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 5.0}})};
  const double a {30.0};
  const double b {k1 * 5.0 * 5.0 + k2 * 2.0 * 8.0};
  const double c {k1 * k2 * 10.0};
  const double root {std::sqrt(b * b - 4.0 * a * c)};
  const auto solution =
    generalized_symmetric_eigen_decomposition(stiffness, mass);
  EXPECT_NEAR(solution.values[0], 0.0, 1.0e-14);
  EXPECT_NEAR(solution.values[1], (b - root) / (2.0 * a), 1.0e-14);
  EXPECT_NEAR(solution.values[2], (b + root) / (2.0 * a), 1.0e-14);
  for (std::size_t i {0}; i < 3; ++i)
  {
    // The rigid-body mode has unit modal mass: 10 kg phi^2 = 1.
    EXPECT_NEAR(solution.vectors.get(i, 0), std::sqrt(0.1), 1.0e-15);
  }
}

TEST(SymmetricEigenTests, TheBendingModesOfAFreeBeamCarryNoMomentum)
{
  // Six elements with cubic shapes, coordinates (v, v') at each node, unit
  // length, mass and bending stiffness (note, section 10, test 8). The two
  // rigid motions are v = 1 and v = x. A bending mode is M-orthogonal to both:
  // it has neither linear nor angular momentum.
  const std::size_t elements {6};
  const double h {1.0 / elements};
  const std::size_t size {2 * (elements + 1)};
  const double of_stiffness[4][4] {
    {12.0, 6.0 * h, -12.0, 6.0 * h},
    {6.0 * h, 4.0 * h * h, -6.0 * h, 2.0 * h * h},
    {-12.0, -6.0 * h, 12.0, -6.0 * h},
    {6.0 * h, 2.0 * h * h, -6.0 * h, 4.0 * h * h}};
  const double of_mass[4][4] {
    {156.0, 22.0 * h, 54.0, -13.0 * h},
    {22.0 * h, 4.0 * h * h, 13.0 * h, -3.0 * h * h},
    {54.0, 13.0 * h, 156.0, -22.0 * h},
    {-13.0 * h, -3.0 * h * h, -22.0 * h, 4.0 * h * h}};
  Matrix stiffness {Matrix::zeros(size, size)};
  Matrix mass {Matrix::zeros(size, size)};
  for (std::size_t element {0}; element < elements; ++element)
  {
    for (std::size_t i {0}; i < 4; ++i)
    {
      for (std::size_t j {0}; j < 4; ++j)
      {
        stiffness.add_to(
          2 * element + i,
          2 * element + j,
          of_stiffness[i][j] / (h * h * h));
        mass.add_to(
          2 * element + i,
          2 * element + j,
          of_mass[i][j] * h / 420.0);
      }
    }
  }
  Vector translation(size, 0.0);
  Vector rotation(size, 0.0);
  for (std::size_t node {0}; node <= elements; ++node)
  {
    translation[2 * node] = 1.0;
    rotation[2 * node] = static_cast<double>(node) * h;
    rotation[2 * node + 1] = 1.0;
  }
  // The mass, the static moment and the moment of inertia of the bar.
  EXPECT_NEAR(dot(translation, mass.multiply_vector(translation)), 1.0, 1e-14);
  EXPECT_NEAR(dot(translation, mass.multiply_vector(rotation)), 0.5, 1e-14);
  EXPECT_NEAR(dot(rotation, mass.multiply_vector(rotation)), 1.0 / 3.0, 1e-14);

  const auto solution =
    generalized_symmetric_eigen_decomposition(stiffness, mass);
  const double largest {solution.values.back()};
  EXPECT_LE(std::abs(solution.values[0]), epsilon * largest);
  EXPECT_LE(std::abs(solution.values[1]), epsilon * largest);
  // (4.7300)^4 for the first bending mode, approached from above.
  EXPECT_NEAR(solution.values[2] / 500.563901740, 1.0, 1.0e-3);
  EXPECT_GT(solution.values[2], 500.563901740);
  for (std::size_t k {2}; k < size; ++k)
  {
    const Vector momentum {mass.multiply_vector(solution.vectors.column(k))};
    // Note 4.7: the shapes of the rigid motions are known to
    // eps lambda_max / lambda_3.
    const double allowed {8.0 * epsilon * largest / solution.values[2]};
    EXPECT_NEAR(dot(translation, momentum), 0.0, allowed);
    EXPECT_NEAR(dot(rotation, momentum), 0.0, allowed);
    EXPECT_NEAR(dot(solution.vectors.column(k), momentum), 1.0, 1.0e-13);
  }
}

TEST(SymmetricEigenTests, OnlyTheSymmetricPartCounts)
{
  // The entries are multiples of 2^-10 and the antisymmetric part is 2^-30, so
  // the mean of the two sides is exact and the result the same bit for bit.
  Random random {53};
  const std::size_t n {5};
  Matrix symmetric {Matrix::zeros(n, n)};
  Matrix disturbed {Matrix::zeros(n, n)};
  for (std::size_t i {0}; i < n; ++i)
  {
    for (std::size_t j {0}; j <= i; ++j)
    {
      const double entry {std::round(random.between(-0x1.0p10, 0x1.0p10))};
      const double part {i == j ? 0.0 : 0x1.0p-20};
      symmetric.set(i, j, entry);
      symmetric.set(j, i, entry);
      disturbed.set(i, j, entry + part);
      disturbed.set(j, i, entry - part);
    }
  }
  const auto expected = symmetric_eigen_decomposition(symmetric);
  const auto solution = symmetric_eigen_decomposition(disturbed);
  EXPECT_EQ(solution.values, expected.values);
  EXPECT_TRUE(solution.vectors == expected.vectors);
}

TEST(SymmetricEigenTests, EveryVectorObeysTheSignRule)
{
  Random random {59};
  for (const std::size_t n : {1u, 2u, 3u, 5u, 8u})
  {
    for (int trial {0}; trial < 10; ++trial)
    {
      const Matrix stiffness {random.symmetric(n)};
      expect_sign_rule(symmetric_eigen_decomposition(stiffness).vectors);
      const Matrix mass {random.positive_definite(n)};
      const auto plain =
        generalized_symmetric_eigen_decomposition(stiffness, mass);
      expect_sign_rule(plain.vectors);
      // Another unit of mass, 2^160 times as large or as small, takes the
      // factor 2^80 out of the shapes and leaves the signs.
      for (const double root : {0x1.0p80, 0x1.0p-80})
      {
        const Matrix none {Matrix::zeros(n, n)};
        const auto other = generalized_symmetric_eigen_decomposition(
          shifted(none, -root * root, stiffness),
          shifted(none, -root * root, mass));
        EXPECT_EQ(other.values, plain.values);
        EXPECT_TRUE(
          shifted(none, -root, other.vectors) == plain.vectors);
      }
    }
  }
  // A chain of equal masses held at both ends, listed from its middle. Every
  // second mode has a node there, with a computed value of either sign, and the
  // mass next in the list decides.
  const std::size_t n {7};
  const std::array<int, n> position {4, 3, 2, 1, 5, 6, 7};
  Matrix chain {Matrix::zeros(n, n)};
  for (std::size_t i {0}; i < n; ++i)
  {
    for (std::size_t j {0}; j < n; ++j)
    {
      const int distance {std::abs(position[i] - position[j])};
      chain.set(i, j, distance == 0 ? 2.0 : distance == 1 ? -1.0 : 0.0);
    }
  }
  const auto modes = symmetric_eigen_decomposition(chain);
  expect_sign_rule(modes.vectors);
  for (std::size_t mode {1}; mode < n; mode += 2)
  {
    EXPECT_NEAR(modes.vectors.get(0, mode), 0.0, 1.0e-14);
    EXPECT_GT(modes.vectors.get(1, mode), 0.1);
  }
  // A first coordinate that hardly takes part: its component, of the order of
  // 1e-10 and of either sign, is below the threshold. Masses that are strongly
  // coupled give columns without a large positive component.
  const auto loosened = [&random](Matrix a)
  {
    for (std::size_t j {1}; j < a.columns(); ++j)
    {
      const double coupling {random.between(-1.0e-10, 1.0e-10)};
      a.set(0, j, coupling);
      a.set(j, 0, coupling);
    }
    return a;
  };
  for (int trial {0}; trial < 200; ++trial)
  {
    const double coupled {trial % 2 == 0 ? 0.95 : -0.95};
    const Matrix mass {Matrix::from_rows(
      {{1.0, 0.0, 0.0}, {0.0, 1.0, coupled}, {0.0, coupled, 1.0}})};
    expect_sign_rule(
      generalized_symmetric_eigen_decomposition(
        loosened(random.symmetric(3)),
        mass).vectors);
  }
}

TEST(SymmetricEigenTests, NumbersNextToTheLargestAndTheSmallest)
{
  for (const double scale : {1.0e-300, 1.0e-160, 1.0e160, 5.0e307})
  {
    const auto solution = symmetric_eigen_decomposition(
      Matrix::from_rows({{2.0 * scale, scale}, {scale, 2.0 * scale}}));
    EXPECT_NEAR(solution.values[0] / scale, 1.0, 8.0 * epsilon);
    EXPECT_NEAR(solution.values[1] / scale, 3.0, 8.0 * epsilon);
  }
  // The larger eigenvalue, 2.4e308, is not a number.
  EXPECT_THROW(
    symmetric_eigen_decomposition(
      Matrix::from_rows({{1.2e308, 1.2e308}, {1.2e308, 1.2e308}})),
    std::runtime_error);
  const auto nothing = symmetric_eigen_decomposition(Matrix::zeros(3, 3));
  EXPECT_EQ(nothing.values, (Vector {0.0, 0.0, 0.0}));
  EXPECT_EQ(nothing.vectors, Matrix::identity(3));
  EXPECT_EQ(nothing.sweeps, 1);
}

TEST(SymmetricEigenTests, WhatIsNotAnEigenproblemIsRefused)
{
  const Matrix good {Matrix::from_rows({{2.0, 1.0}, {1.0, 2.0}})};
  const Matrix skew {Matrix::from_rows({{2.0, 1.0}, {1.001, 2.0}})};
  EXPECT_THROW(symmetric_eigen_decomposition(skew), std::invalid_argument);
  EXPECT_THROW(
    symmetric_eigen_decomposition(Matrix::zeros(2, 3)),
    std::invalid_argument);
  EXPECT_THROW(
    symmetric_eigen_decomposition(Matrix::zeros(0, 0)),
    std::invalid_argument);
  EXPECT_THROW(
    symmetric_eigen_decomposition(
      Matrix::from_rows({{infinity, 0.0}, {0.0, 1.0}})),
    std::invalid_argument);
  EXPECT_THROW(
    generalized_symmetric_eigen_decomposition(good, skew),
    std::invalid_argument);
  EXPECT_THROW(
    generalized_symmetric_eigen_decomposition(skew, good),
    std::invalid_argument);
  EXPECT_THROW(
    generalized_symmetric_eigen_decomposition(good, Matrix::identity(3)),
    std::invalid_argument);
  // A coordinate without mass.
  try
  {
    generalized_symmetric_eigen_decomposition(
      good,
      Matrix::from_rows({{1.0, 0.0}, {0.0, 0.0}}));
    FAIL() << "a massless coordinate was accepted";
  }
  catch (const MassNotPositiveDefinite<double>& error)
  {
    EXPECT_EQ(error.pivot().pivot_index, 1);
    EXPECT_EQ(error.pivot().pivot_value, 0.0);
  }
  // A mass below zero is no lack of symmetry.
  for (const int place : {0, 1})
  {
    Matrix mass {Matrix::identity(2)};
    mass.set(
      static_cast<std::size_t>(place),
      static_cast<std::size_t>(place),
      -4.0);
    try
    {
      generalized_symmetric_eigen_decomposition(good, mass);
      FAIL() << "a negative mass was accepted";
    }
    catch (const MassNotPositiveDefinite<double>& error)
    {
      EXPECT_EQ(error.pivot().pivot_index, place);
      EXPECT_EQ(error.pivot().pivot_value, -4.0);
    }
  }
  // The asymmetry is judged in the unit of each entry, the root of the product
  // of the two diagonal ones: 1e-6 of it is a mistake and 1e-9 round-off,
  // whether the numbers are large, small, or both.
  for (const double u : {1.0e-4, 1.0, 1.0e4})
  {
    for (const double v : {1.0e-4, 1.0, 1.0e4})
    {
      const auto mass = [u, v](const double side)
      {
        return Matrix::from_rows(
          {{u * u, 0.5 * u * v}, {(0.5 + side) * u * v, v * v}});
      };
      EXPECT_THROW(
        generalized_symmetric_eigen_decomposition(good, mass(1.0e-6)),
        std::invalid_argument);
      EXPECT_NO_THROW(
        generalized_symmetric_eigen_decomposition(good, mass(1.0e-9)));
    }
  }
}

//------------------------------------------------------------------------------
// One equation on a bracket
//------------------------------------------------------------------------------

namespace
{

/// The number of halvings from the interval to the tolerance.
int halvings(const double lower, const double upper, const double tolerance)
{
  return static_cast<int>(std::ceil(std::log2((upper - lower) / tolerance)));
}

struct PointOfCurve
{
  double x;
  double f;
};

/// Which point Brent's method has to ask for next, from the definitions (note,
/// section 5): x as Lagrange's polynomial in f, and distances towards the other
/// side of the root instead of the signs of a numerator and a denominator.
class BrentByDefinition
{
  public:

    BrentByDefinition(
      const PointOfCurve& lower,
      const PointOfCurve& upper,
      const double tolerance
      ):
      previous_{lower},
      best_{upper},
      opposite_{lower},
      tolerance_{tolerance},
      last_step_{upper.x - lower.x},
      step_before_{upper.x - lower.x}
    {}

    /// Nothing at the end of the search.
    std::optional<double> next()
    {
      if (std::abs(opposite_.f) < std::abs(best_.f))
      {
        previous_ = best_;
        std::swap(best_, opposite_);
      }
      const double shortest {
        2.0 * epsilon * std::abs(best_.x) + 0.5 * tolerance_};
      const double half_way {0.5 * std::abs(opposite_.x - best_.x)};
      if (half_way <= shortest || best_.f == 0.0)
      {
        return std::nullopt;
      }
      const double side {opposite_.x > best_.x ? 1.0 : -1.0};
      double step {half_way};
      double before {half_way};
      if (step_before_ >= shortest && std::abs(previous_.f) > std::abs(best_.f))
      {
        const double distance {side * (curve_at_zero() - best_.x)};
        if (distance >= 0.0 &&
          distance < 1.5 * half_way - 0.5 * shortest &&
          distance < 0.5 * step_before_)
        {
          step = distance;
          before = last_step_;
        }
      }
      last_step_ = step;
      step_before_ = before;
      return best_.x + side * std::max(step, shortest);
    }

    void evaluated(const PointOfCurve& point)
    {
      previous_ = best_;
      best_ = point;
      if (point.f != 0.0 && std::signbit(point.f) == std::signbit(opposite_.f))
      {
        opposite_ = previous_;
        last_step_ = std::abs(best_.x - previous_.x);
        step_before_ = last_step_;
      }
    }

  private:

    /// x at f = 0 on the line or the parabola x(f) through the points.
    double curve_at_zero() const
    {
      const auto [a, u] = previous_;
      const auto [b, v] = best_;
      const auto [c, w] = opposite_;
      if (a == c)
      {
        return a * v / (v - u) + b * u / (u - v);
      }
      return a * v * w / ((u - v) * (u - w)) + b * u * w / ((v - u) * (v - w)) +
        c * u * v / ((w - u) * (w - v));
    }

    PointOfCurve previous_;
    PointOfCurve best_;
    PointOfCurve opposite_;
    double tolerance_;
    double last_step_;
    double step_before_;
};

} // namespace

TEST(BracketedRootTests, KeplersEquationUpToTheParabola)
{
  // M = E - e sin E. The solution moves by dM / (1 - e cos E), so round-off in
  // M counts most for a nearly parabolic orbit near its perigee.
  const double tolerance {1.0e-13};
  for (const double eccentricity : {0.0, 0.3, 0.9, 0.999, 1.0})
  {
    for (const double anomaly : {0.05, 0.4, 1.7, 3.0})
    {
      const double mean {anomaly - eccentricity * std::sin(anomaly)};
      const double found {brent_root(
        [=](const double e)
        {
          return e - eccentricity * std::sin(e) - mean;
        },
        0.0,
        pi,
        tolerance,
        200)};
      const double conditioning {
        1.0 / (1.0 - eccentricity * std::cos(anomaly))};
      EXPECT_NEAR(
        found,
        anomaly,
        tolerance + 4.0 * epsilon * anomaly * (1.0 + conditioning));
    }
  }
}

TEST(BracketedRootTests, AChangeOfSignIsFoundWhateverTheFunction)
{
  // A jump, a vertical and a flat tangent, a root of order nine, and a sum in
  // which the secant points the wrong way. Each changes sign at 0.3 only.
  const double root {0.3};
  const double tolerance {1.0e-9};
  const std::vector<std::function<double(double)>> functions {
    [=](const double x)
    {
      return x < root ? -1.0e-6 : 1.0e6;
    },
    [=](const double x)
    {
      return std::cbrt(x - root);
    },
    [=](const double x)
    {
      return std::pow(x - root, 9);
    },
    [=](const double x)
    {
      return x < root ? 1.0e6 * (x - root) : 1.0e-6 * (x - root);
    },
    [=](const double x)
    {
      const double d {x - root};
      return d + 0.9 * std::abs(d) * std::sin(40.0 / (std::abs(d) + 1.0e-3));
    }};
  for (std::size_t i {0}; i < functions.size(); ++i)
  {
    for (const double upper : {1.0, 4.0, 1.0e6})
    {
      // Note 5.2: four times the number of halvings is enough.
      const int allowed {4 * halvings(-1.0, upper, tolerance)};
      double below {-1.0};
      double above {upper};
      const double found {brent_root(
        [&](const double x)
        {
          // The sign tells the side of the root, so the next point has to lie
          // between the nearest two so far.
          EXPECT_LE(below, x) << "function " << i;
          EXPECT_GE(above, x) << "function " << i;
          const double value {functions[i](x)};
          (value < 0.0 ? below : above) = x;
          return value;
        },
        -1.0,
        upper,
        tolerance,
        allowed)};
      EXPECT_NEAR(found, root, tolerance + 4.0 * epsilon) << "function " << i;
    }
  }
}

TEST(BracketedRootTests, EveryPointFollowsFromTheDefinitions)
{
  struct Case
  {
    std::function<double(double)> f;
    double lower;
    double upper;
    double tolerance;
  };
  // The three tables are those of the golden vectors.
  const PiecewiseLinear<double> uneven {
    {0.0, 6.0, 9.0, 15.0, 21.0},
    {-0.1, -60.0, 0.008, 3.0, 0.03}};
  const PiecewiseLinear<double> coarse {
    {-3.0, -2.0, 1.0, 8.0},
    {-1000.0, -4.0, 1.0, 1000.0}};
  const PiecewiseLinear<double> flat {
    {-5.0, 4.0, 7.0, 14.0, 15.0},
    {-4.0, -2.0, 0.001, 0.001, 4.0}};
  const std::vector<Case> cases {
    {[&uneven](const double x) { return uneven.value(x); }, 0.0, 21.0, 1.0e-8},
    {[&coarse](const double x) { return coarse.value(x); }, -3.0, 8.0, 0.5},
    {[&flat](const double x) { return flat.value(x); }, -5.0, 15.0, 0.5},
    {[](const double x) { return x * x * x - 2.0; }, 0.0, 2.0, 1.0e-10},
    {[](const double x) { return 1.0 - 8.0 * x * x * x; }, -2.0, 2.0, 1.0e-10},
    {[](const double x) { return (x + 3.0) * (x - 1.0) * (x - 1.0); },
      -4.0,
      4.0 / 3.0,
      1.0e-10},
    {[](const double x) { return x * x * x; }, -1.0, 4.0, 1.0e-8},
    {[](const double x) { return x * x * x * x * x * x * x * x * x; },
      -1.0,
      4.0,
      1.0e-8}};
  for (std::size_t i {0}; i < cases.size(); ++i)
  {
    const Case& each {cases[i]};
    std::vector<PointOfCurve> calls {};
    brent_root(
      [&](const double x)
      {
        calls.push_back(PointOfCurve {x, each.f(x)});
        return calls.back().f;
      },
      each.lower,
      each.upper,
      each.tolerance,
      200);
    ASSERT_GT(calls.size(), 2u);
    BrentByDefinition definition {calls[0], calls[1], each.tolerance};
    for (std::size_t k {2}; k < calls.size(); ++k)
    {
      const std::optional<double> next {definition.next()};
      ASSERT_TRUE(next.has_value()) << "function " << i << ", call " << k;
      EXPECT_NEAR(calls[k].x, *next, 1.0e-12 * (each.upper - each.lower))
        << "function " << i << ", call " << k;
      definition.evaluated(calls[k]);
    }
    EXPECT_FALSE(definition.next().has_value()) << "function " << i;
  }
}

TEST(BracketedRootTests, AJumpIsHalvedUntilTheBracketIsSmallEnough)
{
  // Both values have the size 1, so there is nothing to interpolate. After n
  // halvings the other side is 2^-n away. It has to be within the tolerance
  // plus 4 eps |x|, for 0.3 between 2^-52 and 2^-51.
  for (const double side : {1.0, -1.0})
  {
    for (const auto& [tolerance, halved] :
      {std::pair {0.0, 52}, std::pair {0x1.0p-20, 20}})
    {
      int evaluations {0};
      const double found {brent_root(
        [&](const double x)
        {
          ++evaluations;
          return x < 0.3 * side ? -1.0 : 1.0;
        },
        std::min(0.0, side),
        std::max(0.0, side),
        tolerance,
        100)};
      EXPECT_EQ(evaluations, 2 + halved);
      EXPECT_NEAR(found, 0.3 * side, tolerance + 4.0 * epsilon * 0.3);
    }
  }
}

TEST(BracketedRootTests, ASimpleRootCostsFarLessThanHalving)
{
  int evaluations {0};
  const double tolerance {1.0e-12};
  const double found {brent_root(
    [&](const double x)
    {
      ++evaluations;
      return std::exp(x) - 5.0;
    },
    0.0,
    4.0,
    tolerance,
    100)};
  EXPECT_NEAR(found, std::log(5.0), tolerance + 4.0 * epsilon * 2.0);
  EXPECT_LE(3 * evaluations, halvings(0.0, 4.0, tolerance));

  // The secant through the ends of a line is the line.
  EXPECT_EQ(
    brent_root(
      [](const double x)
      {
        return 3.0 * x - 1.5;
      },
      0.0,
      2.0,
      0.0,
      1),
    0.5);

  // x = (1 + y)^2 is its own parabola in y. The method asks for both ends and
  // for two secants before it has three points, and then for the root.
  Vector calls {};
  brent_root(
    [&calls](const double x)
    {
      calls.push_back(x);
      return std::sqrt(x) - 1.0;
    },
    0.25,
    4.0,
    1.0e-12,
    100);
  ASSERT_GT(calls.size(), 4u);
  EXPECT_NEAR(calls[4], 1.0, 8.0 * epsilon);
}

TEST(BracketedRootTests, UnitsThatArePowersOfTwoChangeNoBit)
{
  const auto cubic = [](const double x)
  {
    return x * x * x - 2.0 * x - 5.0;
  };
  // Wallis's equation, the example by which Newton's method became known.
  const double plain {brent_root(cubic, 2.0, 3.0, 0x1.0p-40, 100)};
  EXPECT_NEAR(plain, 2.0945514815423265, 0x1.0p-40);
  const double other_units {brent_root(
    [&](const double x)
    {
      return -0x1.0p300 * cubic(x * 0x1.0p-20);
    },
    0x1.0p21,
    0x1.8p21,
    0x1.0p-20,
    100)};
  EXPECT_EQ(other_units, plain * 0x1.0p20);
}

TEST(BracketedRootTests, AnInfiniteValueHasASignAndANaNHasNone)
{
  const auto logarithm = [](const double x)
  {
    return std::log(x);
  };
  EXPECT_NEAR(brent_root(logarithm, 0.0, 9.0, 1.0e-12, 200), 1.0, 2.0e-12);
  try
  {
    brent_root(logarithm, -1.0, 9.0, 1.0e-12, 200);
    FAIL() << "a NaN was accepted";
  }
  catch (const BracketedRootError<double>::NotANumber& error)
  {
    EXPECT_EQ(error.abscissa, -1.0);
  }
}

TEST(BracketedRootTests, WhatHasNoAnswerThrows)
{
  const auto line = [](const double x)
  {
    return x - 1.0;
  };
  EXPECT_EQ(brent_root(line, 1.0, 2.0, 0.0, 0), 1.0);
  EXPECT_EQ(brent_root(line, 0.0, 1.0, 0.0, 0), 1.0);
  try
  {
    brent_root(line, 2.0, 5.0, 0.0, 50);
    FAIL() << "there is no change of sign";
  }
  catch (const BracketedRootError<double>::NotBracketed& error)
  {
    EXPECT_EQ(error.value_at_lower, 1.0);
    EXPECT_EQ(error.value_at_upper, 4.0);
  }
  try
  {
    brent_root(
      [](const double x)
      {
        return x * x * x - 2.0;
      },
      0.0,
      2.0,
      0.0,
      4);
    FAIL() << "four iterations are not enough";
  }
  catch (const BracketedRootError<double>::DidNotConverge& error)
  {
    EXPECT_NEAR(error.estimate, std::cbrt(2.0), 0.2);
  }
  // A line takes one iteration, and none is allowed.
  EXPECT_THROW(
    brent_root(line, 0.0, 5.0, 0.0, 0),
    BracketedRootError<double>::DidNotConverge);
  EXPECT_THROW(brent_root(line, 5.0, 0.0, 0.0, 50), std::invalid_argument);
  EXPECT_THROW(brent_root(line, 1.0, 1.0, 0.0, 50), std::invalid_argument);
  EXPECT_THROW(brent_root(line, 0.0, infinity, 0.0, 50), std::invalid_argument);
  EXPECT_THROW(
    brent_root(line, -infinity, 2.0, 0.0, 50),
    std::invalid_argument);
  EXPECT_THROW(brent_root(line, 0.0, 5.0, -1.0, 50), std::invalid_argument);
  EXPECT_THROW(
    brent_root(line, 0.0, 5.0, not_a_number, 50),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// Several equations
//------------------------------------------------------------------------------

namespace
{

/// x^2 + y^2 = 25 and x y = 12: the triangle 3, 4, 5.
Vector triangle(const Vector& x)
{
  return {x[0] * x[0] + x[1] * x[1] - 25.0, x[0] * x[1] - 12.0};
}

Matrix slopes_of_triangle(const Vector& x)
{
  return Matrix::from_rows({{2.0 * x[0], 2.0 * x[1]}, {x[1], x[0]}});
}

NewtonScales<double> unit_scales(const std::size_t size)
{
  return NewtonScales<double> {Vector(size, 1.0), Vector(size, 1.0)};
}

NewtonSettings<double> working_precision()
{
  return NewtonSettings<double>::to_working_precision(50);
}

/// Hydrogen as a perfect gas in a pipe of constant area without friction, which
/// takes up heat: Humble (3.169) to (3.171), printed p. 124, with the sign of
/// v_1^2 corrected (note, section 10).
struct HeatedDuct
{
  double gamma {1.4};
  double gas_constant {8.314462618 / 2.016e-3};
  double pressure {300.0e3};
  double temperature {500.0};
  double mach {0.2};

  double heat_capacity() const
  {
    return gamma * gas_constant / (gamma - 1.0);
  }

  double velocity() const
  {
    return mach * std::sqrt(gamma * gas_constant * temperature);
  }

  double mass_flux() const
  {
    return pressure * velocity() / (gas_constant * temperature);
  }

  /// The heat that brings the flow to Mach 1. T_0 is proportional to
  /// F(m) = m (1 + (gamma-1)/2 m) / (1 + gamma m)^2 with m = M^2, which has
  /// its maximum at m = 1.
  double heat_to_choke() const
  {
    const auto f = [this](const double m)
    {
      return m * (1.0 + 0.5 * (gamma - 1.0) * m) /
        ((1.0 + gamma * m) * (1.0 + gamma * m));
    };
    const double stagnation {
      temperature * (1.0 + 0.5 * (gamma - 1.0) * mach * mach)};
    return heat_capacity() * stagnation * (f(1.0) / f(mach * mach) - 1.0);
  }

  /// Mass, momentum and energy at the outlet (p, T, v) against the inlet.
  Vector balances(const Vector& x, const double heat) const
  {
    return Vector {
      x[0] * x[2] / (gas_constant * x[1]) - mass_flux(),
      x[0] - pressure - mass_flux() * (velocity() - x[2]),
      heat_capacity() * (x[1] - temperature) +
        0.5 * (x[2] * x[2] - velocity() * velocity()) - heat};
  }

  /// Their derivatives, in kg/(m^2 s), Pa and J/kg over Pa, K and m/s.
  Matrix slopes(const Vector& x) const
  {
    const double density {x[0] / (gas_constant * x[1])};
    return Matrix::from_rows({
      {x[2] / (gas_constant * x[1]), -density * x[2] / x[1], density},
      {1.0, 0.0, mass_flux()},
      {0.0, heat_capacity(), x[2]}});
  }

  Vector inlet() const
  {
    return Vector {pressure, temperature, velocity()};
  }

  NewtonScales<double> scales(const double heat) const
  {
    return NewtonScales<double> {inlet(), {mass_flux(), pressure, heat}};
  }

  /// The state (p, T, v) after the heat, by Newton's method from the inlet.
  NewtonSolution<double> outlet(const double heat) const
  {
    return solve_system(
      [this, heat](const Vector& x)
      {
        return balances(x, heat);
      },
      inlet(),
      scales(heat),
      NewtonSettings<double>::to_working_precision(100));
  }
};

/// The points where F is called if it gives these values one after the other,
/// and zero from then on. The start is 0 and the slope -1, so the first full
/// step is the first value.
Vector calls_for(const Vector& values)
{
  Vector calls {};
  solve_system_with_jacobian(
    [&](const Vector& x)
    {
      calls.push_back(x[0]);
      return Vector {
        calls.size() <= values.size() ? values[calls.size() - 1] : 0.0};
    },
    [](const Vector&)
    {
      return Matrix::from_rows({{-1.0}});
    },
    Vector {0.0},
    unit_scales(1),
    working_precision());
  return calls;
}

} // namespace

TEST(NewtonSystemTests, TheErrorIsSquaredInEveryIteration)
{
  // e_{k+1} = J^-1 F''[e_k, e_k] / 2 to leading order, with
  // F''[e, e] / 2 = (e_x^2 + e_y^2, e_x e_y), note 6.2.
  const Vector root {4.0, 3.0};
  const auto inverse =
    LuFactorization<double>::factorize(slopes_of_triangle(root));
  Vector previous {};
  int compared {0};
  for (int iterations {1}; iterations <= 6; ++iterations)
  {
    Vector error {};
    try
    {
      error = solve_system_with_jacobian(
        triangle,
        slopes_of_triangle,
        Vector {5.0, 2.5},
        unit_scales(2),
        NewtonSettings<double> {0.0, 0.0, iterations}).unknowns;
    }
    catch (const NewtonError<double>::Failure& failure)
    {
      error = failure.estimate.unknowns;
    }
    error[0] -= root[0];
    error[1] -= root[1];
    const double size {std::hypot(error[0], error[1])};
    if (!previous.empty() && size > 1.0e-13 &&
      std::hypot(previous[0], previous[1]) < 0.1)
    {
      const Vector predicted {inverse.solve({
        previous[0] * previous[0] + previous[1] * previous[1],
        previous[0] * previous[1]})};
      EXPECT_NEAR(error[0] / predicted[0], 1.0, 0.1);
      EXPECT_NEAR(error[1] / predicted[1], 1.0, 0.1);
      ++compared;
    }
    previous = error;
  }
  EXPECT_GE(compared, 2);
}

TEST(NewtonSystemTests, DifferencesFindTheSameRootForNMoreCalls)
{
  int calls {0};
  const auto counted = [&calls](const Vector& x)
  {
    ++calls;
    return triangle(x);
  };
  const Vector start {5.0, 2.5};
  const auto exact = solve_system_with_jacobian(
    counted,
    slopes_of_triangle,
    start,
    unit_scales(2),
    working_precision());
  EXPECT_EQ(exact.evaluations, calls);
  calls = 0;
  const auto differences =
    solve_system(counted, start, unit_scales(2), working_precision());
  EXPECT_EQ(differences.evaluations, calls);
  EXPECT_EQ(differences.iterations, exact.iterations);
  EXPECT_EQ(
    differences.evaluations,
    exact.evaluations + 2 * exact.iterations);
  for (const auto& solution : {exact, differences})
  {
    EXPECT_NEAR(solution.unknowns[0], 4.0, 8.0 * epsilon);
    EXPECT_NEAR(solution.unknowns[1], 3.0, 8.0 * epsilon);
    EXPECT_EQ(solution.residuals, triangle(solution.unknowns));
  }
}

TEST(NewtonSystemTests, ADifferenceLooksAheadAndAtAnEdgeBack)
{
  // One unknown at a time moves by the root of eps, 2^-26, of its size or its
  // scale, whichever is larger. Ahead of 2 the square root does not exist.
  std::vector<Vector> calls {};
  const auto solution = solve_system(
    [&calls](const Vector& x)
    {
      calls.push_back(x);
      return Vector {std::sqrt(2.0 - x[0]) - 1.0, x[1] + 3000.0};
    },
    Vector {2.0, -1000.0},
    NewtonScales<double> {{4.0, 1.0}, {1.0, 1.0}},
    working_precision());
  ASSERT_GT(calls.size(), 3u);
  EXPECT_EQ(calls[1], (Vector {2.0 + 0x1.0p-24, -1000.0}));
  EXPECT_EQ(calls[2], (Vector {2.0 - 0x1.0p-24, -1000.0}));
  EXPECT_EQ(calls[3], (Vector {2.0, -1000.0 + 1000.0 * 0x1.0p-26}));
  EXPECT_NEAR(solution.unknowns[0], 1.0, 4.0 * epsilon);
  EXPECT_NEAR(solution.unknowns[1], -3000.0, 3000.0 * 4.0 * epsilon);
}

TEST(NewtonSystemTests, AKnownJacobianIsInPhysicalUnits)
{
  const HeatedDuct duct {};
  const double heat {0.7 * duct.heat_to_choke()};
  const auto by_differences = duct.outlet(heat);
  const auto solution = solve_system_with_jacobian(
    [&](const Vector& x)
    {
      return duct.balances(x, heat);
    },
    [&](const Vector& x)
    {
      return duct.slopes(x);
    },
    duct.inlet(),
    duct.scales(heat),
    NewtonSettings<double>::to_working_precision(100));
  EXPECT_EQ(solution.iterations, by_differences.iterations);
  // Three calls less for each Jacobian.
  EXPECT_EQ(
    solution.evaluations,
    by_differences.evaluations - 3 * solution.iterations);
  for (std::size_t j {0}; j < 3; ++j)
  {
    EXPECT_NEAR(solution.unknowns[j] / by_differences.unknowns[j], 1.0, 1e-12);
  }
}

TEST(NewtonSystemTests, TheStepIsShortenedToWhereTheParabolaIsFlat)
{
  // Along the step the squared residual starts at 1 with the slope -2. With
  // its value after a trial it makes the parabola 1 - 2 f + c f^2, which is
  // flat at c f = 1. The next trial is there, but not below a tenth of the
  // last one.
  const auto check =
    [](const double trial, const double value, const double next)
    {
      const double c {(value * value - 1.0 + 2.0 * trial) / (trial * trial)};
      if (c * trial < 10.0)
      {
        EXPECT_NEAR(c * next, 1.0, 16.0 * epsilon);
      }
      else
      {
        EXPECT_NEAR(next, 0.1 * trial, epsilon);
      }
    };
  for (const double y : {1.0, 1.2, 2.5, 3.5, 40.0})
  {
    for (const double z : {1.0, 1.6, 5.0})
    {
      const Vector calls {calls_for({1.0, y, z})};
      ASSERT_GT(calls.size(), 3u);
      EXPECT_EQ(calls[0], 0.0);
      EXPECT_EQ(calls[1], 1.0);
      check(1.0, y, calls[2]);
      check(calls[2], z, calls[3]);
    }
  }
  // The squared residual has to fall by 2e-4 of the fraction taken: to 0.9999
  // after the full step and to 0.99995 after half of it. The next step then
  // starts from there.
  EXPECT_EQ(calls_for({1.0, 0.99988})[2], 1.0 + 0.99988);
  EXPECT_LT(calls_for({1.0, 0.99992})[2], 1.0);
  EXPECT_EQ(calls_for({1.0, 1.0, 0.99993})[3], 0.5 + 0.99993);
  EXPECT_LT(calls_for({1.0, 1.0, 0.99997})[3], 0.5);
  // Without a number, or with one whose square is none, there is no parabola.
  for (const double y : {not_a_number, infinity, -infinity, 1.0e200})
  {
    const Vector calls {calls_for({1.0, y, y, 0.5})};
    ASSERT_GT(calls.size(), 3u);
    EXPECT_EQ(calls[2], 0.5);
    EXPECT_EQ(calls[3], 0.25);
  }
}

TEST(NewtonSystemTests, TheSearchEndsWhenTheStepIsRoundOff)
{
  // A residual that never changes: every trial halves the step, 2^k at first,
  // and the last one is 2^-51, twice eps.
  for (const int k : {-8, 0, 8})
  {
    try
    {
      solve_system_with_jacobian(
        [k](const Vector&)
        {
          return Vector {std::ldexp(1.0, k)};
        },
        [](const Vector&)
        {
          return Matrix::from_rows({{-1.0}});
        },
        Vector {0.0},
        unit_scales(1),
        working_precision());
      FAIL() << "a constant has no root";
    }
    catch (const NewtonError<double>::NoDescent& failure)
    {
      EXPECT_EQ(failure.estimate.iterations, 1);
      EXPECT_EQ(failure.estimate.evaluations, 1 + 52 + k);
      EXPECT_EQ(failure.estimate.unknowns[0], 0.0);
    }
  }
}

TEST(NewtonSystemTests, TheBetterOfTheLastTwoPointsIsReturned)
{
  // The last step is as long as the step tolerance, and the better residual as
  // large. Noise can make the value after the step the larger one.
  const NewtonSettings<double> settings {0.0, 0x1.0p-30, 5};
  for (const auto& [after, unknown, residual] : {
    std::array {0x1.0p-29, 0.0, 0x1.0p-30},
    std::array {0x1.0p-31, 0x1.0p-30, 0x1.0p-31}})
  {
    int calls {0};
    const auto solution = solve_system_with_jacobian(
      [&, value = after](const Vector&)
      {
        ++calls;
        return Vector {calls == 1 ? 0x1.0p-30 : value};
      },
      [](const Vector&)
      {
        return Matrix::from_rows({{-1.0}});
      },
      Vector {0.0},
      unit_scales(1),
      settings);
    EXPECT_EQ(solution.unknowns[0], unknown);
    EXPECT_EQ(solution.residuals[0], residual);
    EXPECT_EQ(solution.residual_norm, residual);
    EXPECT_EQ(solution.step_norm, 0x1.0p-30);
    EXPECT_EQ(solution.evaluations, 2);
  }
}

TEST(NewtonSystemTests, ASolutionAtTheStartCostsOneCall)
{
  // The triangle itself, with no tolerance and no iteration allowed.
  const auto solution = solve_system(
    triangle,
    Vector {4.0, 3.0},
    unit_scales(2),
    NewtonSettings<double> {0.0, 0.0, 0});
  EXPECT_EQ(solution.unknowns, (Vector {4.0, 3.0}));
  EXPECT_EQ(solution.residual_norm, 0.0);
  EXPECT_EQ(solution.step_norm, 0.0);
  EXPECT_EQ(solution.iterations, 0);
  EXPECT_EQ(solution.evaluations, 1);
}

TEST(NewtonSystemTests, ALinearSystemIsSolvedByItsFirstStep)
{
  Random random {41};
  const Matrix a {random.positive_definite(6)};
  const Vector b {1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
  const auto solution = solve_system_with_jacobian(
    [&](const Vector& x)
    {
      Vector residual {a.multiply_vector(x)};
      for (std::size_t i {0}; i < 6; ++i)
      {
        residual[i] -= b[i];
      }
      return residual;
    },
    [&](const Vector&)
    {
      return a;
    },
    Vector(6, 100.0),
    unit_scales(6),
    NewtonSettings<double> {1.0e-11, 0.0, 1});
  EXPECT_EQ(solution.iterations, 1);
  EXPECT_EQ(solution.evaluations, 2);
  const Vector direct {LuFactorization<double>::factorize(a).solve(b)};
  for (std::size_t i {0}; i < 6; ++i)
  {
    EXPECT_NEAR(solution.unknowns[i], direct[i], 1.0e-12);
  }
}

TEST(NewtonSystemTests, UnitsThatArePowersOfTwoChangeNoBit)
{
  const Vector start {5.0, 2.5};
  const auto plain =
    solve_system(triangle, start, unit_scales(2), working_precision());
  const double length {0x1.0p30};
  const double power {0x1.0p-17};
  const auto in_other_units = [&](const Vector& x)
  {
    Vector residual {triangle({x[0] / length, x[1]})};
    residual[1] *= power;
    return residual;
  };
  const Vector other_start {start[0] * length, start[1]};
  const NewtonScales<double> other_scales {{length, 1.0}, {1.0, power}};
  const auto other_units = solve_system(
    in_other_units,
    other_start,
    other_scales,
    working_precision());
  EXPECT_EQ(other_units.unknowns[0], plain.unknowns[0] * length);
  EXPECT_EQ(other_units.unknowns[1], plain.unknowns[1]);
  EXPECT_EQ(other_units.step_norm, plain.step_norm);
  EXPECT_EQ(other_units.residual_norm, plain.residual_norm);
  EXPECT_EQ(other_units.evaluations, plain.evaluations);

  // Also on the way, where the residuals are not yet zero.
  const auto after_two_steps = [](
    const auto& f,
    const Vector& from,
    const NewtonScales<double>& scales)
  {
    try
    {
      return solve_system(
        f,
        from,
        scales,
        NewtonSettings<double>::to_working_precision(2));
    }
    catch (const NewtonError<double>::DidNotConverge& failure)
    {
      return failure.estimate;
    }
  };
  const auto plain_estimate =
    after_two_steps(triangle, start, unit_scales(2));
  const auto other_estimate =
    after_two_steps(in_other_units, other_start, other_scales);
  EXPECT_GT(plain_estimate.residual_norm, 1.0e-3);
  EXPECT_EQ(other_estimate.residual_norm, plain_estimate.residual_norm);
  EXPECT_EQ(other_estimate.step_norm, plain_estimate.step_norm);
}

TEST(NewtonSystemTests, AHeatedDuctChokesAtTheMaximumOfItsStagnationTemperature)
{
  const HeatedDuct duct {};
  for (const double part : {0.1, 0.5, 0.9, 0.999})
  {
    const double heat {part * duct.heat_to_choke()};
    const auto solution = duct.outlet(heat);
    const double t2 {solution.unknowns[1]};
    const double v2 {solution.unknowns[2]};
    const double m {v2 * v2 / (duct.gamma * duct.gas_constant * t2)};
    // T_0 / (heat put in) fixes F(m); the subsonic branch has m < 1.
    const double stagnation {t2 * (1.0 + 0.5 * (duct.gamma - 1.0) * m)};
    const double at_inlet {
      duct.temperature *
        (1.0 + 0.5 * (duct.gamma - 1.0) * duct.mach * duct.mach)};
    EXPECT_NEAR(
      stagnation / (at_inlet + heat / duct.heat_capacity()),
      1.0,
      1.0e-13) << part;
    EXPECT_GT(m, duct.mach * duct.mach);
    EXPECT_LT(m, 1.0);
    // Momentum: p (1 + gamma M^2) is constant.
    EXPECT_NEAR(
      solution.unknowns[0] * (1.0 + duct.gamma * m) /
        (duct.pressure * (1.0 + duct.gamma * duct.mach * duct.mach)),
      1.0,
      1.0e-13) << part;
  }
  // More heat than that leaves no steady flow with this mass flux.
  EXPECT_THROW(
    duct.outlet(1.001 * duct.heat_to_choke()),
    NewtonError<double>::Failure);
  EXPECT_THROW(
    duct.outlet(2.0 * duct.heat_to_choke()),
    NewtonError<double>::Failure);
}

TEST(NewtonSystemTests, AFailureCarriesItsReasonAndItsBestPoint)
{
  const auto square = [](const Vector& x)
  {
    return Vector {x[0] * x[0] + 1.0};
  };
  try
  {
    solve_system(square, Vector {3.0}, unit_scales(1), working_precision());
    FAIL() << "x^2 + 1 has no root";
  }
  catch (const NewtonError<double>::Failure& failure)
  {
    EXPECT_GE(failure.estimate.residual_norm, 1.0);
    EXPECT_LT(std::abs(failure.estimate.unknowns[0]), 3.0);
  }
  // The second equation is twice the first: the second unknown is free.
  try
  {
    solve_system_with_jacobian(
      [](const Vector& x)
      {
        return Vector {x[0] + x[1] - 1.0, 2.0 * x[0] + 2.0 * x[1] - 3.0};
      },
      [](const Vector&)
      {
        return Matrix::from_rows({{1.0, 1.0}, {2.0, 2.0}});
      },
      Vector {0.0, 0.0},
      unit_scales(2),
      working_precision());
    FAIL() << "the equations contradict each other";
  }
  catch (const NewtonError<double>::SingularJacobian& failure)
  {
    EXPECT_EQ(failure.unknown, 1u);
    EXPECT_EQ(failure.estimate.unknowns, (Vector {0.0, 0.0}));
  }
  // A Jacobian with the wrong sign climbs.
  EXPECT_THROW(
    solve_system_with_jacobian(
      [](const Vector& x)
      {
        return Vector {x[0] - 1.0};
      },
      [](const Vector&)
      {
        return Matrix::from_rows({{-1.0}});
      },
      Vector {0.0},
      unit_scales(1),
      working_precision()),
    NewtonError<double>::NoDescent);
  // A slope so small that the step to the root is not a number.
  try
  {
    solve_system_with_jacobian(
      [](const Vector& x)
      {
        return Vector {1.0 + 1.0e-310 * x[0]};
      },
      [](const Vector&)
      {
        return Matrix::from_rows({{1.0e-310}});
      },
      Vector {0.0},
      unit_scales(1),
      working_precision());
    FAIL() << "the root is at -1e310";
  }
  catch (const NewtonError<double>::SingularJacobian& failure)
  {
    EXPECT_EQ(failure.unknown, 0u);
  }
  for (const std::size_t row : {0u, 1u})
  {
    for (const std::size_t column : {0u, 1u})
    {
      try
      {
        solve_system_with_jacobian(
          triangle,
          [row, column](const Vector&)
          {
            Matrix jacobian {Matrix::identity(2)};
            jacobian.set(row, column, not_a_number);
            return jacobian;
          },
          Vector {5.0, 2.5},
          unit_scales(2),
          working_precision());
        FAIL() << "a NaN was accepted";
      }
      catch (const NewtonError<double>::JacobianNotFinite& failure)
      {
        EXPECT_EQ(failure.residual, row);
        EXPECT_EQ(failure.unknown, column);
      }
    }
  }
  for (const std::size_t place : {0u, 1u})
  {
    Vector start {1.0, 1.0};
    start[place] = -1.0;
    try
    {
      solve_system(
        [](const Vector& x)
        {
          return Vector {std::log(x[0]), std::log(x[1])};
        },
        start,
        unit_scales(2),
        working_precision());
      FAIL() << "the start is outside the domain";
    }
    catch (const NewtonError<double>::NotFiniteAtStart& error)
    {
      EXPECT_EQ(error.index, place);
    }
    // The start itself: F is not called, and the unknown is the one named.
    for (const double value : {not_a_number, infinity})
    {
      start[place] = value;
      try
      {
        solve_system(
          [](const Vector& x)
          {
            ADD_FAILURE() << "F was called at " << x[0] << ", " << x[1];
            return x;
          },
          start,
          unit_scales(2),
          working_precision());
        FAIL() << "a start at " << value << " was accepted";
      }
      catch (const NewtonError<double>::NotFiniteAtStart& error)
      {
        EXPECT_EQ(error.index, place);
      }
    }
  }
  // A residual that is a number, and none on its scale.
  EXPECT_THROW(
    solve_system(
      [](const Vector&)
      {
        return Vector {1.0e300};
      },
      Vector {1.0},
      NewtonScales<double> {{1.0}, {1.0e-300}},
      working_precision()),
    NewtonError<double>::NotFiniteAtStart);
  EXPECT_THROW(
    solve_system(
      triangle,
      Vector {5.0, 2.5},
      unit_scales(2),
      NewtonSettings<double>::to_working_precision(2)),
    NewtonError<double>::DidNotConverge);
}

TEST(NewtonSystemTests, AShortStepIsNoProofAndInfinityIsNoSolution)
{
  // ln(x / 1e-12) = 0 with the scale 1 for x: from 1e-9 the step is 7e-9 and
  // the residual 7.
  const auto trace = [](const Vector& x)
  {
    return Vector {std::log(x[0] / 1.0e-12)};
  };
  const auto solution =
    solve_system(
      trace,
      Vector {1.0e-9},
      NewtonScales<double> {{1.0e-9}, {1.0}},
      working_precision());
  EXPECT_NEAR(solution.unknowns[0] / 1.0e-12, 1.0, 1.0e-7);
  const auto with_slope = solve_system_with_jacobian(
    trace,
    [](const Vector& x)
    {
      return Matrix::from_rows({{1.0 / x[0]}});
    },
    Vector {1.0e-9},
    unit_scales(1),
    working_precision());
  EXPECT_NEAR(with_slope.unknowns[0] / 1.0e-12, 1.0, 1.0e-7);

  // A table that holds its last value is satisfied at infinity as well.
  const PiecewiseLinear<float> table {
    {0.0f, 8.0e37f, 8.5e37f},
    {0.0f, 1.0e-3f, 1.0f}};
  const auto on_the_plateau = solve_system(
    [&table](const std::vector<float>& x)
    {
      EXPECT_TRUE(std::isfinite(x[0]));
      return std::vector<float> {table.value(x[0]) - 1.0f};
    },
    std::vector<float> {1.0e37f},
    NewtonScales<float> {{8.0e37f}, {1.0f}},
    NewtonSettings<float>::to_working_precision(50));
  EXPECT_TRUE(std::isfinite(on_the_plateau.unknowns[0]));
  EXPECT_EQ(on_the_plateau.residuals[0], 0.0f);
}

TEST(NewtonSystemTests, InputThatDoesNotFitIsRefused)
{
  using Scales = NewtonScales<double>;
  using Settings = NewtonSettings<double>;
  EXPECT_THROW((Scales {{}, {}}), std::invalid_argument);
  EXPECT_THROW((Scales {{1.0}, {1.0, 1.0}}), std::invalid_argument);
  EXPECT_THROW((Scales {{1.0, 0.0}, {1.0, 1.0}}), std::invalid_argument);
  EXPECT_THROW((Scales {{1.0}, {infinity}}), std::invalid_argument);
  EXPECT_THROW((Settings {-1.0, 0.0, 5}), std::invalid_argument);
  EXPECT_THROW((Settings {0.0, -1.0, 5}), std::invalid_argument);
  EXPECT_THROW((Settings {0.0, not_a_number, 5}), std::invalid_argument);
  EXPECT_THROW((Settings {0.0, 0.0, -1}), std::invalid_argument);
  EXPECT_THROW(
    solve_system(triangle, Vector {1.0}, unit_scales(2), working_precision()),
    std::invalid_argument);
  EXPECT_THROW(
    solve_system(
      triangle,
      Vector {1.0, 2.0, 3.0},
      unit_scales(3),
      working_precision()),
    std::invalid_argument);
  for (const auto& [rows, columns] :
    {std::array {3u, 3u}, std::array {2u, 3u}, std::array {3u, 2u}})
  {
    EXPECT_THROW(
      solve_system_with_jacobian(
        triangle,
        [size = std::pair {rows, columns}](const Vector&)
        {
          return Matrix::zeros(size.first, size.second);
        },
        Vector {5.0, 2.5},
        unit_scales(2),
        working_precision()),
      std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Tables
//------------------------------------------------------------------------------

TEST(TableTests, AParabolaIsMissedByAQuarterOfTheSquaredInterval)
{
  // The bound h^2 max|f''| / 8 is reached in the middle: for x^2 the error is
  // h^2 / 4. With these numbers all operations are exact.
  const Vector knots {0.0, 1.0, 4.0, 4.5, 8.0};
  Vector squares {};
  for (const double x : knots)
  {
    squares.push_back(x * x);
  }
  const PiecewiseLinear<double> table {knots, squares};
  for (std::size_t i {0}; i + 1 < knots.size(); ++i)
  {
    const double h {knots[i + 1] - knots[i]};
    const double middle {0.5 * (knots[i] + knots[i + 1])};
    EXPECT_EQ(table.value(middle) - middle * middle, 0.25 * h * h);
    EXPECT_EQ(table.value(knots[i]), squares[i]);
    EXPECT_EQ(table.derivative(middle), knots[i] + knots[i + 1]);
    EXPECT_EQ(table.derivative(knots[i]), knots[i] + knots[i + 1]);
  }
  // The ends are held.
  EXPECT_EQ(table.value(8.0), 64.0);
  EXPECT_EQ(table.value(infinity), 64.0);
  EXPECT_EQ(table.value(-1.0), 0.0);
  EXPECT_EQ(table.derivative(8.0), 12.5);
  EXPECT_EQ(table.derivative(8.1), 0.0);
  EXPECT_EQ(table.derivative(-0.1), 0.0);
  EXPECT_TRUE(std::isnan(table.value(not_a_number)));
  EXPECT_TRUE(std::isnan(table.derivative(not_a_number)));
}

TEST(TableTests, AFixedTableIsTheSameFunctionBitForBit)
{
  Random random {43};
  Vector knots {0.0};
  Vector values {1.0};
  for (int i {1}; i < 12; ++i)
  {
    knots.push_back(knots.back() + random.between(0.01, 1.0));
    values.push_back(random.between(-1.0, 1.0));
  }
  const PiecewiseLinear<double> table {knots, values};
  const auto fixed = FixedTable<double, 16>::from_knots(knots, values);
  EXPECT_EQ(fixed.count, 12);
  for (int i {-100}; i <= 1000; ++i)
  {
    const double x {0.01 * i};
    EXPECT_EQ(fixed.value(x), table.value(x));
  }
  EXPECT_TRUE(std::isnan(fixed.value(not_a_number)));
  EXPECT_THROW(
    (FixedTable<double, 11>::from_knots(knots, values)),
    std::invalid_argument);
  // No place is left over. A tabulated value comes back exactly.
  const auto full = FixedTable<double, 12>::from_knots(knots, values);
  EXPECT_EQ(full.count, 12);
  for (std::size_t i {0}; i < knots.size(); ++i)
  {
    EXPECT_EQ(full.value(knots[i]), values[i]);
    EXPECT_EQ(table.value(knots[i]), values[i]);
  }
  // Also at the end, where 1e16 + (1 - 1e16) is not 1.
  const auto falling =
    FixedTable<double, 2>::from_knots({0.0, 1.0}, {1.0e16, 1.0});
  EXPECT_EQ(falling.value(1.0), 1.0);
  const auto constant = FixedTable<double, 3>::from_knots({2.0}, {9.0});
  for (const double x : {-infinity, 2.0, 5.0})
  {
    EXPECT_EQ(constant.value(x), 9.0);
  }
  // What the growing table refuses.
  std::swap(knots[3], knots[4]);
  EXPECT_THROW(
    (FixedTable<double, 16>::from_knots(knots, values)),
    std::invalid_argument);
  EXPECT_THROW(
    (FixedTable<double, 3>::from_knots({}, {})),
    std::invalid_argument);

  // A table nobody filled, and one with a count that cannot be.
  FixedTable<double, 4> empty {};
  EXPECT_TRUE(std::isnan(empty.value(0.0)));
  empty.count = 5;
  EXPECT_TRUE(std::isnan(empty.value(0.0)));
}

namespace
{

/// The least value of p' / D over an interval of a Hermite cubic with the
/// secant D and the end slopes left and right, from its vertex.
double least_relative_slope(
  const double secant,
  const double left,
  const double right)
{
  const double a {left / secant};
  const double b {right / secant};
  // p'/D = a + 2 (3 - 2 a - b) t + 3 (a + b - 2) t^2.
  const double linear {2.0 * (3.0 - 2.0 * a - b)};
  const double quadratic {3.0 * (a + b - 2.0)};
  double least {std::min(a, b)};
  if (quadratic > 0.0)
  {
    const double vertex {-linear / (2.0 * quadratic)};
    if (vertex > 0.0 && vertex < 1.0)
    {
      least = std::min(least, a + 0.5 * linear * vertex);
    }
  }
  return least;
}

} // namespace

TEST(TableTests, TheMonotoneCubicHasNoTurningPointBetweenItsKnots)
{
  // The slope is a parabola on every interval, so its least value is known
  // without sampling. Steps differ by up to six decades.
  Random random {47};
  int limited {0};
  for (int trial {0}; trial < 200; ++trial)
  {
    const double direction {trial % 2 == 0 ? 1.0 : -1.0};
    Vector knots {-3.0};
    Vector values {direction};
    for (int i {1}; i < 10; ++i)
    {
      knots.push_back(knots.back() + std::pow(10.0, random.between(-2.0, 1.0)));
      values.push_back(
        values.back() + direction * std::pow(10.0, random.between(-3.0, 3.0)));
    }
    const MonotoneCubic<double> curve {knots, values};
    for (std::size_t i {0}; i < knots.size(); ++i)
    {
      EXPECT_EQ(curve.value(knots[i]), values[i]);
      EXPECT_EQ(curve.derivative(knots[i]), curve.slopes()[i]);
    }
    for (std::size_t i {0}; i + 1 < knots.size(); ++i)
    {
      const double secant {
        (values[i + 1] - values[i]) / (knots[i + 1] - knots[i])};
      EXPECT_GE(
        least_relative_slope(secant, curve.slopes()[i], curve.slopes()[i + 1]),
        -8.0 * epsilon);
      // On the circle of radius 3 the limiter has shortened a slope.
      const double a {curve.slopes()[i] / secant};
      const double b {curve.slopes()[i + 1] / secant};
      limited += std::abs(std::hypot(a, b) - 3.0) < 1.0e-12 ? 1 : 0;
      // The value agrees with the Hermite form at the middle.
      const double h {knots[i + 1] - knots[i]};
      EXPECT_NEAR(
        curve.value(knots[i] + 0.5 * h),
        0.5 * (values[i] + values[i + 1]) +
          0.125 * h * (curve.slopes()[i] - curve.slopes()[i + 1]),
        1.0e-12 * std::abs(values.back() - values.front()));
    }
  }
  EXPECT_GT(limited, 100);
}

TEST(TableTests, ATurnOrAPlateauOfTheDataIsOneOfTheCurve)
{
  // Rises, falls and steps of zero in any order, and secants of 1 beside much
  // steeper ones.
  Random random {61};
  const std::array<double, 6> steps {0.0, 0.0, 1.0, -1.0, 80.0, -300.0};
  int turns {0};
  int plateaus {0};
  for (int trial {0}; trial < 200; ++trial)
  {
    Vector knots {0.0};
    Vector values {0.0};
    for (int i {1}; i < 9; ++i)
    {
      knots.push_back(knots.back() + 1.0);
      values.push_back(
        values.back() +
        steps[static_cast<std::size_t>(random.between(0.0, 6.0))]);
    }
    const MonotoneCubic<double> curve {knots, values};
    const Vector& slopes {curve.slopes()};
    for (std::size_t i {0}; i < 8; ++i)
    {
      const double secant {values[i + 1] - values[i]};
      if (secant == 0.0)
      {
        ++plateaus;
        EXPECT_EQ(slopes[i], 0.0);
        EXPECT_EQ(slopes[i + 1], 0.0);
        EXPECT_EQ(curve.value(knots[i] + 0.3), values[i]);
        EXPECT_EQ(curve.derivative(knots[i] + 0.3), 0.0);
        continue;
      }
      EXPECT_GE(
        least_relative_slope(secant, slopes[i], slopes[i + 1]),
        -8.0 * epsilon);
      if (i > 0 && secant * (values[i] - values[i - 1]) < 0.0)
      {
        ++turns;
        EXPECT_EQ(slopes[i], 0.0);
      }
    }
    // Two nodes integrate the slope, a parabola in x, exactly. The change of
    // the value comes back.
    const GaussLegendreRule<double> rule {2};
    for (std::size_t i {0}; i < 8; ++i)
    {
      const double change {rule.integrate(
        [&curve](const double x)
        {
          return curve.derivative(x);
        },
        knots[i],
        knots[i + 1])};
      EXPECT_NEAR(change, values[i + 1] - values[i], 1.0e-12);
    }
  }
  EXPECT_GT(turns, 100);
  EXPECT_GT(plateaus, 100);
}

TEST(TableTests, AParabolaWithoutAnExtremumIsReproduced)
{
  // Its vertex is at the first knot, where one slope is zero and the next one
  // twice the secant.
  const Vector knots {-2.0, 1.0, 1.25, 2.0, 4.0, 4.5};
  const auto parabola = [](const double x)
  {
    return 3.0 - 2.0 * x - 0.5 * x * x;
  };
  Vector values {};
  for (const double x : knots)
  {
    values.push_back(parabola(x));
  }
  const MonotoneCubic<double> curve {knots, values};
  for (int i {0}; i <= 104; ++i)
  {
    const double x {-2.0 + i / 16.0};
    EXPECT_NEAR(curve.value(x), parabola(x), 32.0 * epsilon);
    EXPECT_NEAR(curve.derivative(x), -2.0 - x, 64.0 * epsilon);
  }
  EXPECT_EQ(curve.value(-3.0), values.front());
  EXPECT_EQ(curve.derivative(-3.0), 0.0);
  EXPECT_EQ(curve.value(9.0), values.back());
  EXPECT_EQ(curve.derivative(9.0), 0.0);
  EXPECT_TRUE(std::isnan(curve.value(not_a_number)));
  EXPECT_TRUE(std::isnan(curve.derivative(not_a_number)));

  // Slopes whose product underflows are not mistaken for a turn.
  const MonotoneCubic<float> slight {
    {0.0f, 1.0f, 2.0f},
    {0.0f, 1.0e-30f, 3.0e-30f}};
  EXPECT_FLOAT_EQ(slight.slopes()[1] * 1.0e30f, 1.5f);
}

TEST(TableTests, AnEnthalpyTableGivesBackItsTemperature)
{
  // A diatomic gas in units of R theta: h = 3.5 T + 1 / (e^(1/T) - 1), with T
  // over the vibrational temperature. The curve through the knots is third
  // order accurate and has one inverse.
  const auto enthalpy = [](const double t)
  {
    return 3.5 * t + 1.0 / std::expm1(1.0 / t);
  };
  const auto table = [&enthalpy](const int intervals)
  {
    Vector knots {};
    Vector values {};
    for (int i {0}; i <= intervals; ++i)
    {
      knots.push_back(0.1 + 1.4 * i / intervals);
      values.push_back(enthalpy(knots.back()));
    }
    return MonotoneCubic<double> {knots, values};
  };
  const auto worst = [&](const MonotoneCubic<double>& curve)
  {
    double largest {0.0};
    for (int i {1}; i < 400; ++i)
    {
      const double t {0.1 + 1.4 * i / 400.0};
      const double back {brent_root(
        [&](const double x)
        {
          return curve.value(x) - enthalpy(t);
        },
        0.1,
        1.5,
        1.0e-14,
        200)};
      largest = std::max(largest, std::abs(back - t));
    }
    return largest;
  };
  // The vibration sets in within the first tenth of the table, so its knots
  // have to be close before the order shows.
  const double coarse {worst(table(80))};
  const double fine {worst(table(160))};
  EXPECT_LE(fine, 1.0e-6);
  EXPECT_NEAR(std::log2(coarse / fine), 3.0, 0.3);
}

TEST(TableTests, ABilinearMapIsExactForItsOwnKind)
{
  // f = 1 + 2 x - 3 y + 4 x y on a grid of small dyadic numbers: exact.
  const auto f = [](const double x, const double y)
  {
    return 1.0 + 2.0 * x - 3.0 * y + 4.0 * x * y;
  };
  const Vector first {-1.0, 0.0, 2.0};
  const Vector second {0.0, 0.5, 1.0, 3.0};
  Matrix values {Matrix::zeros(3, 4)};
  for (std::size_t i {0}; i < 3; ++i)
  {
    for (std::size_t j {0}; j < 4; ++j)
    {
      values.set(i, j, f(first[i], second[j]));
    }
  }
  const BilinearTable<double> table {first, second, values};
  const BilinearTable<double> transposed {second, first, values.transpose()};
  for (const double x : {-1.0, -0.75, 0.0, 0.5, 1.25, 2.0})
  {
    for (const double y : {0.0, 0.125, 0.5, 0.875, 1.0, 2.5, 3.0})
    {
      EXPECT_EQ(table.value(x, y), f(x, y));
      EXPECT_EQ(transposed.value(y, x), f(x, y));
    }
  }
  EXPECT_EQ(table.value(-9.0, 2.5), f(-1.0, 2.5));
  EXPECT_EQ(table.value(0.5, infinity), f(0.5, 3.0));
  EXPECT_TRUE(std::isnan(table.value(0.5, not_a_number)));
  EXPECT_TRUE(std::isnan(table.value(not_a_number, 9.0)));
  EXPECT_THROW(
    (BilinearTable<double> {first, second, values.transpose()}),
    std::invalid_argument);
  EXPECT_THROW(
    (BilinearTable<double> {{-1.0, 0.0, 0.0}, second, values}),
    std::invalid_argument);
  EXPECT_THROW(
    (BilinearTable<double> {first, {0.0, 0.5, 3.0, 1.0}, values}),
    std::invalid_argument);
  for (std::size_t i {0}; i < 3; ++i)
  {
    for (std::size_t j {0}; j < 4; ++j)
    {
      Matrix with_a_gap {values};
      with_a_gap.set(i, j, not_a_number);
      EXPECT_THROW(
        (BilinearTable<double> {first, second, with_a_gap}),
        std::invalid_argument);
    }
  }
}

TEST(TableTests, WhatCannotBeReadIsRefused)
{
  using Linear = PiecewiseLinear<double>;
  using Cubic = MonotoneCubic<double>;
  EXPECT_THROW((Linear {{}, {}}), std::invalid_argument);
  EXPECT_THROW((Linear {{0.0, 1.0}, {0.0}}), std::invalid_argument);
  EXPECT_THROW((Linear {{0.0, 0.0}, {0.0, 1.0}}), std::invalid_argument);
  EXPECT_THROW((Linear {{1.0, 0.0}, {0.0, 1.0}}), std::invalid_argument);
  EXPECT_THROW((Linear {{0.0, infinity}, {0.0, 1.0}}), std::invalid_argument);
  EXPECT_THROW((Linear {{-infinity, 0.0}, {0.0, 1.0}}), std::invalid_argument);
  EXPECT_THROW(
    (Linear {{0.0, 1.0}, {0.0, not_a_number}}),
    std::invalid_argument);
  EXPECT_THROW((Linear {{0.0, 1.0}, {infinity, 0.0}}), std::invalid_argument);
  // Between these knots x - x_0 is not a number, and the value at 0 would come
  // out as 0 instead of 1/2.
  EXPECT_THROW(
    (Linear {{-1.7e308, 1.7e308}, {0.0, 1.0}}),
    std::invalid_argument);
  EXPECT_THROW(
    (Linear {{0.0, 1.0}, {-1.7e308, 1.7e308}}),
    std::invalid_argument);
  // This span is a number, and twice the span is not. The extreme values need
  // not come first or last.
  EXPECT_THROW(
    (Linear {{-6.0e307, 6.0e307}, {0.0, 1.0}}),
    std::invalid_argument);
  EXPECT_THROW(
    (Linear {{0.0, 1.0, 2.0, 3.0}, {0.0, -6.0e307, 6.0e307, 0.0}}),
    std::invalid_argument);
  EXPECT_EQ((Linear {{-4.0e307, 4.0e307}, {0.0, 1.0}}).value(0.0), 0.5);
  EXPECT_EQ((Linear {{2.0}, {9.0}}).value(-5.0), 9.0);

  EXPECT_THROW((Cubic {{0.0}, {0.0}}), std::invalid_argument);
  EXPECT_EQ((Cubic {{0.0, 2.0}, {1.0, 5.0}}).value(0.5), 2.0);
  // A slope of 1e400.
  EXPECT_THROW(
    (Cubic {{0.0, 1.0e-200, 1.0}, {0.0, 1.0e200, 1.0e200}}),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// Quadrature
//------------------------------------------------------------------------------

namespace
{

/// P_0(x) to P_n(x).
Vector legendre_polynomials(const int n, const double x)
{
  Vector p {1.0, x};
  for (int j {1}; j < n; ++j)
  {
    const std::size_t k {static_cast<std::size_t>(j)};
    p.push_back(((2 * j + 1) * x * p[k] - j * p[k - 1]) / (j + 1));
  }
  return p;
}

} // namespace

TEST(GaussLegendreTests, TheRuleKeepsTheOrthogonalityOfThePolynomials)
{
  // The sum over the nodes of w P_i P_j equals the integral
  // 2 delta_ij / (2 i + 1) as long as i + j <= 2 n - 1. For i = j = n, one
  // degree more, it is 0: the nodes are the zeros of P_n.
  for (const int n : {1, 2, 3, 6, 11, 20})
  {
    const GaussLegendreRule<double> rule {static_cast<std::size_t>(n)};
    Matrix sums {Matrix::zeros(
      static_cast<std::size_t>(n) + 1,
      static_cast<std::size_t>(n) + 1)};
    for (std::size_t k {0}; k < rule.nodes().size(); ++k)
    {
      const Vector p {legendre_polynomials(n, rule.nodes()[k])};
      for (std::size_t i {0}; i <= static_cast<std::size_t>(n); ++i)
      {
        for (std::size_t j {0}; j <= static_cast<std::size_t>(n); ++j)
        {
          sums.add_to(i, j, rule.weights()[k] * p[i] * p[j]);
        }
      }
    }
    for (int i {0}; i <= n; ++i)
    {
      for (int j {0}; j <= n; ++j)
      {
        const double exact {i == j && i < n ? 2.0 / (2 * i + 1) : 0.0};
        EXPECT_NEAR(
          sums.get(static_cast<std::size_t>(i), static_cast<std::size_t>(j)),
          exact,
          4.0 * n * epsilon) << n << ": " << i << ", " << j;
      }
    }
  }
}

TEST(GaussLegendreTests, TheNodesAreTheEigenvaluesOfTheRecurrence)
{
  // Golub and Welsch: x P = J P for the symmetric tridiagonal J with
  // k / sqrt(4 k^2 - 1) next to the diagonal. The nodes are its eigenvalues
  // and a weight is twice the square of the first component of its vector.
  for (const std::size_t n : {2u, 7u, 24u, 60u})
  {
    Matrix recurrence {Matrix::zeros(n, n)};
    for (std::size_t k {1}; k < n; ++k)
    {
      const double degree {static_cast<double>(k)};
      const double entry {degree / std::sqrt(4.0 * degree * degree - 1.0)};
      recurrence.set(k, k - 1, entry);
      recurrence.set(k - 1, k, entry);
    }
    const auto solution = symmetric_eigen_decomposition(recurrence);
    const GaussLegendreRule<double> rule {n};
    for (std::size_t k {0}; k < n; ++k)
    {
      const double first {solution.vectors.get(0, k)};
      const double allowed {4.0 * static_cast<double>(n) * epsilon};
      EXPECT_NEAR(rule.nodes()[k], solution.values[k], allowed);
      EXPECT_NEAR(rule.weights()[k], 2.0 * first * first, allowed);
    }
  }
}

TEST(GaussLegendreTests, APoleOutsideTheIntervalSetsTheRateOfConvergence)
{
  // 1 / (1 + x^2) has poles at -+i. Its error falls by (1 + sqrt(2))^2 = 5.83
  // for each node, the square of the size of the ellipse through the poles.
  const auto f = [](const double x)
  {
    return 1.0 / (1.0 + x * x);
  };
  std::vector<double> errors {};
  for (std::size_t n {4}; n <= 14; n += 2)
  {
    errors.push_back(std::abs(integrate(f, -1.0, 1.0, n) - 0.5 * pi));
  }
  const double rate {std::pow(1.0 + std::numbers::sqrt2, 4)};
  for (std::size_t i {1}; i < errors.size(); ++i)
  {
    EXPECT_NEAR(errors[i - 1] / errors[i] / rate, 1.0, 0.05);
  }
}

TEST(GaussLegendreTests, AHeatCapacityIntegratesToTheEnthalpy)
{
  // The vibration of a diatomic molecule: c_v / R = u^2 e^u / (e^u - 1)^2 with
  // u = theta / T, and the energy theta / (e^u - 1). 3340 K is of the size of
  // the vibrational temperature of nitrogen.
  const double theta {3340.0};
  const double lower {300.0};
  const double upper {3500.0};
  const auto capacity = [theta](const double t)
  {
    const double u {theta / t};
    const double x {std::expm1(u)};
    return u * u * std::exp(u) / (x * x);
  };
  const auto energy = [theta](const double t)
  {
    return theta / std::expm1(theta / t);
  };
  const GaussLegendreRule<double> rule {24};
  const double change {energy(upper) - energy(lower)};
  EXPECT_NEAR(rule.integrate(capacity, lower, upper) / change, 1.0, 1.0e-10);
  EXPECT_EQ(
    rule.integrate(capacity, upper, lower),
    -rule.integrate(capacity, lower, upper));
}

TEST(GaussLegendreTests, ARuleThatDoesNotExistIsRefused)
{
  const auto one = [](const double)
  {
    return 1.0;
  };
  EXPECT_THROW(GaussLegendreRule<double> {0}, std::invalid_argument);
  EXPECT_THROW(integrate(one, 0.0, infinity, 4), std::invalid_argument);
  EXPECT_THROW(integrate(one, 0.0, 1.0, 0), std::invalid_argument);
  const GaussLegendreRule<double> rule {4};
  EXPECT_TRUE(std::isnan(rule.integrate(one, 0.0, infinity)));
  EXPECT_TRUE(std::isnan(rule.integrate(one, not_a_number, 1.0)));

  // In single precision the largest zero of P_n rounds to 1 for n of several
  // thousand. A rule that is returned has nodes inside the interval and
  // positive weights; the last of these does not exist.
  int refused {0};
  for (const std::size_t n : {1000u, 7254u, 8000u, 9000u, 9500u, 10000u})
  {
    try
    {
      const GaussLegendreRule<float> single {n};
      EXPECT_LT(single.nodes().back(), 1.0f);
      EXPECT_TRUE(std::is_sorted(single.nodes().begin(), single.nodes().end()));
      EXPECT_GT(
        *std::min_element(single.weights().begin(), single.weights().end()),
        0.0f);
    }
    catch (const std::runtime_error&)
    {
      ++refused;
    }
  }
  EXPECT_GE(refused, 1);
  EXPECT_LE(refused, 5);
}

} // namespace NumericalFoundations
} // namespace GoogleUnitTests
