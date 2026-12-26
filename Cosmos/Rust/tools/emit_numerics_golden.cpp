//------------------------------------------------------------------------------
/// \file emit_numerics_golden.cpp
/// \brief Golden vectors of the numerical foundations from the C++ reference
///   (Cosmos/Source/Numerical), for the Rust twin (cosmos_numerical).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh numerics          write them
///   Cosmos/Rust/tools/emit_vehicle_golden.sh numerics --check  compare them
///
/// cholesky, lu, symmetric_eigen  matrix or problem, quantity, row, column,
///                                value; the given matrices are quantities too
/// brent            function, interval, tolerance, root, calls of the function
/// newton           a row for each unknown: start, scales, solution, counts
/// failure          problem, kind of error, then its fields one by one
/// interpolation    data set, x, then the tables of one variable and their
///                  slopes there
/// bilinear         x, y, value
/// gauss_legendre   n, index, node, weight
/// integral         integrand, limits, number of nodes, value
///
/// The cases are listed in documents/derivations/NumericalFoundations.md,
/// section 10. No count in these tables depends on the last digits of a library
/// function: with errors of up to two units in the last place on every cos,
/// sin, exp, log, tanh and atan, 300 times over, all of them stayed the same.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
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

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace Numerical::Interpolation;
using namespace Numerical::LinearAlgebra;
using namespace Numerical::Quadrature;
using namespace Numerical::RootFinding;

namespace
{

using Vector = std::vector<double>;
using Matrix = DenseMatrix<double>;

void print_header(const char* const source, const char* const columns)
{
  std::printf("# source: Cosmos/Source/Numerical/%s\n%s\n", source, columns);
}

//------------------------------------------------------------------------------
// Matrices
//------------------------------------------------------------------------------

void matrix_header(const char* const source)
{
  print_header(source, "problem\tquantity\trow\tcolumn\tvalue");
}

void print_entry(
  const char* const problem,
  const char* const quantity,
  const std::size_t row,
  const std::size_t column,
  const double value)
{
  std::printf(
    "%s\t%s\t%zu\t%zu\t%.17g\n",
    problem,
    quantity,
    row,
    column,
    value);
}

/// Entries that are zero are not listed.
void print_matrix(
  const char* const problem,
  const char* const quantity,
  const Matrix& matrix)
{
  for (std::size_t i {0}; i < matrix.rows(); ++i)
  {
    for (std::size_t j {0}; j < matrix.columns(); ++j)
    {
      if (matrix.get(i, j) != 0.0)
      {
        print_entry(problem, quantity, i, j, matrix.get(i, j));
      }
    }
  }
}

void print_vector(
  const char* const problem,
  const char* const quantity,
  const Vector& vector)
{
  for (std::size_t i {0}; i < vector.size(); ++i)
  {
    print_entry(problem, quantity, i, 0, vector[i]);
  }
}

struct VibrationProblem
{
  Matrix stiffness;
  Matrix mass;
};

/// A free-free bar of equal two-node elements. Length, axial stiffness and
/// mass are 1.
VibrationProblem free_bar(
  const std::size_t elements,
  const bool has_consistent_mass)
{
  const double h {1.0 / static_cast<double>(elements)};
  VibrationProblem bar {
    Matrix::zeros(elements + 1, elements + 1),
    Matrix::zeros(elements + 1, elements + 1)};
  for (std::size_t first {0}; first < elements; ++first)
  {
    for (std::size_t i {0}; i < 2; ++i)
    {
      for (std::size_t j {0}; j < 2; ++j)
      {
        const bool same {i == j};
        const double consistent {same ? h / 3.0 : h / 6.0};
        const double lumped {same ? h / 2.0 : 0.0};
        bar.stiffness.add_to(
          first + i,
          first + j,
          (same ? 1.0 : -1.0) / h);
        bar.mass.add_to(
          first + i,
          first + j,
          has_consistent_mass ? consistent : lumped);
      }
    }
  }
  return bar;
}

/// A free-free beam with the coordinates (v, v') at each node. Length, bending
/// stiffness and mass are 1.
VibrationProblem free_beam(const std::size_t elements)
{
  const double h {1.0 / static_cast<double>(elements)};
  const double h_2 {h * h};
  const double stiffness[4][4] {
    {12.0, 6.0 * h, -12.0, 6.0 * h},
    {6.0 * h, 4.0 * h_2, -6.0 * h, 2.0 * h_2},
    {-12.0, -6.0 * h, 12.0, -6.0 * h},
    {6.0 * h, 2.0 * h_2, -6.0 * h, 4.0 * h_2}};
  const double mass[4][4] {
    {156.0, 22.0 * h, 54.0, -13.0 * h},
    {22.0 * h, 4.0 * h_2, 13.0 * h, -3.0 * h_2},
    {54.0, 13.0 * h, 156.0, -22.0 * h},
    {-13.0 * h, -3.0 * h_2, -22.0 * h, 4.0 * h_2}};
  const std::size_t size {2 * (elements + 1)};
  VibrationProblem beam {Matrix::zeros(size, size), Matrix::zeros(size, size)};
  for (std::size_t element {0}; element < elements; ++element)
  {
    for (std::size_t i {0}; i < 4; ++i)
    {
      for (std::size_t j {0}; j < 4; ++j)
      {
        beam.stiffness.add_to(
          2 * element + i,
          2 * element + j,
          stiffness[i][j] / (h * h_2));
        beam.mass.add_to(
          2 * element + i,
          2 * element + j,
          mass[i][j] * h / 420.0);
      }
    }
  }
  return beam;
}

/// The matrix with 2 on the diagonal and -1 between neighbours in a chain.
/// \param positions Where in the chain each coordinate sits.
Matrix chain(const std::vector<int>& positions)
{
  Matrix result {Matrix::zeros(positions.size(), positions.size())};
  for (std::size_t i {0}; i < positions.size(); ++i)
  {
    for (std::size_t j {0}; j < positions.size(); ++j)
    {
      const int distance {std::abs(positions[i] - positions[j])};
      if (distance <= 1)
      {
        result.set(i, j, distance == 0 ? 2.0 : -1.0);
      }
    }
  }
  return result;
}

const Matrix three_by_three {
  Matrix::from_rows({{4.0, -2.0, 1.0}, {-2.0, 4.0, -2.0}, {1.0, -2.0, 4.0}})};

/// The right-hand side (1, 2, ...).
Vector counting(const std::size_t size)
{
  Vector result {};
  for (std::size_t i {0}; i < size; ++i)
  {
    result.push_back(static_cast<double>(i + 1));
  }
  return result;
}

template <int N>
void emit_cholesky_of(const char* const name, const Matrix& matrix)
{
  double a[N][N] {};
  double b[N] {};
  for (int i {0}; i < N; ++i)
  {
    b[i] = i + 1.0;
    for (int j {0}; j < N; ++j)
    {
      a[i][j] = matrix.get(
        static_cast<std::size_t>(i),
        static_cast<std::size_t>(j));
    }
  }
  const auto factorization = CholeskyFactorization<double, N>::factorize(a);
  double solution[N] {};
  factorization.solve(b, solution);
  double transformed[N] {};
  factorization.transform(b, transformed);

  Matrix lower {Matrix::zeros(N, N)};
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j <= i; ++j)
    {
      lower.set(
        static_cast<std::size_t>(i),
        static_cast<std::size_t>(j),
        factorization.lower[i][j]);
    }
  }
  print_matrix(name, "a", matrix);
  print_matrix(name, "lower", lower);
  print_vector(name, "solution", Vector(solution, solution + N));
  print_vector(name, "transformed", Vector(transformed, transformed + N));
  print_entry(name, "log_determinant", 0, 0, factorization.log_determinant());
}

void emit_cholesky()
{
  matrix_header("LinearAlgebra/CholeskyFactorization.h");
  emit_cholesky_of<3>("three_by_three", three_by_three);
  emit_cholesky_of<4>("beam_element_mass", free_beam(1).mass);
}

void emit_lu()
{
  Matrix hilbert {Matrix::zeros(6, 6)};
  for (std::size_t i {0}; i < 6; ++i)
  {
    for (std::size_t j {0}; j < 6; ++j)
    {
      hilbert.set(i, j, 1.0 / static_cast<double>(i + j + 1));
    }
  }
  const std::vector<std::pair<const char*, Matrix>> matrices {
    {"three_by_three", three_by_three},
    {"beam_element_mass", free_beam(1).mass},
    {"zero_first", Matrix::from_rows({{0.0, 1.0}, {1.0, 1.0}})},
    // Three candidates of one size for the first pivot, two for the second.
    {"ties",
      Matrix::from_rows({{2.0, 1.0, 1.0}, {-2.0, 1.0, 0.0}, {2.0, -1.0, 4.0}})},
    {"hilbert", hilbert}};

  matrix_header("LinearAlgebra/LuFactorization.h");
  for (const auto& [name, matrix] : matrices)
  {
    const auto factorization = LuFactorization<double>::factorize(matrix);
    print_matrix(name, "a", matrix);
    print_matrix(name, "lower", factorization.lower());
    print_matrix(name, "upper", factorization.upper());
    for (std::size_t i {0}; i < factorization.size(); ++i)
    {
      print_entry(
        name,
        "permutation",
        i,
        0,
        static_cast<double>(factorization.permutation()[i]));
    }
    print_vector(
      name,
      "solution",
      factorization.solve(counting(factorization.size())));
    print_entry(name, "determinant", 0, 0, factorization.determinant());
  }
}

void print_modes(
  const char* const problem,
  const SymmetricEigenDecomposition<double>& modes)
{
  print_vector(problem, "value", modes.values);
  print_matrix(problem, "vector", modes.vectors);
  print_entry(problem, "sweeps", 0, 0, modes.sweeps);
}

void emit_symmetric_eigen()
{
  matrix_header("LinearAlgebra/SymmetricEigen.h");
  const std::vector<std::pair<const char*, Matrix>> matrices {
    {"chain", chain({1, 2, 3, 4, 5, 6, 7})},
    // Every second mode has a node at the first coordinate.
    {"chain_from_the_middle", chain({5, 1, 2, 3, 4, 6, 7, 8, 9})},
    // Wie, 2nd ed., printed p. 358, in kg m^2.
    {"inertia",
      Matrix::from_rows({
        {1500.0, 0.0, -1000.0}, {0.0, 2700.0, 0.0}, {-1000.0, 0.0, 3000.0}})},
    // The values 1, 1, 4.
    {"repeated",
      Matrix::from_rows({{2.0, 1.0, 1.0}, {1.0, 2.0, 1.0}, {1.0, 1.0, 2.0}})}};
  for (const auto& [name, matrix] : matrices)
  {
    print_matrix(name, "stiffness", matrix);
    print_modes(name, symmetric_eigen_decomposition(matrix));
  }
  const std::vector<std::pair<const char*, VibrationProblem>> problems {
    {"free_bar", free_bar(5, true)},
    {"free_bar_with_lumped_mass", free_bar(5, false)},
    {"free_beam_of_one_element", free_beam(1)},
    {"free_beam", free_beam(8)}};
  for (const auto& [name, problem] : problems)
  {
    print_matrix(name, "stiffness", problem.stiffness);
    print_matrix(name, "mass", problem.mass);
    print_modes(
      name,
      generalized_symmetric_eigen_decomposition(
        problem.stiffness,
        problem.mass));
  }
}

//------------------------------------------------------------------------------
// Roots
//------------------------------------------------------------------------------

double ninth_power(const double x)
{
  const double cube {x * x * x};
  return cube * cube * cube;
}

/// Find the root and print its row.
void print_root(
  const char* const name,
  const std::function<double(double)>& f,
  const double lower,
  const double upper,
  const double tolerance)
{
  int evaluations {0};
  const auto counted = [&f, &evaluations](const double x)
  {
    ++evaluations;
    return f(x);
  };
  const double root {brent_root(counted, lower, upper, tolerance, 500)};
  std::printf(
    "%s\t%.17g\t%.17g\t%.17g\t%.17g\t%d\n",
    name,
    lower,
    upper,
    tolerance,
    root,
    evaluations);
}

void emit_brent()
{
  struct Case
  {
    const char* name;
    std::function<double(double)> f;
    double lower;
    double upper;
  };
  const std::vector<Case> cases {
    {"cube_root", [](const double x) { return x * x * x - 2.0; }, 0.0, 2.0},
    {"cosine", [](const double x) { return std::cos(x); }, 0.0, 3.0},
    {"exponential",
      [](const double x) { return std::exp(x - 1.0) - 1.0; },
      -4.0,
      1.5},
    {"cubic",
      [](const double x) { return (x + 3.0) * (x - 1.0) * (x - 1.0); },
      -4.0,
      4.0 / 3.0},
    {"ninth_power", ninth_power, -1.0, 4.0},
    {"sigmoid",
      [](const double x) { return std::tanh(1.0e6 * (x - 0.3)) + 0.9; },
      -1.0,
      4.0},
    {"flat",
      [](const double x)
      {
        return x == 0.0 ? 0.0 : x * std::exp(-1.0 / (x * x));
      },
      -1.0,
      4.0}};

  print_header(
    "RootFinding/BracketedRoot.h",
    "function\tlower\tupper\ttolerance\troot\tevaluations");
  // A tolerance of zero asks for all the digits. That needs a root which is not
  // 0, and at the root 1 the last digits of exp would decide on the count.
  for (const double tolerance : {1.0e-8, 0.0})
  {
    for (const Case& each : cases)
    {
      const std::string name {each.name};
      if (tolerance == 0.0 &&
        (name == "ninth_power" || name == "flat" || name == "exponential"))
      {
        continue;
      }
      print_root(each.name, each.f, each.lower, each.upper, tolerance);
    }
  }
  // Found by a random search: the number of evaluations of one of the three
  // changes with every detail of the choice between a step along the inverse
  // parabola and one to the middle.
  const PiecewiseLinear<double> uneven_table {
    {0.0, 6.0, 9.0, 15.0, 21.0},
    {-0.1, -60.0, 0.008, 3.0, 0.03}};
  print_root(
    "uneven_table",
    [&uneven_table](const double x) { return uneven_table.value(x); },
    0.0,
    21.0,
    1.0e-8);
  const PiecewiseLinear<double> coarse_table {
    {-3.0, -2.0, 1.0, 8.0},
    {-1000.0, -4.0, 1.0, 1000.0}};
  print_root(
    "coarse_table",
    [&coarse_table](const double x) { return coarse_table.value(x); },
    -3.0,
    8.0,
    0.5);
  const PiecewiseLinear<double> flat_table {
    {-5.0, 4.0, 7.0, 14.0, 15.0},
    {-4.0, -2.0, 0.001, 0.001, 4.0}};
  print_root(
    "flat_table",
    [&flat_table](const double x) { return flat_table.value(x); },
    -5.0,
    15.0,
    0.5);
}

struct System
{
  const char* name;
  std::function<Vector(const Vector&)> balance;
  Vector start;
  NewtonScales<double> scales;
};

/// Hydrogen as a perfect gas takes up heat in a pipe of constant area. The
/// unknowns are p in Pa, T in K and v in m/s at the outlet; the balances are
/// those of mass, momentum and energy (Humble, printed p. 124, with the sign of
/// the inlet's kinetic energy corrected).
System heated_duct()
{
  const double gamma {1.4};
  // J/(kg K): the molar gas constant of CODATA over 2.016 g/mol.
  const double gas_constant {8.314462618 / 2.016e-3};
  const double heat_capacity {gamma * gas_constant / (gamma - 1.0)};
  const double p_1 {300.0e3};
  const double t_1 {500.0};
  const double v_1 {0.2 * std::sqrt(gamma * gas_constant * t_1)};
  const double heat {1.5e7};
  const double mass_flux {p_1 * v_1 / (gas_constant * t_1)};
  return System {
    "heated_duct",
    [=](const Vector& x)
    {
      const double p_2 {x[0]};
      const double t_2 {x[1]};
      const double v_2 {x[2]};
      return Vector {
        p_2 * v_2 / (gas_constant * t_2) - mass_flux,
        p_2 - p_1 - mass_flux * (v_1 - v_2),
        heat_capacity * (t_2 - t_1) + 0.5 * (v_2 * v_2 - v_1 * v_1) - heat};
    },
    {p_1, t_1, v_1},
    {{p_1, t_1, v_1}, {mass_flux, p_1, heat}}};
}

/// One equation with the scales 1.
System equation(
  const char* const name,
  const std::function<double(double)>& f,
  const double start)
{
  return System {
    name,
    [f](const Vector& x)
    {
      return Vector {f(x[0])};
    },
    {start},
    {{1.0}, {1.0}}};
}

/// It levels off like the arctangent, and the undamped method takes x to -x^3.
/// Division and root are rounded correctly, so the difference quotients far out
/// are the same on every machine.
double saturating(const double x)
{
  return x / std::sqrt(1.0 + x * x);
}

void emit_newton()
{
  const auto arctangent = [](const double x) { return std::atan(x); };
  const std::vector<System> systems {
    equation("square_root", [](const double x) { return x * x - 2.0; }, 1.0),
    equation("arctangent", arctangent, 1.5),
    equation("arctangent", arctangent, 10.0),
    equation("saturating", saturating, 10.0),
    equation("saturating", saturating, -1.0e3),
    equation("cube_root", [](const double x) { return x * x * x - 1.0; }, 0.1),
    equation("logarithm", [](const double x) { return std::log(x); }, 10.0),
    equation("cosine", [](const double x) { return std::cos(x) - x; }, 0.0),
    heated_duct()};

  print_header(
    "RootFinding/NewtonSystem.h",
    "case\tproblem\tstart\tunknown_scale\tresidual_scale\tsolution\t"
    "iterations\tevaluations");
  for (std::size_t i {0}; i < systems.size(); ++i)
  {
    const System& system {systems[i]};
    const auto solution = solve_system(
      system.balance,
      system.start,
      system.scales,
      NewtonSettings<double>::to_working_precision(60));
    for (std::size_t j {0}; j < system.start.size(); ++j)
    {
      std::printf(
        "%zu\t%s\t%.17g\t%.17g\t%.17g\t%.17g\t%d\t%d\n",
        i,
        system.name,
        system.start[j],
        system.scales.unknowns()[j],
        system.scales.residuals()[j],
        solution.unknowns[j],
        solution.iterations,
        solution.evaluations);
    }
  }
}

//------------------------------------------------------------------------------
// Failures: both languages refuse the same input for the same reason.
//------------------------------------------------------------------------------

void print_field(
  const char* const problem,
  const char* const error,
  const char* const field,
  const double value)
{
  std::printf("%s\t%s\t%s\t%.17g\n", problem, error, field, value);
}

void linear_algebra_failures()
{
  // One name for each class of the C++ and each variant of the Rust.
  try
  {
    LuFactorization<double>::factorize(
      Matrix::from_rows({{1.0, 2.0}, {2.0, 4.0}}));
  }
  catch (const SingularMatrix& error)
  {
    print_field(
      "dependent_rows",
      "singular",
      "pivot_index",
      static_cast<double>(error.pivot_index()));
  }
  const double indefinite[2][2] {{1.0, 2.0}, {2.0, 1.0}};
  const auto factorization =
    CholeskyFactorization<double, 2>::factorize(indefinite);
  if (!factorization.is_positive_definite())
  {
    const auto& pivot = factorization.failure;
    print_field(
      "indefinite_matrix",
      "not_positive_definite",
      "pivot_index",
      pivot.pivot_index);
    print_field(
      "indefinite_matrix",
      "not_positive_definite",
      "pivot_value",
      pivot.pivot_value);
  }
  try
  {
    generalized_symmetric_eigen_decomposition(
      Matrix::identity(3),
      Matrix::from_rows({{1.0, 0.0, 0.0}, {0.0, 1.0, 2.0}, {0.0, 2.0, 1.0}}));
  }
  catch (const MassNotPositiveDefinite<double>& error)
  {
    print_field(
      "indefinite_mass",
      "mass_not_positive_definite",
      "pivot_index",
      error.pivot().pivot_index);
    print_field(
      "indefinite_mass",
      "mass_not_positive_definite",
      "pivot_value",
      error.pivot().pivot_value);
  }
}

void bracketed_root_failures()
{
  using Error = BracketedRootError<double>;
  try
  {
    brent_root(
      [](const double x) { return x * x + 1.0; },
      -1.0,
      2.0,
      1.0e-8,
      100);
  }
  catch (const Error::NotBracketed& error)
  {
    const char* const problem {"no_change_of_sign"};
    print_field(
      problem,
      "not_bracketed",
      "value_at_lower",
      error.value_at_lower);
    print_field(
      problem,
      "not_bracketed",
      "value_at_upper",
      error.value_at_upper);
  }
  try
  {
    // Not defined between 1 and 2.
    brent_root(
      [](const double x)
      {
        return std::sqrt((x - 1.0) * (x - 2.0)) * (x < 1.0 ? -1.0 : 1.0);
      },
      0.0,
      4.0,
      1.0e-8,
      100);
  }
  catch (const Error::NotANumber& error)
  {
    print_field("a_gap", "not_a_number", "abscissa", error.abscissa);
  }
  try
  {
    brent_root(ninth_power, -1.0, 4.0, 1.0e-8, 5);
  }
  catch (const Error::DidNotConverge& error)
  {
    print_field("five_steps", "did_not_converge", "estimate", error.estimate);
  }
}

void print_estimate(
  const char* const problem,
  const char* const error,
  const NewtonSolution<double>& estimate)
{
  print_field(problem, error, "estimate", estimate.unknowns[0]);
  print_field(problem, error, "iterations", estimate.iterations);
  print_field(problem, error, "evaluations", estimate.evaluations);
}

void newton_failures()
{
  using Error = NewtonError<double>;
  const auto working_precision =
    NewtonSettings<double>::to_working_precision(60);
  const NewtonScales<double> one_scale {{1.0}, {1.0}};
  const NewtonScales<double> two_scales {{1.0, 1.0}, {1.0, 1.0}};
  const auto logarithm_of_second = [](const Vector& x)
  {
    return Vector {x[0], std::log(x[1])};
  };
  const std::vector<std::pair<const char*, Vector>> bad_starts {
    {"start_is_not_a_number",
      {1.0, std::numeric_limits<double>::quiet_NaN()}},
    {"start_outside_the_domain", {1.0, -1.0}}};
  for (const auto& [name, start] : bad_starts)
  {
    try
    {
      solve_system(logarithm_of_second, start, two_scales, working_precision);
    }
    catch (const Error::NotFiniteAtStart& error)
    {
      print_field(
        name,
        "not_finite_at_start",
        "index",
        static_cast<double>(error.index));
    }
  }
  try
  {
    // The second derivative of the second residual does not exist.
    solve_system_with_jacobian(
      logarithm_of_second,
      [](const Vector&)
      {
        return Matrix::from_rows({
          {1.0, 0.0}, {0.0, std::numeric_limits<double>::infinity()}});
      },
      Vector {1.0, 2.0},
      two_scales,
      working_precision);
  }
  catch (const Error::JacobianNotFinite& error)
  {
    const char* const problem {"infinite_derivative"};
    print_field(
      problem,
      "jacobian_not_finite",
      "residual",
      static_cast<double>(error.residual));
    print_field(
      problem,
      "jacobian_not_finite",
      "unknown",
      static_cast<double>(error.unknown));
    print_estimate(problem, "jacobian_not_finite", error.estimate);
  }
  try
  {
    // The second equation is twice the first, but for its constant.
    solve_system(
      [](const Vector& x)
      {
        return Vector {x[0] + x[1] - 1.0, 2.0 * x[0] + 2.0 * x[1] - 3.0};
      },
      Vector {0.0, 0.0},
      two_scales,
      working_precision);
  }
  catch (const Error::SingularJacobian& error)
  {
    const char* const problem {"contradicting_equations"};
    print_field(
      problem,
      "singular_jacobian",
      "unknown",
      static_cast<double>(error.unknown));
    print_estimate(problem, "singular_jacobian", error.estimate);
  }
  try
  {
    solve_system(
      [](const Vector& x) { return Vector {x[0] * x[0] + 1.0}; },
      Vector {3.0},
      one_scale,
      working_precision);
  }
  catch (const Error::NoDescent& error)
  {
    print_estimate("parabola_without_a_root", "no_descent", error.estimate);
  }
  try
  {
    solve_system(
      [](const Vector& x) { return Vector {std::abs(x[0]) + 1.0}; },
      Vector {3.0},
      one_scale,
      working_precision);
  }
  catch (const Error::NoDescent& error)
  {
    print_estimate("kink_without_a_root", "no_descent", error.estimate);
  }
  try
  {
    solve_system(
      [](const Vector& x) { return Vector {saturating(x[0])}; },
      Vector {10.0},
      one_scale,
      NewtonSettings<double>::to_working_precision(2));
  }
  catch (const Error::DidNotConverge& error)
  {
    print_estimate("two_iterations", "did_not_converge", error.estimate);
  }
}

void emit_failure()
{
  print_header("LinearAlgebra, RootFinding", "problem\terror\tfield\tvalue");
  linear_algebra_failures();
  bracketed_root_failures();
  newton_failures();
}

//------------------------------------------------------------------------------
// Tables and integrals
//------------------------------------------------------------------------------

void emit_interpolation_of(
  const char* const name,
  const Vector& knots,
  const Vector& values)
{
  const PiecewiseLinear<double> linear {knots, values};
  const MonotoneCubic<double> cubic {knots, values};
  const auto fixed = FixedTable<double, 8>::from_knots(knots, values);

  // The knots, then a grid that begins and ends beyond them.
  Vector points {-1.0e300, 1.0e300};
  points.insert(points.end(), knots.begin(), knots.end());
  for (int i {0}; i <= 110; ++i)
  {
    points.push_back(-1.0 + 0.1 * i);
  }
  for (const double x : points)
  {
    std::printf(
      "%s\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\n",
      name,
      x,
      linear.value(x),
      linear.derivative(x),
      fixed.value(x),
      cubic.value(x),
      cubic.derivative(x));
  }
}

void emit_interpolation()
{
  print_header(
    "Interpolation",
    "data\tx\tlinear\tlinear_slope\tfixed\tcubic\tcubic_slope");
  // Slopes that differ by a factor of 8000: the limiter acts, and both end
  // slopes are zero.
  emit_interpolation_of(
    "steps",
    {0.0, 1.0, 1.1, 3.0, 3.5, 9.0},
    {0.0, 0.1, 5.1, 5.2, 80.0, 80.1});
  // Neither happens here. The curve falls after the third knot.
  emit_interpolation_of(
    "gentle",
    {-0.5, 1.0, 2.5, 4.5, 8.0},
    {1.0, 2.0, 2.5, 1.5, -3.0});
}

void emit_bilinear()
{
  const Vector first {0.1, 0.4, 0.9};
  const Vector second {-0.7, 0.2, 1.0};
  Matrix values {Matrix::zeros(first.size(), second.size())};
  for (std::size_t i {0}; i < first.size(); ++i)
  {
    for (std::size_t j {0}; j < second.size(); ++j)
    {
      values.set(
        i,
        j,
        std::sin(3.0 * first[i]) + second[j] * second[j] * second[j]);
    }
  }
  const BilinearTable<double> table {first, second, values};

  // The nine nodes come first: there the table gives the values themselves.
  std::vector<std::pair<double, double>> points {};
  for (const double x : first)
  {
    for (const double y : second)
    {
      points.push_back({x, y});
    }
  }
  for (int i {0}; i <= 10; ++i)
  {
    for (int j {0}; j <= 10; ++j)
    {
      points.push_back({0.1 * i, -0.9 + 0.2 * j});
    }
  }
  print_header("Interpolation/BilinearTable.h", "x\ty\tvalue");
  for (const auto& [x, y] : points)
  {
    std::printf("%.17g\t%.17g\t%.17g\n", x, y, table.value(x, y));
  }
}

void emit_gauss_legendre()
{
  print_header("Quadrature/GaussLegendre.h", "n\tindex\tnode\tweight");
  for (const std::size_t n : {1, 2, 3, 5, 16, 33, 64})
  {
    const GaussLegendreRule<double> rule {n};
    for (std::size_t k {0}; k < n; ++k)
    {
      std::printf(
        "%zu\t%zu\t%.17g\t%.17g\n",
        n,
        k,
        rule.nodes()[k],
        rule.weights()[k]);
    }
  }
}

void emit_integral()
{
  struct Case
  {
    const char* integrand;
    std::function<double(double)> f;
    double lower;
    double upper;
    std::size_t count;
  };
  const std::vector<Case> cases {
    // Exact with two nodes, and not with one.
    {"cubic", [](const double x) { return x * x * x - x; }, -1.0, 3.0, 2},
    {"cubic", [](const double x) { return x * x * x - x; }, -1.0, 3.0, 1},
    {"reciprocal", [](const double x) { return 1.0 / x; }, 1.0, 2.0, 5},
    // The limits exchanged.
    {"exponential", [](const double x) { return std::exp(x); }, 1.0, -2.0, 9}};
  print_header(
    "Quadrature/GaussLegendre.h",
    "integrand\tlower\tupper\tcount\tvalue");
  for (const Case& each : cases)
  {
    std::printf(
      "%s\t%.17g\t%.17g\t%zu\t%.17g\n",
      each.integrand,
      each.lower,
      each.upper,
      each.count,
      integrate(each.f, each.lower, each.upper, each.count));
  }
}

const std::vector<std::pair<std::string, std::function<void()>>> tables {
  {"cholesky", emit_cholesky},
  {"lu", emit_lu},
  {"symmetric_eigen", emit_symmetric_eigen},
  {"brent", emit_brent},
  {"newton", emit_newton},
  {"failure", emit_failure},
  {"interpolation", emit_interpolation},
  {"bilinear", emit_bilinear},
  {"gauss_legendre", emit_gauss_legendre},
  {"integral", emit_integral}};

} // namespace

int main(int argument_count, char** arguments)
{
  const std::string name {argument_count == 2 ? arguments[1] : ""};
  for (const auto& [table, emit] : tables)
  {
    if (name == "list")
    {
      std::printf("%s\n", table.c_str());
    }
    else if (name == table)
    {
      emit();
      return 0;
    }
  }
  if (name != "list")
  {
    std::fprintf(stderr, "usage: %s list | <table>\n", arguments[0]);
    return 1;
  }
  return 0;
}
