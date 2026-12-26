#include "Dynamics/PropellantSlosh/LateralSlosh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <math.h>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace Dynamics::PropellantSlosh;

namespace GoogleUnitTests
{
namespace Dynamics
{

static_assert(std::is_trivially_copyable_v<LateralSlosh<double, 2>>);
static_assert(std::is_trivially_copyable_v<LiquidState<double>>);
static_assert(std::is_trivially_copyable_v<TankGeometry<double>>);

namespace
{

constexpr double pi {std::numbers::pi};
constexpr double nan {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};
constexpr double standard_gravity {9.80665};

/// Radius of a 9 m tank, m.
constexpr double tank_radius {4.5};

/// Saturated liquid oxygen at 101325 Pa, kg/m^3, m^2/s and N/m: CoolProp 8.1.0,
/// PropsSI for D, V and I with P = 101325, Q = 0.
constexpr double oxygen_density {1141.172};
constexpr double oxygen_viscosity {1.7059e-7};
constexpr double oxygen_tension {1.31457e-2};

/// Unit density, no viscosity, no surface tension.
LiquidState<double> plain_liquid(const double volume)
{
  return LiquidState<double> {1.0, 0.0, 0.0, volume};
}

template <int Modes>
LateralSlosh<double, Modes> evaluate_at_level(
  const TankGeometry<double>& tank,
  const double level)
{
  return LateralSlosh<double, Modes>::evaluate(
    tank, plain_liquid(tank.volume_below(level)));
}

//------------------------------------------------------------------------------
// The liquid without the module: potential flow by the Ritz method
//------------------------------------------------------------------------------

/// Nodes and weights of Gauss and Legendre on [0, 1].
std::vector<std::pair<double, double>> gauss_legendre(const int count)
{
  std::vector<std::pair<double, double>> rule;
  for (int i {0}; i < count; ++i)
  {
    double x {std::cos(pi * (i + 0.75) / (count + 0.5))};
    double slope {0.0};
    for (int iteration {0}; iteration < 50; ++iteration)
    {
      double previous {1.0};
      double value {x};
      for (int k {2}; k <= count; ++k)
      {
        const double next {
          ((2.0 * k - 1.0) * x * value - (k - 1.0) * previous) / k};
        previous = value;
        value = next;
      }
      slope = count * (x * value - previous) / (x * x - 1.0);
      x -= value / slope;
    }
    rule.emplace_back(
      0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope));
  }
  return rule;
}

/// A quadrature point on the closed boundary of the liquid. `normal_r` and
/// `normal_x` are the outward normal times the element of the meridian curve.
struct BoundaryPoint
{
  double r;
  double x;
  double normal_r;
  double normal_x;
  bool on_free_surface;
};

/// The boundary in one sweep: from the axis over the bottom and up the wall to
/// the rim of the free surface, and back to the axis. The liquid is on the
/// left, so the outward normal is (dx, -dr). Beside an inverted dome the sweep
/// starts and ends where the surface meets the dome.
std::vector<BoundaryPoint> boundary_of_liquid(
  const TankGeometry<double>& tank,
  const double level)
{
  std::vector<BoundaryPoint> points;
  const auto rule = gauss_legendre(48);
  // curve(t) gives r, x, dr/dt and dx/dt for t from 0 to 1.
  const auto add = [&](const auto& curve, const bool on_free_surface)
  {
    for (const auto& [t, weight] : rule)
    {
      const std::array<double, 4> c {curve(t)};
      points.push_back(
        {c[0], c[1], weight * c[3], -weight * c[2], on_free_surface});
    }
  };
  const double radius {tank.radius};
  const double dome {tank.lower_dome_height};
  const double base {std::max(dome, 0.0)};
  const double top {base + tank.barrel_length};
  double inner {0.0};
  double rim {radius};
  if (dome > 0.0)
  {
    const double end {
      level < dome ? std::acos(1.0 - level / dome) : 0.5 * pi};
    rim = radius * std::sin(end);
    add(
      [=](const double t) -> std::array<double, 4>
      {
        const double s {std::sin(end * t)};
        const double c {std::cos(end * t)};
        return {
          radius * s, dome * (1.0 - c), end * radius * c, end * dome * s};
      },
      false);
  }
  else
  {
    const double start {level < -dome ? std::acos(-level / dome) : 0.0};
    const double turn {0.5 * pi - start};
    inner = radius * std::sin(start);
    add(
      [=](const double t) -> std::array<double, 4>
      {
        const double s {std::sin(start + turn * t)};
        const double c {std::cos(start + turn * t)};
        return {
          radius * s, -dome * c, turn * radius * c, turn * dome * s};
      },
      false);
  }
  if (level > base)
  {
    const double length {std::min(level, top) - base};
    add(
      [=](const double t) -> std::array<double, 4>
      {
        return {radius, base + length * t, 0.0, length};
      },
      false);
  }
  if (level > top)
  {
    const double height {tank.upper_dome_height};
    const double end {std::asin((level - top) / height)};
    rim = radius * std::cos(end);
    add(
      [=](const double t) -> std::array<double, 4>
      {
        const double s {std::sin(end * t)};
        const double c {std::cos(end * t)};
        return {
          radius * c, top + height * s, -end * radius * s, end * height * c};
      },
      false);
  }
  add(
    [=](const double t) -> std::array<double, 4>
    {
      return {rim + (inner - rim) * t, level, inner - rim, 0.0};
    },
    true);
  return points;
}

/// Volume and first moment by the divergence theorem: the flux of y e_y and of
/// x y e_y through the boundary.
std::pair<double, double> volume_and_moment(
  const std::vector<BoundaryPoint>& boundary)
{
  double volume {0.0};
  double moment {0.0};
  for (const BoundaryPoint& p : boundary)
  {
    volume += pi * p.r * p.r * p.normal_r;
    moment += pi * p.x * p.r * p.r * p.normal_r;
  }
  return {volume, moment};
}

struct Load
{
  double force;
  double moment;
};

/// Liquid of unit density in a tank of revolution. A potential that varies as
/// cos(theta) is a sum of the solid harmonics rho^l P_l^1(cos) cos(theta),
/// which satisfy Laplace's equation, so every integral is taken over the
/// boundary. No Bessel function, no root of J1' and no formula of the module is
/// used.
///
/// The first mode converges to round-off in a cylinder. In domes 20 harmonics
/// give lambda to 1e-4 or better, checked with spectral elements (NumPy 2.5.5,
/// SciPy 1.18.1).
class PotentialFlow
{
  public:

    struct Mode
    {
      double lambda;
      double mass;
      double station;
    };

    PotentialFlow(
      const TankGeometry<double>& tank,
      const double level,
      const int order):
      n_ {order},
      stiffness_(order * order, 0.0),
      surface_(order * order, 0.0),
      closed_(order, 0.0),
      sideways_(order, 0.0),
      surface_lever_(order, 0.0)
    {
      const auto boundary = boundary_of_liquid(tank, level);
      std::tie(volume, moment) = volume_and_moment(boundary);
      const double centre {moment / volume};
      double scale {0.0};
      for (const BoundaryPoint& p : boundary)
      {
        scale = std::max(scale, std::hypot(p.r, p.x - centre));
      }
      for (const BoundaryPoint& p : boundary)
      {
        const auto [value, slope_r, slope_x] =
          harmonics(p.r / scale, (p.x - centre) / scale);
        for (int i {0}; i < n_; ++i)
        {
          for (int j {0}; j < n_; ++j)
          {
            stiffness_[i * n_ + j] += pi * p.r / scale * value[i]
              * (p.normal_r * slope_r[j] + p.normal_x * slope_x[j]);
            if (p.on_free_surface)
            {
              surface_[i * n_ + j] +=
                pi * p.r * p.normal_x * value[i] * value[j];
            }
          }
          closed_[i] +=
            pi * p.r * value[i] * (p.x * p.normal_r - p.r * p.normal_x);
          sideways_[i] += pi * p.r * value[i] * p.normal_r;
          if (p.on_free_surface)
          {
            surface_lever_[i] += pi * p.r * p.r * p.normal_x * value[i];
          }
        }
        if (p.on_free_surface)
        {
          surface_moment += pi * p.r * p.r * p.r * p.normal_x;
        }
      }
      const std::vector<double> rotation {solve(stiffness_, closed_)};
      inertia = dot(closed_, rotation);
      find_modes(rotation);
    }

    /// Force along y and moment about z on the tank, at the lowest point, for
    /// y_b = cos(omega t) or psi = cos(omega t), from the integral of the
    /// pressure -rho (dPhi/dt - a psi y) over the wall.
    Load response(
      const double axial_acceleration,
      const double frequency_squared,
      const bool turning) const
    {
      std::vector<double> matrix(stiffness_);
      for (int i {0}; i < n_ * n_; ++i)
      {
        matrix[i] -= frequency_squared / axial_acceleration * surface_[i];
      }
      std::vector<double> wall(closed_);
      for (int i {0}; i < n_; ++i)
      {
        wall[i] += surface_lever_[i];
      }
      const std::vector<double> potential {
        solve(matrix, turning ? wall : sideways_)};
      Load load {
        frequency_squared * dot(sideways_, potential),
        frequency_squared * dot(wall, potential)};
      if (turning)
      {
        load.force += axial_acceleration * volume;
        load.moment += axial_acceleration * (moment + surface_moment);
      }
      return load;
    }

    double volume {0.0};
    double moment {0.0};
    /// Transverse inertia of the liquid in the closed tank, about the origin.
    double inertia {0.0};
    /// Integral of y^2 over the free surface.
    double surface_moment {0.0};
    std::vector<Mode> modes;

  private:

    /// Values and slopes of rho^l P_l^1 for l = 1 ... n.
    std::array<std::vector<double>, 3> harmonics(
      const double r,
      const double x) const
    {
      std::vector<double> value(n_ + 1, 0.0);
      std::vector<double> slope_r(n_, 0.0);
      std::vector<double> slope_x(n_, 0.0);
      value[1] = r;
      const double square {r * r + x * x};
      for (int l {1}; l < n_; ++l)
      {
        value[l + 1] =
          ((2.0 * l + 1.0) * x * value[l] - (l + 1.0) * square * value[l - 1])
            / l;
      }
      for (int l {1}; l <= n_; ++l)
      {
        slope_x[l - 1] = (l + 1.0) * value[l - 1];
        slope_r[l - 1] = (l * value[l] - x * slope_x[l - 1]) / r;
      }
      value.erase(value.begin());
      return {value, slope_r, slope_x};
    }

    static double dot(
      const std::vector<double>& a,
      const std::vector<double>& b)
    {
      double sum {0.0};
      for (std::size_t i {0}; i < a.size(); ++i)
      {
        sum += a[i] * b[i];
      }
      return sum;
    }

    /// Gauss elimination with partial pivoting, rows and columns scaled by the
    /// energy of each harmonic.
    std::vector<double> solve(
      std::vector<double> matrix,
      std::vector<double> right) const
    {
      std::vector<double> scale(n_);
      for (int i {0}; i < n_; ++i)
      {
        scale[i] = 1.0 / std::sqrt(stiffness_[i * n_ + i]);
      }
      for (int i {0}; i < n_; ++i)
      {
        right[i] *= scale[i];
        for (int j {0}; j < n_; ++j)
        {
          matrix[i * n_ + j] *= scale[i] * scale[j];
        }
      }
      for (int k {0}; k < n_; ++k)
      {
        int pivot {k};
        for (int i {k + 1}; i < n_; ++i)
        {
          if (std::abs(matrix[i * n_ + k]) > std::abs(matrix[pivot * n_ + k]))
          {
            pivot = i;
          }
        }
        for (int j {0}; j < n_; ++j)
        {
          std::swap(matrix[k * n_ + j], matrix[pivot * n_ + j]);
        }
        std::swap(right[k], right[pivot]);
        for (int i {k + 1}; i < n_; ++i)
        {
          const double factor {matrix[i * n_ + k] / matrix[k * n_ + k]};
          for (int j {k}; j < n_; ++j)
          {
            matrix[i * n_ + j] -= factor * matrix[k * n_ + j];
          }
          right[i] -= factor * right[k];
        }
      }
      for (int i {n_ - 1}; i >= 0; --i)
      {
        for (int j {i + 1}; j < n_; ++j)
        {
          right[i] -= matrix[i * n_ + j] * right[j];
        }
        right[i] /= matrix[i * n_ + i];
      }
      for (int i {0}; i < n_; ++i)
      {
        right[i] *= scale[i];
      }
      return right;
    }

    /// K c = lambda M c, by a Cholesky factor of K and Jacobi rotations; then
    /// the slosh mass and its station from eqs. (20) and (17) of the note.
    void find_modes(const std::vector<double>& rotation)
    {
      std::vector<double> lower(n_ * n_, 0.0);
      for (int i {0}; i < n_; ++i)
      {
        for (int j {0}; j <= i; ++j)
        {
          double sum {
            0.5 * (stiffness_[i * n_ + j] + stiffness_[j * n_ + i])};
          for (int k {0}; k < j; ++k)
          {
            sum -= lower[i * n_ + k] * lower[j * n_ + k];
          }
          lower[i * n_ + j] =
            i == j ? std::sqrt(sum) : sum / lower[j * n_ + j];
        }
      }
      // Columns of the inverse factor, then L^-1 M L^-T.
      std::vector<double> inverse(n_ * n_, 0.0);
      for (int j {0}; j < n_; ++j)
      {
        for (int i {j}; i < n_; ++i)
        {
          double sum {i == j ? 1.0 : 0.0};
          for (int k {j}; k < i; ++k)
          {
            sum -= lower[i * n_ + k] * inverse[k * n_ + j];
          }
          inverse[i * n_ + j] = sum / lower[i * n_ + i];
        }
      }
      std::vector<double> matrix(n_ * n_, 0.0);
      for (int i {0}; i < n_; ++i)
      {
        for (int j {0}; j < n_; ++j)
        {
          for (int k {0}; k <= i; ++k)
          {
            for (int l {0}; l <= j; ++l)
            {
              matrix[i * n_ + j] += inverse[i * n_ + k] * surface_[k * n_ + l]
                * inverse[j * n_ + l];
            }
          }
        }
      }
      std::vector<double> vectors(n_ * n_, 0.0);
      for (int i {0}; i < n_; ++i)
      {
        vectors[i * n_ + i] = 1.0;
      }
      for (int sweep {0}; sweep < 60; ++sweep)
      {
        for (int p {0}; p < n_; ++p)
        {
          for (int q {p + 1}; q < n_; ++q)
          {
            const double angle {0.5 * std::atan2(
              2.0 * matrix[p * n_ + q],
              matrix[q * n_ + q] - matrix[p * n_ + p])};
            const double c {std::cos(angle)};
            const double s {std::sin(angle)};
            const auto rotate = [&](double& a, double& b)
            {
              const double old {a};
              a = c * old - s * b;
              b = s * old + c * b;
            };
            for (int k {0}; k < n_; ++k)
            {
              rotate(matrix[k * n_ + p], matrix[k * n_ + q]);
            }
            for (int k {0}; k < n_; ++k)
            {
              rotate(matrix[p * n_ + k], matrix[q * n_ + k]);
              rotate(vectors[k * n_ + p], vectors[k * n_ + q]);
            }
          }
        }
      }
      for (int mode {0}; mode < n_; ++mode)
      {
        std::vector<double> shape(n_, 0.0);
        for (int i {0}; i < n_; ++i)
        {
          for (int k {i}; k < n_; ++k)
          {
            shape[i] += inverse[k * n_ + i] * vectors[k * n_ + mode];
          }
        }
        std::vector<double> on_surface(n_, 0.0);
        for (int i {0}; i < n_; ++i)
        {
          for (int j {0}; j < n_; ++j)
          {
            on_surface[i] += surface_[i * n_ + j] * shape[j];
          }
        }
        const double lambda {1.0 / matrix[mode * n_ + mode]};
        const double lever {dot(surface_lever_, shape)};
        modes.push_back(
          {lambda,
            lambda * lever * lever / dot(shape, on_surface),
            dot(rotation, on_surface) / lever});
      }
      std::sort(
        modes.begin(),
        modes.end(),
        [](const Mode& a, const Mode& b)
        {
          return std::abs(1.0 / a.lambda) > std::abs(1.0 / b.lambda);
        });
    }

    int n_;
    std::vector<double> stiffness_;
    std::vector<double> surface_;
    std::vector<double> closed_;
    std::vector<double> sideways_;
    std::vector<double> surface_lever_;
};

/// J1'(x) = J0(x) - J1(x) / x, with the Bessel functions of the C library.
double bessel_slope(const double x)
{
  return ::j0(x) - ::j1(x) / x;
}

/// The root of J1' next to (n - 1/4) pi, n = 1, 2, ..., by Newton's method.
double bessel_root(const int n)
{
  double x {(n - 0.25) * pi};
  for (int i {0}; i < 8; ++i)
  {
    const double curvature {
      -::j1(x) - ::j0(x) / x + 2.0 * ::j1(x) / (x * x)};
    x -= bessel_slope(x) / curvature;
  }
  return x;
}

/// The load on a tank that holds nothing but point masses: two fixed to it, and
/// one on a spring for each mode. The tank pushes each with its mass times its
/// specific acceleration, `a` along the axis and the rest sideways, and is
/// pushed back. `lateral` is that of the tank at its lowest point.
template <int Modes>
Load load_of_point_masses(
  const LateralSlosh<double, Modes>& slosh,
  const double a,
  const double frequency_squared,
  const double lateral,
  const double angular)
{
  Load load {0.0, 0.0};
  const auto push = [&](
    const double mass,
    const double station,
    const double displacement,
    const double acceleration)
  {
    load.force -= mass * acceleration;
    load.moment -= mass * (station * acceleration - displacement * a);
  };
  double fixed[2];
  slosh.rigid_mass_particle_stations(fixed);
  for (const double station : fixed)
  {
    push(0.5 * slosh.rigid_mass, station, 0.0, lateral + station * angular);
  }
  SloshSpring<double> springs[Modes];
  EXPECT_EQ(slosh.springs(a, 0.0, springs), SloshRegime::Linear);
  for (int n {0}; n < Modes; ++n)
  {
    const double mass {slosh.modes[n].mass};
    const double station {slosh.modes[n].station};
    const double carried {lateral + station * angular};
    const double displacement {
      -mass * carried / (springs[n].stiffness - frequency_squared * mass)};
    push(
      mass, station, displacement, carried - frequency_squared * displacement);
  }
  return load;
}

} // namespace

//------------------------------------------------------------------------------
// The upright cylinder
//------------------------------------------------------------------------------

TEST(PropellantSloshTests, RootsAreAllTheZerosOfTheBesselDerivative)
{
  int found {0};
  for (int i {1}; i < 2500; ++i)
  {
    const double x {0.01 * i};
    if (bessel_slope(x) * bessel_slope(x + 0.01) < 0.0)
    {
      ASSERT_LT(found, lateral_mode_count);
      const double root {lateral_mode_root(found)};
      EXPECT_GT(root, x);
      EXPECT_LT(root, x + 0.01);
      // The slope of J1' there is of order 0.1 to 0.5.
      EXPECT_NEAR(bessel_slope(root), 0.0, 4.0e-16) << root;
      ++found;
      EXPECT_NEAR(bessel_root(found), root, 1.0e-14 * root);
    }
  }
  EXPECT_EQ(found, lateral_mode_count);
}

/// The two sums over the roots that are not tabulated, term by term, with the
/// integral of 1 / xi^5 and of 1 / xi^4 for the rest.
TEST(PropellantSloshTests, TailsOfTheInertiaAreTheSumsOverTheOtherRoots)
{
  const int last {400};
  const double end {(last + 0.25) * pi};
  double deep {1.0 / (4.0 * pi * std::pow(end, 4))};
  double shallow {1.0 / (3.0 * pi * std::pow(end, 3))};
  for (int n {last}; n > lateral_mode_count; --n)
  {
    const double root {bessel_root(n)};
    const double term {1.0 / (root * root * (root * root - 1.0))};
    deep += term / root;
    shallow += term;
  }
  EXPECT_NEAR(inertia_tail_deep / deep, 1.0, 1.0e-9);
  EXPECT_NEAR(inertia_tail_shallow / shallow, 1.0, 1.0e-9);
}

/// Frequency, mass and station of each mode are those of the velocity
/// potential, found without separating variables.
TEST(PropellantSloshTests, CylinderHasTheModesOfThePotentialFlow)
{
  const TankGeometry<double> tank {make_upright_cylinder(1.0, 4.0)};
  for (const double depth : {0.3, 1.0, 2.2})
  {
    const PotentialFlow flow {tank, depth, 26};
    const auto slosh = evaluate_at_level<3>(tank, depth);
    EXPECT_FALSE(slosh.equal_volume_approximation);
    // The harmonics follow a steeper mode less closely.
    const std::array<double, 3> tolerance {{1.0e-12, 1.0e-10, 3.0e-6}};
    for (int n {0}; n < 3; ++n)
    {
      const auto& mode = slosh.modes[n];
      const auto& exact = flow.modes[n];
      EXPECT_NEAR(
        mode.frequency_squared_per_acceleration / exact.lambda,
        1.0,
        tolerance[n]) << depth << ' ' << n;
      EXPECT_NEAR(mode.mass / exact.mass, 1.0, tolerance[n])
        << depth << ' ' << n;
      EXPECT_NEAR(mode.station, exact.station, tolerance[n])
        << depth << ' ' << n;
    }
    // The corners of a flat bottom push the liquid when the tank turns. The
    // harmonics are smooth and approach that flow slowly.
    const double centre {0.5 * depth};
    EXPECT_NEAR(
      contained_liquid_inertia(1.0, depth) + centre * centre,
      flow.inertia / flow.volume,
      3.0e-7) << depth;
  }
}

/// The equivalence itself: the pressure of the liquid and point masses load the
/// tank with the same force and the same moment, below, between and above the
/// resonances, when it moves sideways and when it turns. The model keeps eight
/// modes and holds the masses of the others; the test lets those go as well.
TEST(PropellantSloshTests, PointMassesLoadTheTankAsThePressureDoes)
{
  const TankGeometry<double> tank {make_upright_cylinder(1.0, 4.0)};
  const double a {7.0};
  for (const double depth : {0.5, 1.4})
  {
    // What the masses above the eighth mode add once they swing.
    const auto higher_modes = [&](
      const double square,
      const double lateral,
      const double angular)
    {
      Load load {0.0, 0.0};
      for (int n {lateral_mode_count + 1}; n < 120; ++n)
      {
        const double root {bessel_root(n)};
        const double lambda {
          frequency_squared_per_acceleration(root, 1.0, depth)};
        const double mass {slosh_volume(root, 1.0, lambda)};
        const double station {
          depth - slosh_mass_submergence(root, 1.0, depth)};
        const double displacement {
          -(lateral + station * angular) / (a * lambda - square)};
        load.force += mass * square * displacement;
        load.moment += mass * (station * square + a) * displacement;
      }
      return load;
    };
    const PotentialFlow flow {tank, depth, 26};
    const auto slosh = evaluate_at_level<lateral_mode_count>(tank, depth);
    const double first {
      a * slosh.modes[0].frequency_squared_per_acceleration};
    for (const double ratio : {0.01, 0.4, 0.8, 1.3, 2.0, 5.0})
    {
      const double square {ratio * first};
      const auto compare = [&](
        const double lateral,
        const double angular,
        const Load& pressure)
      {
        const Load masses {
          load_of_point_masses(slosh, a, square, lateral, angular)};
        const Load rest {higher_modes(square, lateral, angular)};
        const double scale {
          flow.volume * (std::abs(lateral) + std::abs(angular))};
        // 26 harmonics have the mass of the fourth mode to 1e-4.
        EXPECT_NEAR(
          (masses.force + rest.force) / scale, pressure.force / scale, 2.0e-6)
          << depth << ' ' << ratio;
        EXPECT_NEAR(
          (masses.moment + rest.moment) / scale,
          pressure.moment / scale,
          2.0e-6) << depth << ' ' << ratio;
        // Without them the model is this close.
        EXPECT_NEAR(masses.force / scale, pressure.force / scale, 3.0e-4);
        EXPECT_NEAR(masses.moment / scale, pressure.moment / scale, 3.0e-4);
      };
      compare(-square, 0.0, flow.response(a, square, false));
      // In axes that turn with the tank its thrust appears as -a psi.
      compare(-a, -square, flow.response(a, square, true));
    }
  }
}

/// Masses that are held where they are make up the liquid of a closed tank, for
/// any number of modes.
TEST(PropellantSloshTests, HeldMassesHaveTheInertiaOfTheEnclosedLiquid)
{
  const TankGeometry<double> tank {make_upright_cylinder(1.0, 4.0)};
  const PotentialFlow flow {tank, 1.7, 26};
  const auto check = [&](const auto& slosh)
  {
    double fixed[2];
    slosh.rigid_mass_particle_stations(fixed);
    double inertia {
      0.5 * slosh.rigid_mass * (fixed[0] * fixed[0] + fixed[1] * fixed[1])};
    for (const SloshMode<double>& mode : slosh.modes)
    {
      inertia += mode.mass * mode.station * mode.station;
    }
    EXPECT_NEAR(inertia / flow.inertia, 1.0, 3.0e-7);
  };
  check(evaluate_at_level<1>(tank, 1.7));
  check(evaluate_at_level<3>(tank, 1.7));
  check(evaluate_at_level<lateral_mode_count>(tank, 1.7));
}

/// A thrusting body with one slosh mass, built from point masses: its free
/// frequency is the pole of Wie, Eq. (9.3a), and the frequency at which a
/// gimbal force moves the body without turning it is his zero, Eq. (9.3b), p.
/// 536.
TEST(PropellantSloshTests, ThrustingBodyHasThePoleAndTheZeroOfWie)
{
  const TankGeometry<double> tank {make_upright_cylinder(1.0, 4.0)};
  const auto slosh = evaluate_at_level<1>(tank, 1.5);
  const SloshMode<double>& mode {slosh.modes[0]};
  const double body {6.0};
  const double body_inertia {9.0};
  const double thrust {30.0};
  const double a {thrust / (body + mode.mass)};
  const double lambda {mode.frequency_squared_per_acceleration};
  const double arm {std::sqrt(body_inertia / body)};
  for (const double body_station : {3.5, 1.0, -0.5})
  {
    const double gimbal {body_station - 4.0};
    // Net force and net moment that the masses need, for unit amplitude of the
    // slosh mass and given lateral and angular acceleration of the tank.
    const auto need = [&](
      const double square,
      const double lateral,
      const double angular)
    {
      Load load {0.0, 0.0};
      for (const double station : {body_station - arm, body_station + arm})
      {
        const double acceleration {lateral + station * angular};
        load.force += 0.5 * body * acceleration;
        load.moment += 0.5 * body * station * acceleration;
      }
      const double acceleration {lateral + mode.station * angular - square};
      load.force += mode.mass * acceleration;
      load.moment += mode.mass * (mode.station * acceleration - a);
      return load;
    };
    // The slosh mass itself: lateral + station * angular = square - a lambda.
    // Each residual below is linear in the square of the frequency.
    const auto free_residual = [&](const double square)
    {
      // Choose the angular acceleration that needs no net force.
      const double carried {square - a * lambda};
      const auto at = [&](const double angular)
      {
        return need(square, carried - mode.station * angular, angular);
      };
      const double angular {at(0.0).force / (at(0.0).force - at(1.0).force)};
      return at(angular).moment;
    };
    const auto held_residual = [&](const double square)
    {
      const Load load {need(square, square - a * lambda, 0.0)};
      return load.moment - gimbal * load.force;
    };
    const auto root = [](const auto& residual)
    {
      return residual(0.0) / (residual(0.0) - residual(1.0));
    };
    const double length {mode.pendulum_length()};
    const double b {body_station - mode.pendulum_hinge_station()};
    const double gimbal_arm {body_station - gimbal};
    const double slosh_square {thrust / ((body + mode.mass) * length)};
    const double turning {mode.mass * b * (b + length) / body_inertia};
    const double pole {slosh_square * (1.0 + mode.mass / body + turning)};
    const double zero {
      pole - slosh_square * (mode.mass * b / (body * gimbal_arm) + turning)};
    EXPECT_NEAR(root(free_residual) / pole, 1.0, 1.0e-12) << body_station;
    EXPECT_NEAR(root(held_residual) / zero, 1.0, 1.0e-12) << body_station;
  }
}

//------------------------------------------------------------------------------
// Tanks with domes
//------------------------------------------------------------------------------

/// Volume and centre of gravity against the divergence theorem on the wall, and
/// the point masses against both, in every kind of tank and at every level.
TEST(PropellantSloshTests, PointMassesHaveTheMassAndTheCentreOfTheLiquid)
{
  const std::array<TankGeometry<double>, 6> tanks {{
    make_upright_cylinder(1.4, 3.0),
    make_tank_geometry(1.4, 1.4, 0.0, 1.4),
    make_tank_geometry(1.4, 0.6, 2.0, 0.9),
    make_tank_geometry(1.4, 2.1, 0.7, 0.0),
    make_tank_geometry(1.4, -0.8, 2.5, 0.5),
    make_tank_geometry(1.4, 0.0, 0.4, 2.2)}};
  int beside_the_bulkhead {0};
  for (const TankGeometry<double>& tank : tanks)
  {
    // A level outside the tank counts as the nearest end.
    EXPECT_EQ(tank.volume_below(-0.5), 0.0);
    EXPECT_EQ(tank.volume_below(tank.height() + 0.5), tank.capacity());
    for (const double share : {0.02, 0.25, 0.45, 0.7, 0.93, 0.995})
    {
      const double level {share * tank.height()};
      const auto [volume, moment] =
        volume_and_moment(boundary_of_liquid(tank, level));
      // Beside a bulkhead the sweep subtracts the bulkhead from the cylinder up
      // to the level, and near the bottom the two are almost equal.
      const double cancellation {tank.cross_section() * level / volume};
      EXPECT_NEAR(
        tank.volume_below(level) / volume,
        1.0,
        std::max(1.0e-13, 1.0e-15 * cancellation)) << level;
      const auto slosh = LateralSlosh<double, 3>::evaluate(
        tank, plain_liquid(volume));
      // Liquid in the gap beside a bulkhead has no mode of this kind.
      const bool swings {level > -tank.lower_dome_height};
      beside_the_bulkhead += swings ? 0 : 1;
      // Round-off in the volume moves a small surface further. In the gap the
      // surface is a ring.
      const double hole {
        swings ? 0.0 : 1.0 - std::pow(level / tank.lower_dome_height, 2)};
      const double area {
        pi * slosh.surface.radius * slosh.surface.radius * (1.0 - hole)};
      EXPECT_NEAR(
        slosh.surface.station, level, 1.0e-15 * tank.capacity() / area)
        << level;
      EXPECT_NEAR(slosh.surface.centroid_station, moment / volume, 1.0e-13)
        << level;
      double fixed[2];
      slosh.rigid_mass_particle_stations(fixed);
      EXPECT_LT(fixed[0], fixed[1]);
      double mass {slosh.rigid_mass};
      double first {0.5 * slosh.rigid_mass * (fixed[0] + fixed[1])};
      for (const SloshMode<double>& mode : slosh.modes)
      {
        EXPECT_EQ(mode.mass > 0.0, swings) << level;
        mass += mode.mass;
        first += mode.mass * mode.station;
      }
      EXPECT_GT(slosh.rigid_mass, 0.0);
      EXPECT_NEAR(mass / volume, 1.0, 1.0e-13) << level;
      EXPECT_NEAR(first / volume, moment / volume, 1.0e-12) << level;
    }
  }
  EXPECT_EQ(beside_the_bulkhead, 2);
}

/// Liquid in a lower dome counts as a cylinder on its own surface. The surface
/// alone sets the Bond number and the viscous group, in an upper dome as well.
TEST(PropellantSloshTests, LiquidInADomeIsMeasuredByItsSurface)
{
  const auto tank = make_tank_geometry(tank_radius, 3.0, 15.0, 3.0);
  const auto cylinder = make_upright_cylinder(0.8 * tank_radius, 60.0);
  // Surfaces of 0.8 R: 1.2 m above the lowest point and below the highest.
  for (const double level : {1.2, 19.8})
  {
    const auto liquid = make_liquid_state_with_level(
      tank, oxygen_density, oxygen_viscosity, oxygen_tension, level);
    const auto slosh = LateralSlosh<double, 2>::evaluate(tank, liquid);
    const auto twin = LateralSlosh<double, 2>::evaluate(cylinder, liquid);
    EXPECT_TRUE(slosh.equal_volume_approximation);
    EXPECT_FALSE(twin.equal_volume_approximation);
    const auto same = [level](const double a, const double b)
    {
      EXPECT_NEAR(a / b, 1.0, 2.0e-15) << level;
    };
    same(slosh.surface.radius, twin.surface.radius);
    same(slosh.viscous_group_coefficient, twin.viscous_group_coefficient);
    same(slosh.minimum_axial_acceleration, twin.minimum_axial_acceleration);
    if (level > 10.0)
    {
      continue;
    }
    same(slosh.equivalent_depth, twin.equivalent_depth);
    for (int n {0}; n < 2; ++n)
    {
      const auto& a = slosh.modes[n];
      const auto& b = twin.modes[n];
      same(a.mass, b.mass);
      same(level - a.station, twin.surface.station - b.station);
      same(
        a.frequency_squared_per_acceleration,
        b.frequency_squared_per_acceleration);
      same(a.wave_height_per_displacement, b.wave_height_per_displacement);
      same(a.viscous_damping_factor, b.viscous_damping_factor);
    }
  }
}

/// The error of the equal-volume cylinder, solved for here and not quoted. The
/// bounds are those of the note, section 11.4. Over a bulkhead the error is
/// tolerable down to a quarter radius of clearance, and there the model stops.
TEST(PropellantSloshTests, DomedTanksAreAsFarFromThePotentialFlowAsTheNoteSays)
{
  struct Case
  {
    TankGeometry<double> tank;
    double level;
    double least; ///< Relative error of lambda_1, per cent.
    double greatest;
    double mass; ///< Largest error of m_1 / m.
    double station; ///< Largest error of x_1.
  };
  const double s {std::sqrt(0.5)};
  const std::vector<Case> cases {
    // Lower domes, the surface in the dome, at the rim and above it.
    {make_tank_geometry(1.0, 1.0, 4.0, 0.0), 0.1, -13.7, -13.5, 0.143, 0.02},
    {make_tank_geometry(1.0, 1.0, 4.0, 0.0), 0.5, -6.7, -6.5, 0.063, 0.06},
    {make_tank_geometry(1.0, s, 4.0, 0.0), 0.5 * s, -10.4, -10.2, 0.102, 0.05},
    {make_tank_geometry(1.0, s, 4.0, 0.0), s, -4.2, -4.0, 0.033, 0.06},
    {make_tank_geometry(1.0, s, 4.0, 0.0), s + 0.5, -0.8, -0.6, 0.004, 0.03},
    {make_tank_geometry(1.0, 0.5, 4.0, 0.0), 0.5, -7.2, -7.0, 0.063, 0.05},
    // A sphere at a quarter, a half and three quarters of its volume.
    {make_tank_geometry(1.0, 1.0, 0.0, 1.0), 0.652704, -4.2, -3.9, 0.04, 0.07},
    {make_tank_geometry(1.0, 1.0, 0.0, 1.0), 1.0, -0.8, -0.6, 0.006, 0.05},
    {make_tank_geometry(1.0, 1.0, 0.0, 1.0), 1.347296, -1.1, -0.9, 0.001, 0.07},
    // Upper domes: a sphere almost full, and a pointed roof on a low barrel.
    {make_tank_geometry(1.0, 1.0, 0.0, 1.0), 1.6, 0.0, 0.2, 0.006, 0.11},
    {make_tank_geometry(1.0, 0.0, 0.2, 2.0), 1.8, 8.0, 9.0, 0.02, 0.06},
    // Inverted domes, 1.0, 0.5, 0.25 and 0.05 radii below the surface.
    {make_tank_geometry(1.0, -s, 4.0, 0.0), s + 1.0, 0.7, 0.9, 0.004, 0.03},
    {make_tank_geometry(1.0, -s, 4.0, 0.0), s + 0.5, 5.2, 5.4, 0.029, 0.03},
    {make_tank_geometry(1.0, -s, 4.0, 0.0), s + 0.25, 14.6, 14.8, 0.09, 0.03},
    {make_tank_geometry(1.0, -s, 4.0, 0.0), s + 0.05, 43.0, 45.0, 0.26, 0.04}};
  for (const Case& c : cases)
  {
    const PotentialFlow flow {c.tank, c.level, 20};
    const auto slosh = evaluate_at_level<1>(c.tank, c.level);
    const SloshMode<double>& mode {slosh.modes[0]};
    const auto& exact = flow.modes[0];
    EXPECT_TRUE(slosh.equal_volume_approximation);
    const double error {
      100.0 * (mode.frequency_squared_per_acceleration / exact.lambda - 1.0)};
    EXPECT_GT(error, c.least) << c.level;
    EXPECT_LT(error, c.greatest) << c.level;
    EXPECT_NEAR(
      mode.mass / slosh.liquid_mass, exact.mass / flow.volume, c.mass)
      << c.level;
    EXPECT_NEAR(mode.station, exact.station, c.station) << c.level;
    EXPECT_EQ(
      slosh.regime(1.0, 0.0) == SloshRegime::BulkheadNearSurface,
      c.greatest > 15.0);
  }
}

/// A sphere cannot move the liquid by turning about its centre, so every
/// pendulum hangs from there and the fixed mass has no inertia. The slosh
/// masses at a quarter and a half are those of Dodge, Table 4.1 (p. 91), for a
/// large Bond number. His third value, 0.269 at three quarters, is not the
/// ratio to the liquid: note, D8.
TEST(PropellantSloshTests, SphereHangsItsLiquidFromTheCentre)
{
  const TankGeometry<double> tank {make_tank_geometry(1.0, 1.0, 0.0, 1.0)};
  const std::array<std::array<double, 3>, 3> fills {{
    {0.652704, 0.7479, 0.745},
    {1.0, 0.5797, 0.580},
    {1.347296, 0.3826, nan}}};
  for (const auto& [level, share, printed] : fills)
  {
    const PotentialFlow flow {tank, level, 16};
    for (int n {0}; n < 2; ++n)
    {
      EXPECT_NEAR(
        flow.modes[n].station + 1.0 / flow.modes[n].lambda, 1.0, 1.0e-6);
    }
    EXPECT_NEAR(flow.modes[0].mass / flow.volume, share, 1.0e-4);
    if (std::isfinite(printed))
    {
      EXPECT_NEAR(flow.modes[0].mass / flow.volume, printed, 3.0e-3);
    }
    // The model, whose hinge is up to 0.13 R off.
    const auto slosh = evaluate_at_level<1>(tank, level);
    EXPECT_NEAR(slosh.modes[0].pendulum_hinge_station(), 1.0, 0.13);
  }
}

//------------------------------------------------------------------------------
// Damping
//------------------------------------------------------------------------------

/// Two plane flows whose damping is known without cylinders. A long wave in
/// shallow liquid loses its energy at the bottom: (rho/2) sqrt(nu omega/2) U^2
/// out of (rho/2) h U^2. A short wave in deep liquid loses it at the wall.
TEST(PropellantSloshTests, LaminarDampingHasTheLimitsOfPlaneWaves)
{
  const double radius {2.0};
  const double viscosity {3.0e-6};
  const double a {5.0};
  const double group {viscous_group(viscosity, radius, a)};
  for (int n {0}; n < 3; ++n)
  {
    const double root {lateral_mode_root(n)};
    const double depth {1.0e-5 * radius};
    const double frequency {root / radius * std::sqrt(a * depth)};
    const double expected {
      std::sqrt(viscosity / (2.0 * frequency)) / (2.0 * depth)};
    EXPECT_NEAR(
      laminar_damping_factor(root, depth / radius) * group / expected,
      1.0,
      3.0e-5);
  }
  const double root {1.0e4};
  const double frequency {std::sqrt(a * root / radius)};
  EXPECT_NEAR(
    laminar_damping_factor(root, 1.5) * group
      / (std::sqrt(viscosity / (2.0 * frequency)) / (2.0 * radius)),
    1.0,
    3.0e-8);
}

/// The same loss at any depth from the potential flow itself. Per unit area the
/// layer under a flow of amplitude U takes (rho/2) sqrt(nu omega/2) U^2, and
/// the energy is (rho/2) U^2 per unit volume. The damping ratio is their ratio
/// over 2 omega.
TEST(PropellantSloshTests, LaminarDampingIsTheLossAtTheWalls)
{
  const auto rule = gauss_legendre(48);
  for (int n {0}; n < 3; ++n)
  {
    const double root {lateral_mode_root(n)};
    // U^2 of the potential J1(xi r) cosh(xi x) cos(theta), summed over theta.
    const auto square = [root](const double r, const double x)
    {
      const double radial {bessel_slope(root * r) * std::cosh(root * x)};
      const double around {
        ::j1(root * r) / (root * r) * std::cosh(root * x)};
      const double axial {::j1(root * r) * std::sinh(root * x)};
      return radial * radial + around * around + axial * axial;
    };
    for (const double depth : {0.2, 1.0, 1.7})
    {
      double loss {0.0};
      double energy {0.0};
      for (const auto& [s, weight] : rule)
      {
        loss += weight * (depth * square(1.0, depth * s) + s * square(s, 0.0));
        for (const auto& [t, other] : rule)
        {
          energy += weight * other * depth * s * square(s, depth * t);
        }
      }
      const double frequency {
        std::sqrt(frequency_squared_per_acceleration(root, 1.0, depth))};
      const double expected {
        loss / (2.0 * std::sqrt(2.0 * frequency) * energy)};
      EXPECT_NEAR(laminar_damping_factor(root, depth) / expected, 1.0, 1.0e-13)
        << n << ' ' << depth;
    }
  }
  // The model uses it for every mode but the first.
  const auto slosh =
    evaluate_at_level<2>(make_upright_cylinder(2.0, 9.0), 1.0);
  EXPECT_EQ(
    slosh.modes[0].viscous_damping_factor,
    measured_fundamental_damping_factor(0.5));
  EXPECT_EQ(
    slosh.modes[1].viscous_damping_factor,
    laminar_damping_factor(lateral_mode_root(1), 0.5));
}

/// The correlation of Mikishev and Dorozhkin by hand at h = R and in deep
/// liquid, NASA SP-106, Eqs. (4.8a) and (4.8b), pp. 109-110.
TEST(PropellantSloshTests, MeasuredDampingIsThePublishedDecrement)
{
  EXPECT_NEAR(
    2.0 * pi * measured_fundamental_damping_factor(20.0), 4.98, 1.0e-14);
  EXPECT_NEAR(
    2.0 * pi * measured_fundamental_damping_factor(1.0),
    4.98 * (1.0 + 0.318 / std::sinh(1.84)),
    1.0e-14);
  // Half full: sinh(0.92) = 1.05539, cosh(0.92) = 1.45390, by tables.
  EXPECT_NEAR(
    2.0 * pi * measured_fundamental_damping_factor(0.5),
    4.98 * (1.0 + 0.318 / 1.05539 * (1.0 + 0.5 / 1.45390)),
    1.0e-4);
}

/// Let the first mode swing for one period with the drag of the ring as its
/// only loss, and measure the decay.
TEST(PropellantSloshTests, RingDampingIsTheDecayOfAFreeOscillation)
{
  const double radius {1.0};
  const double depth {1.3};
  const double submergence {0.4};
  const double width {0.02};
  const double height {0.1};
  const double root {lateral_mode_root(0)};
  const double lambda {
    frequency_squared_per_acceleration(root, radius, depth)};
  const double per_displacement {
    wave_height_per_displacement(root, radius, lambda)};
  // Kinetic energy is inertia * (dz/dt)^2 / 2 for the wave height z.
  const double inertia {
    slosh_volume(root, radius, lambda)
      / (per_displacement * per_displacement)};
  // The vertical flow is sinh(xi x) sideways cos(theta), one at the surface.
  const double flow {
    std::sinh(root * (depth - submergence)) / std::sinh(root * depth)};
  const double area {pi - pi * (1.0 - width) * (1.0 - width)};
  const double period_parameter {
    2.0 * pi * height * flow / (area / pi)};
  const double drag {15.0 / std::sqrt(period_parameter)};
  // Mean of |cos|^3 around the ring, by the trapezoidal rule.
  double mean {0.0};
  for (int i {0}; i < 2000; ++i)
  {
    mean += std::pow(std::abs(std::cos(pi * i / 1000.0)), 3) / 2000.0;
  }
  const double resistance {
    0.5 * drag * area * mean * flow * flow * flow / inertia};
  const auto rate = [&](const double z, const double v)
  {
    return std::pair<double, double> {
      v, -lambda * z - resistance * std::abs(v) * v};
  };
  const int steps {20000};
  const double step {2.0 * pi / std::sqrt(lambda) / steps};
  double z {height};
  double v {0.0};
  for (int i {0}; i < steps; ++i)
  {
    const auto [z1, v1] = rate(z, v);
    const auto [z2, v2] = rate(z + 0.5 * step * z1, v + 0.5 * step * v1);
    const auto [z3, v3] = rate(z + 0.5 * step * z2, v + 0.5 * step * v2);
    const auto [z4, v4] = rate(z + step * z3, v + step * v3);
    z += step / 6.0 * (z1 + 2.0 * z2 + 2.0 * z3 + z4);
    v += step / 6.0 * (v1 + 2.0 * v2 + 2.0 * v3 + v4);
  }
  // With this drag dz/dt = -zeta omega z and zeta varies as z, so 1/z grows by
  // 2 pi zeta / z in a period. The rest is of order zeta.
  const double last {std::sqrt(z * z + v * v / lambda)};
  const double decay {(height / last - 1.0) / (2.0 * pi)};
  const DampingEstimate<double> estimate {
    ring_damping(radius, depth, submergence, width, height)};
  EXPECT_GT(decay, 5.0e-4);
  EXPECT_NEAR(estimate.damping_ratio / decay, 1.0, 2.0 * decay);
  EXPECT_TRUE(estimate.within_tested_range);
}

/// Miles' formula as printed, NASA SP-106, Eq. (4.16), p. 123. Its constants
/// 2.83 and 4.6 are rounded.
TEST(PropellantSloshTests, RingDampingIsTheFormulaOfMilesInDeepLiquid)
{
  for (const double submergence : {0.2, 0.35, 0.5})
  {
    const double share {0.1};
    const double width {1.0 - std::sqrt(1.0 - share)};
    const double printed {
      2.83 * std::exp(-4.6 * submergence) * std::pow(share, 1.5)
        * std::sqrt(0.15)};
    EXPECT_NEAR(
      ring_damping(1.0, 12.0, submergence, width, 0.15).damping_ratio / printed,
      1.0,
      7.0e-3);
  }
}

/// The wave height of a running simulation changes sign twice per cycle, and is
/// not a number once the simulation has diverged.
TEST(PropellantSloshTests, RingDampingIsEvenInTheWaveHeightAndAlwaysANumber)
{
  const auto damping = [](const double height)
  {
    return ring_damping(4.5, 9.0, 1.0, 0.3, height);
  };
  EXPECT_GT(damping(0.5).damping_ratio, 0.0);
  EXPECT_TRUE(damping(0.5).within_tested_range);
  for (const double height : {0.0, 0.01, 0.5, 0.999, 1.001, 7.0})
  {
    EXPECT_EQ(damping(-height).damping_ratio, damping(height).damping_ratio);
    EXPECT_EQ(
      damping(-height).within_tested_range,
      damping(height).within_tested_range);
  }
  EXPECT_EQ(damping(1.001).damping_ratio, 0.0);
  for (const double height : {nan, infinity, -infinity})
  {
    EXPECT_EQ(damping(height).damping_ratio, 0.0);
    EXPECT_FALSE(damping(height).within_tested_range);
  }
}

/// A wave that uncovers the ring, or a wall within its width, is a flow that
/// the drag law does not describe.
TEST(PropellantSloshTests, RingNeedsRoomAboveAndBelow)
{
  const auto counts = [](const double submergence, const double x, const double y)
  {
    const double depth {1.0};
    return ring_damping(1.0, depth, submergence, x, y).damping_ratio > 0.0;
  };
  for (const auto& [width, height] :
    {std::pair {0.2, 0.1}, std::pair {0.1, 0.2}})
  {
    EXPECT_FALSE(counts(0.19, width, height));
    EXPECT_TRUE(counts(0.21, width, height));
    EXPECT_TRUE(counts(0.79, width, height));
    EXPECT_FALSE(counts(0.81, width, height));
  }
}

/// An estimate counts as tested where the data are: period parameters from 2 to
/// 20 and rings up to a quarter of the cross-section, NASA SP-106, pp. 122-124;
/// viscous groups from 4.0e-4 to 2.1e-2, Fig. 4.6 (p. 111).
TEST(PropellantSloshTests, TestedRangesEndWhereTheDataEnd)
{
  const double root {lateral_mode_root(0)};
  const auto ring_tested = [root](const double share, const double parameter)
  {
    // The amplitude of the flow past the ring is pi times the period parameter
    // over the share of the ring.
    const double flow {std::sinh(root * 2.5) / std::sinh(root * 3.0)};
    const double height {parameter * share / (2.0 * pi * flow)};
    return ring_damping(1.0, 3.0, 0.5, 1.0 - std::sqrt(1.0 - share), height)
      .within_tested_range;
  };
  EXPECT_FALSE(ring_tested(0.04, 1.99));
  EXPECT_TRUE(ring_tested(0.04, 2.01));
  EXPECT_TRUE(ring_tested(0.04, 19.9));
  EXPECT_FALSE(ring_tested(0.04, 20.1));
  EXPECT_TRUE(ring_tested(0.249, 3.0));
  EXPECT_FALSE(ring_tested(0.251, 3.0));

  const auto viscous_tested = [](const double group)
  {
    LiquidState<double> liquid {plain_liquid(pi)};
    liquid.kinematic_viscosity = group * group;
    DampingEstimate<double> estimates[1];
    LateralSlosh<double, 1>::evaluate(make_upright_cylinder(1.0, 3.0), liquid)
      .viscous_damping(1.0, estimates);
    return estimates[0].within_tested_range;
  };
  EXPECT_FALSE(viscous_tested(3.99e-4));
  EXPECT_TRUE(viscous_tested(4.01e-4));
  EXPECT_TRUE(viscous_tested(2.09e-2));
  EXPECT_FALSE(viscous_tested(2.11e-2));
}

TEST(PropellantSloshTests, RingsAddUpWhileTheSurfaceIsInTheBarrel)
{
  const auto tank = make_tank_geometry(tank_radius, 3.0, 15.0, 3.0);
  // The first is 0.2 m below the surface, less than its width.
  const std::array<RingBaffle<double>, 3> rings {{
    make_ring_baffle(tank, 11.8, 0.3),
    make_ring_baffle(tank, 10.0, 0.3),
    make_ring_baffle(tank, 11.0, 0.3)}};
  const auto slosh = evaluate_at_level<2>(tank, 12.0);
  // The column of the same volume is 2 m for the dome and 9 m for the rest.
  const double lower {ring_damping(4.5, 11.0, 2.0, 0.3, 0.5).damping_ratio};
  const double upper {ring_damping(4.5, 11.0, 1.0, 0.3, 0.5).damping_ratio};
  const auto two = slosh.ring_baffle_damping(rings.data() + 1, 2, 0.5);
  EXPECT_NEAR(two.damping_ratio, lower + upper, 1.0e-15);
  EXPECT_TRUE(two.within_tested_range);
  const auto three = slosh.ring_baffle_damping(rings.data(), 3, 0.5);
  EXPECT_EQ(three.damping_ratio, two.damping_ratio);
  EXPECT_FALSE(three.within_tested_range);
  const auto none = slosh.ring_baffle_damping(nullptr, 0, 0.5);
  EXPECT_EQ(none.damping_ratio, 0.0);
  EXPECT_TRUE(none.within_tested_range);
  const auto in_the_dome = evaluate_at_level<2>(tank, 19.0)
    .ring_baffle_damping(rings.data() + 1, 2, 0.5);
  EXPECT_EQ(in_the_dome.damping_ratio, 0.0);
  EXPECT_FALSE(in_the_dome.within_tested_range);
}

//------------------------------------------------------------------------------
// The spring at an instant, and when there is none
//------------------------------------------------------------------------------

/// The spring of a tank of oxygen against the pendulum it stands for, and the
/// damping as the part of critical damping it claims to be.
TEST(PropellantSloshTests, SpringSwingsAsAPendulumUnderTheAxialAcceleration)
{
  const auto tank = make_upright_cylinder(tank_radius, 20.0);
  const auto liquid = make_liquid_state_with_level(
    tank, oxygen_density, oxygen_viscosity, oxygen_tension, 10.0);
  auto slosh = LateralSlosh<double, 2>::evaluate(tank, liquid);
  slosh.modes[0].baffle_damping_ratio = 0.03;
  for (const double a : {0.5, standard_gravity, 40.0})
  {
    SloshSpring<double> springs[2];
    ASSERT_EQ(slosh.springs(a, 0.0, springs), SloshRegime::Linear);
    DampingEstimate<double> viscous[2];
    slosh.viscous_damping(a, viscous);
    for (int n {0}; n < 2; ++n)
    {
      const double swing {
        std::sqrt(a / slosh.modes[n].pendulum_length())};
      const double mass {slosh.modes[n].mass};
      EXPECT_NEAR(springs[n].natural_frequency / swing, 1.0, 1.0e-15);
      EXPECT_NEAR(springs[n].stiffness / (mass * swing * swing), 1.0, 1.0e-15);
      const double critical {2.0 * std::sqrt(springs[n].stiffness * mass)};
      EXPECT_NEAR(
        springs[n].damping / critical, springs[n].damping_ratio, 1.0e-16);
      EXPECT_EQ(
        springs[n].damping_ratio,
        viscous[n].damping_ratio + slosh.modes[n].baffle_damping_ratio);
      // Below the tests, which end at a viscous group five times as large.
      EXPECT_GT(viscous[n].damping_ratio, 0.0);
      EXPECT_FALSE(viscous[n].within_tested_range);
    }
  }
  // Water in a tank of 15 inches radius is a point of the data; its second mode
  // was not measured.
  const auto small = make_upright_cylinder(0.381, 2.0);
  const auto water = LateralSlosh<double, 2>::evaluate(
    small, make_liquid_state_with_level(small, 1000.0, 0.929e-6, 0.072, 1.0));
  DampingEstimate<double> viscous[2];
  water.viscous_damping(standard_gravity, viscous);
  EXPECT_TRUE(viscous[0].within_tested_range);
  EXPECT_FALSE(viscous[1].within_tested_range);
}

/// Outside its range the model gives a reason and leaves the caller's springs
/// alone.
TEST(PropellantSloshTests, NoSpringIsWrittenOutsideTheRangeOfTheModel)
{
  const auto tank = make_tank_geometry(tank_radius, 3.0, 15.0, 3.0);
  const auto slosh = LateralSlosh<double, 1>::evaluate(
    tank,
    make_liquid_state_with_level(
      tank, oxygen_density, oxygen_viscosity, oxygen_tension, 12.0));
  const auto refuses = [](
    const LateralSlosh<double, 1>& state,
    const double axial,
    const double lateral,
    const SloshRegime reason)
  {
    SloshSpring<double> springs[1] {{-1.0, -2.0, -3.0, -4.0}};
    EXPECT_EQ(state.springs(axial, lateral, springs), reason)
      << axial << ' ' << lateral;
    EXPECT_EQ(state.regime(axial, lateral), reason);
    EXPECT_EQ(springs[0].natural_frequency, -1.0);
    EXPECT_EQ(springs[0].damping_ratio, -2.0);
    EXPECT_EQ(springs[0].stiffness, -3.0);
    EXPECT_EQ(springs[0].damping, -4.0);
  };
  EXPECT_EQ(slosh.regime(standard_gravity, 1.0), SloshRegime::Linear);
  for (const double a : {0.0, -1.0e-9, -9.8, -infinity, infinity, nan})
  {
    refuses(slosh, a, 0.0, SloshRegime::Unsettled);
  }
  // Bond number 100 in oxygen: 100 sigma / (rho R^2) = 5.69e-5 m/s^2.
  EXPECT_NEAR(slosh.minimum_axial_acceleration, 5.69e-5, 1.0e-7);
  refuses(slosh, 5.6e-5, 0.0, SloshRegime::CapillaryInfluenced);
  EXPECT_EQ(slosh.regime(5.8e-5, 0.0), SloshRegime::Linear);
  refuses(
    LateralSlosh<double, 1>::evaluate(
      tank, LiquidState<double> {1.0, 0.0, nan, 300.0}),
    8.0, 0.0, SloshRegime::CapillaryInfluenced);
  // The surface settles across the acceleration, at a slope of one in four.
  for (const double sign : {-1.0, 1.0})
  {
    EXPECT_EQ(slosh.regime(8.0, 1.99 * sign), SloshRegime::Linear);
    refuses(slosh, 8.0, 2.01 * sign, SloshRegime::LargeSurfaceTilt);
    refuses(slosh, 8.0, infinity * sign, SloshRegime::LargeSurfaceTilt);
  }
  refuses(slosh, 8.0, nan, SloshRegime::LargeSurfaceTilt);

  // No surface, or a mass that is no number.
  for (const double volume :
    {0.0, -2.0, tank.capacity(), 1.0e3 * tank.capacity(), nan})
  {
    refuses(
      LateralSlosh<double, 1>::evaluate(tank, plain_liquid(volume)),
      8.0,
      0.0,
      SloshRegime::NoFreeSurface);
  }
  // A bulkhead 2 m high needs 1.125 m of liquid above it.
  const auto shared = make_tank_geometry(tank_radius, -2.0, 15.0, 3.0);
  refuses(
    evaluate_at_level<1>(shared, 1.5),
    8.0, 0.0, SloshRegime::BulkheadNearSurface);
  refuses(
    evaluate_at_level<1>(shared, 3.12),
    8.0, 0.0, SloshRegime::BulkheadNearSurface);
  EXPECT_EQ(
    evaluate_at_level<1>(shared, 3.13).regime(8.0, 0.0), SloshRegime::Linear);
}

/// A tank without a surface is one body: the liquid mass at its centre with the
/// inertia of enclosed liquid, less than that of a solid.
TEST(PropellantSloshTests, FullTankIsARigidBody)
{
  const auto tank = make_upright_cylinder(1.0, 3.0);
  const auto full = evaluate_at_level<2>(tank, 3.0);
  EXPECT_EQ(full.surface.location, SurfaceLocation::Full);
  EXPECT_EQ(full.modes[0].mass, 0.0);
  EXPECT_NEAR(full.rigid_mass / (3.0 * pi), 1.0, 1.0e-15);
  EXPECT_NEAR(full.rigid_mass_station, 1.5, 1.0e-15);
  const double solid {9.0 / 12.0 + 0.25};
  EXPECT_GT(full.rigid_mass_inertia, 0.0);
  EXPECT_LT(full.rigid_mass_inertia, solid * full.rigid_mass);
  EXPECT_FALSE(full.equal_volume_approximation);

  // Its centre is that of the tank, whatever the ends are.
  for (const auto& domed : {
    make_tank_geometry(1.4, 0.0, 2.0, 0.9),
    make_tank_geometry(1.4, 0.6, 2.0, 0.0),
    make_tank_geometry(1.4, -0.8, 2.5, 0.5)})
  {
    const auto [volume, moment] =
      volume_and_moment(boundary_of_liquid(domed, domed.height()));
    const auto rigid = evaluate_at_level<2>(domed, domed.height());
    EXPECT_EQ(rigid.surface.location, SurfaceLocation::Full);
    EXPECT_NEAR(rigid.rigid_mass / volume, 1.0, 1.0e-14);
    EXPECT_NEAR(rigid.rigid_mass_station, moment / volume, 1.0e-14);
    EXPECT_EQ(rigid.modes[0].mass, 0.0);
    EXPECT_TRUE(rigid.equal_volume_approximation);
    // Only round-off makes a tank empty or full.
    const double little {1.0e-12 * domed.capacity()};
    for (const double part : {little, domed.capacity() - little})
    {
      const SurfaceLocation location {domed.free_surface(part).location};
      EXPECT_NE(location, SurfaceLocation::Empty);
      EXPECT_NE(location, SurfaceLocation::Full);
    }
  }

  const auto empty = evaluate_at_level<2>(tank, 0.0);
  EXPECT_EQ(empty.surface.location, SurfaceLocation::Empty);
  EXPECT_EQ(empty.liquid_mass, 0.0);
  EXPECT_EQ(empty.rigid_mass, 0.0);
  double stations[2];
  empty.rigid_mass_particle_stations(stations);
  EXPECT_EQ(stations[0], 0.0);
  EXPECT_EQ(stations[1], 0.0);
}

//------------------------------------------------------------------------------
// Data for a device, precision, validation
//------------------------------------------------------------------------------

/// A kernel gets its input and returns its output as bytes.
TEST(PropellantSloshTests, ModelSurvivesACopyOfItsBytes)
{
  const auto tank = make_tank_geometry(tank_radius, 3.0, 15.0, 3.0);
  const auto slosh = evaluate_at_level<2>(tank, 12.0);
  std::array<std::byte, sizeof(slosh)> bytes;
  std::memcpy(bytes.data(), &slosh, sizeof(slosh));
  LateralSlosh<double, 2> copy;
  std::memcpy(&copy, bytes.data(), sizeof(slosh));
  SloshSpring<double> springs[2];
  SloshSpring<double> copied[2];
  ASSERT_EQ(slosh.springs(9.0, 1.0, springs), SloshRegime::Linear);
  ASSERT_EQ(copy.springs(9.0, 1.0, copied), SloshRegime::Linear);
  EXPECT_EQ(springs[1].stiffness, copied[1].stiffness);
}

TEST(PropellantSloshTests, SinglePrecisionAgreesWithDouble)
{
  const auto tank = make_tank_geometry(tank_radius, 3.0, 15.0, 3.0);
  const auto single = make_tank_geometry(4.5F, 3.0F, 15.0F, 3.0F);
  for (const double level : {0.5, 2.9, 3.5, 11.0, 18.5, 20.0})
  {
    const auto expected = LateralSlosh<double, 2>::evaluate(
      tank,
      make_liquid_state_with_level(
        tank, oxygen_density, oxygen_viscosity, oxygen_tension, level));
    const auto actual = LateralSlosh<float, 2>::evaluate(
      single,
      make_liquid_state_with_level(
        single,
        static_cast<float>(oxygen_density),
        static_cast<float>(oxygen_viscosity),
        static_cast<float>(oxygen_tension),
        static_cast<float>(level)));
    const auto near = [level](
      const float a,
      const double b,
      const double scale)
    {
      EXPECT_NEAR(a, b, 1.0e-5 * scale) << level;
    };
    near(actual.rigid_mass, expected.rigid_mass, expected.liquid_mass);
    near(actual.rigid_mass_station, expected.rigid_mass_station, tank.height());
    near(
      actual.rigid_mass_inertia,
      expected.rigid_mass_inertia,
      expected.liquid_mass * tank.height() * tank.height());
    for (int n {0}; n < 2; ++n)
    {
      const auto& a = actual.modes[n];
      const auto& b = expected.modes[n];
      near(a.mass, b.mass, expected.liquid_mass);
      near(a.station, b.station, tank.height());
      near(
        a.frequency_squared_per_acceleration,
        b.frequency_squared_per_acceleration,
        b.frequency_squared_per_acceleration);
      near(
        a.viscous_damping_factor,
        b.viscous_damping_factor,
        b.viscous_damping_factor);
    }
  }
}

TEST(PropellantSloshTests, InputOutsideItsDomainIsRejected)
{
  const auto rejected = [](const auto& make)
  {
    EXPECT_THROW(make(), std::invalid_argument);
  };
  for (const double bad : {0.0, -1.0, nan, infinity})
  {
    rejected([=] { make_tank_geometry(bad, 0.0, 1.0, 0.0); });
  }
  for (const double bad : {-1.0, nan, infinity})
  {
    rejected([=] { make_tank_geometry(1.0, 0.0, bad, 0.0); });
    rejected([=] { make_tank_geometry(1.0, 0.0, 1.0, bad); });
  }
  rejected([] { make_tank_geometry(1.0, nan, 1.0, 0.0); });
  rejected([] { make_tank_geometry(1.0, infinity, 1.0, 0.0); });
  rejected([] { make_tank_geometry(1.0, -1.1, 1.0, 0.0); });
  rejected([] { make_tank_geometry(1.0, 0.0, 0.0, 0.0); });
  EXPECT_NO_THROW(make_tank_geometry(1.0, -1.0, 1.0, 0.0));

  const auto tank = make_tank_geometry(1.0, 0.5, 2.0, 0.5);
  const auto liquid = [tank](
    const double density,
    const double viscosity,
    const double tension,
    const double mass)
  {
    return [=]
    {
      make_liquid_state_with_mass(tank, density, viscosity, tension, mass);
    };
  };
  EXPECT_NO_THROW(liquid(2.0, 0.0, 0.0, 2.0 * tank.capacity())());
  for (const double bad : {nan, infinity})
  {
    rejected(liquid(bad, 0.0, 0.0, 1.0));
    rejected(liquid(1.0, bad, 0.0, 1.0));
    rejected(liquid(1.0, 0.0, bad, 1.0));
    rejected(liquid(1.0, 0.0, 0.0, bad));
  }
  rejected(liquid(0.0, 0.0, 0.0, 1.0));
  rejected(liquid(1.0, -1.0, 0.0, 1.0));
  rejected(liquid(1.0, 0.0, -1.0, 1.0));
  rejected(liquid(1.0, 0.0, 0.0, -1.0));
  rejected(liquid(1.0, 0.0, 0.0, 1.0001 * tank.capacity()));
  for (const double level : {-0.1, 3.1, nan})
  {
    rejected([=]
    {
      make_liquid_state_with_level(tank, 1.0, 0.0, 0.0, level);
    });
  }

  EXPECT_NO_THROW(make_ring_baffle(tank, 0.5, 0.1));
  EXPECT_NO_THROW(make_ring_baffle(tank, 2.5, 0.1));
  for (const double width : {0.0, -0.1, 1.0, nan})
  {
    rejected([=] { make_ring_baffle(tank, 1.0, width); });
  }
  for (const double station : {0.4, 2.6, nan})
  {
    rejected([=] { make_ring_baffle(tank, station, 0.1); });
  }
}

} // namespace Dynamics
} // namespace GoogleUnitTests
