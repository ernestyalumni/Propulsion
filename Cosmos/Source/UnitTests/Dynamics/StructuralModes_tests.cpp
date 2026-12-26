#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/StructuralModes/StructuralModes.h"
#include "Numerical/LinearAlgebra/SymmetricEigen.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

using namespace Dynamics::StructuralModes;

namespace GoogleUnitTests
{
namespace Dynamics
{

// What a kernel reads.
static_assert(std::is_trivially_copyable_v<ModalMatrix<double, 4>>);
static_assert(std::is_trivially_copyable_v<PointMass<float>>);
static_assert(std::is_trivially_copyable_v<LiquidColumn<double>>);

namespace
{

constexpr double pi {std::numbers::pi};
constexpr double nan {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};

using Beam = VehicleBeam<double>;
using Section = SectionProperties<double>;
using Matrix = Numerical::LinearAlgebra::DenseMatrix<double>;

//------------------------------------------------------------------------------
// The exact equations without the module: power series along the vehicle.
//
// Between two breaks of the table every property is a0 + a1 s and the
// compression a quadratic, so the coefficients of the solution follow from a
// recurrence. Nothing is made uniform, and no matrix is formed.
//------------------------------------------------------------------------------

constexpr int series_terms {28};
using Series = std::array<double, series_terms + 1>;

double sum_at(const Series& series, const double s)
{
  double sum {0.0};
  for (int k {series_terms}; k >= 0; --k)
  {
    sum = sum * s + series[static_cast<std::size_t>(k)];
  }
  return sum;
}

double coefficient(const Series& series, const int k)
{
  return k < 0 ? 0.0 : series[static_cast<std::size_t>(k)];
}

/// a0 + a1 s.
struct Linear
{
  double at_aft;
  double slope;

  /// Coefficient k of the product with a series.
  double times(const Series& series, const int k) const
  {
    return at_aft * coefficient(series, k) + slope * coefficient(series, k - 1);
  }
};

/// The table between two breaks, as functions of the distance from the first.
struct Stretch
{
  double aft;
  double length;
  Section at_aft;
  Section at_fore;

  Linear property(double Section::* const member) const
  {
    return Linear {
      at_aft.*member, (at_fore.*member - at_aft.*member) / length};
  }
};

/// Every place where a property, a mass or a load jumps.
std::vector<double> breaks_of(
  const Beam& beam,
  const std::vector<double>& others)
{
  std::vector<double> breaks {others};
  for (const auto& row : beam.stations())
  {
    breaks.push_back(row.station);
  }
  for (const auto& point : beam.point_masses())
  {
    breaks.push_back(point.station);
  }
  for (const auto& column : beam.liquid_columns())
  {
    breaks.push_back(column.bottom_station);
    breaks.push_back(column.surface_station());
  }
  std::sort(breaks.begin(), breaks.end());
  breaks.erase(std::unique(breaks.begin(), breaks.end()), breaks.end());
  return breaks;
}

/// The part from `from` to `to`, which lies between two rows of the table.
Stretch stretch_between(const Beam& beam, const double from, const double to)
{
  const auto& rows = beam.stations();
  const double middle {0.5 * (from + to)};
  std::size_t i {0};
  while (rows[i + 1].station < middle)
  {
    ++i;
  }
  const double span {rows[i + 1].station - rows[i].station};
  const auto at = [&](const double x)
  {
    return Section::blend(
      rows[i].section, rows[i + 1].section, (x - rows[i].station) / span);
  };
  return Stretch {from, to - from, at(from), at(to)};
}

/// Cuts from `from` to `to`, which are neighbours among the breaks, such that
/// each series is summed within 0.3 of its radius of convergence: that is the
/// distance to the zero of the nearest property.
std::vector<double> cuts_between(
  const Beam& beam,
  const double from,
  const double to)
{
  constexpr double part_of_radius {0.3};
  const Stretch whole {stretch_between(beam, from, to)};
  std::vector<double> cuts {from};
  while (cuts.back() < to)
  {
    const double x {cuts.back()};
    double step {(to - from) / 8.0};
    for (const auto member : {&Section::bending_stiffness,
      &Section::shear_stiffness, &Section::axial_stiffness})
    {
      const Linear property {whole.property(member)};
      const double value {property.at_aft + property.slope * (x - from)};
      step = property.slope == 0.0 ? step :
        std::min(step, part_of_radius * value / std::abs(property.slope));
    }
    cuts.push_back(x + 1.01 * step < to ? x + step : to);
  }
  return cuts;
}

/// v, psi, the moment M = EI psi' and V = kappa G A (v' - psi) - N v', the
/// lateral force on a section whose compression keeps its direction.
struct Lateral
{
  double v;
  double psi;
  double moment;
  double force;
  /// v' ahead of the station, where it was asked for.
  double slope;
};

/// What bends the beam besides its inertia.
struct Loading
{
  AxialLoad<double> load {0.0, {}};
  /// Factor on the load.
  double factor {1.0};
  /// A force at the aft end that turns with the section there, N.
  double follower_thrust {0.0};
};

/// N ahead of the aft end, summed from the table without VehicleBeam.
double compression_at_aft_end(const Beam& beam, const Loading& loading)
{
  double mass {0.0};
  const auto& rows = beam.stations();
  for (std::size_t i {1}; i < rows.size(); ++i)
  {
    mass += 0.5 * (rows[i].station - rows[i - 1].station) *
      (rows[i].section.mass_per_length + rows[i - 1].section.mass_per_length);
  }
  for (const auto& column : beam.liquid_columns())
  {
    mass += column.density * column.area * column.height;
  }
  double forces {0.0};
  for (const auto& point : beam.point_masses())
  {
    mass += point.station > rows.front().station ? point.mass : 0.0;
  }
  for (const auto& force : loading.load.forces)
  {
    forces += force.station > rows.front().station ? force.force : 0.0;
  }
  return loading.factor * (loading.load.acceleration * mass - forces);
}

/// Carry one state from the aft end to the nose at omega^2 = lambda and report
/// it at the stations asked for. The last one returned is that of the nose.
std::vector<Lateral> march(
  const Beam& beam,
  const BeamTheory theory,
  const Loading& loading,
  const double lambda,
  Lateral state,
  const std::vector<double>& stations)
{
  std::vector<double> others {stations};
  for (const auto& force : loading.load.forces)
  {
    others.push_back(force.station);
  }
  const std::vector<double> breaks {breaks_of(beam, others)};
  const double acceleration {loading.factor * loading.load.acceleration};
  double compression {compression_at_aft_end(beam, loading)};
  std::vector<Lateral> reported;
  for (std::size_t b {0}; b < breaks.size(); ++b)
  {
    for (const auto& point : beam.point_masses())
    {
      if (point.station == breaks[b])
      {
        state.moment -= lambda * point.transverse_inertia * state.psi;
        state.force -= lambda * point.mass * state.v;
        compression -= b == 0 ? 0.0 : acceleration * point.mass;
      }
    }
    for (const auto& force : loading.load.forces)
    {
      compression += force.station == breaks[b] && b > 0 ?
        loading.factor * force.force : 0.0;
    }
    if (b + 1 == breaks.size())
    {
      break;
    }
    const bool is_asked_for {std::find(
      stations.begin(), stations.end(), breaks[b]) != stations.end()};
    const std::vector<double> cuts {
      cuts_between(beam, breaks[b], breaks[b + 1])};
    for (std::size_t part {0}; part + 1 < cuts.size(); ++part)
    {
      const Stretch stretch {
        stretch_between(beam, cuts[part], cuts[part + 1])};
      const Linear stiffness {stretch.property(&Section::bending_stiffness)};
      const Linear shear {stretch.property(&Section::shear_stiffness)};
      const Linear inertia {
        stretch.property(&Section::rotary_inertia_per_length)};
      Linear mass {stretch.property(&Section::mass_per_length)};
      for (const auto& column : beam.liquid_columns())
      {
        const double middle {stretch.aft + 0.5 * stretch.length};
        if (middle > column.bottom_station &&
          middle < column.bottom_station + column.height)
        {
          mass.at_aft += column.density * column.area;
        }
      }
      // N = n0 + n1 s + n2 s^2, for N' = -a m.
      const double n1 {-acceleration * mass.at_aft};
      const double n2 {-0.5 * acceleration * mass.slope};
      const auto compression_times = [&](const Series& y, const int k)
      {
        return compression * coefficient(y, k) + n1 * coefficient(y, k - 1) +
          n2 * coefficient(y, k - 2);
      };
      Series v {};
      Series psi {};
      Series moment {};
      Series force {};
      Series slope {};
      v[0] = state.v;
      psi[0] = state.psi;
      moment[0] = state.moment;
      force[0] = state.force;
      for (int k {0}; k < series_terms; ++k)
      {
        const std::size_t i {static_cast<std::size_t>(k)};
        if (theory == BeamTheory::EulerBernoulli)
        {
          slope[i] = psi[i];
        }
        else
        {
          // (kappa G A - N) v' = V + kappa G A psi.
          const double known {
            (shear.slope - n1) * coefficient(slope, k - 1) -
              n2 * coefficient(slope, k - 2)};
          slope[i] = (force[i] + shear.times(psi, k) - known) /
            (shear.at_aft - compression);
        }
        v[i + 1] = slope[i] / (k + 1);
        // EI psi' = M.
        psi[i + 1] = (moment[i] - stiffness.slope * k * psi[i]) /
          (stiffness.at_aft * (k + 1));
        // M' = -(V + N v') - lambda J psi and V' = -lambda m v.
        moment[i + 1] = -(force[i] + compression_times(slope, k) +
          lambda * inertia.times(psi, k)) / (k + 1);
        force[i + 1] = -lambda * mass.times(v, k) / (k + 1);
      }
      if (part == 0 && is_asked_for)
      {
        state.slope = slope[0];
        reported.push_back(state);
      }
      const double s {stretch.length};
      state = Lateral {
        sum_at(v, s), sum_at(psi, s), sum_at(moment, s), sum_at(force, s),
        0.0};
      compression += s * (n1 + s * n2);
    }
  }
  reported.push_back(state);
  return reported;
}

/// The two states at the aft end that its condition leaves free.
std::array<Lateral, 2> starts(
  const EndCondition aft_end,
  const double follower_thrust)
{
  switch (aft_end)
  {
    case EndCondition::Pinned:
      return {{{0.0, 1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0, 0.0}}};
    case EndCondition::Clamped:
      return {{{0.0, 0.0, 1.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0, 0.0}}};
    case EndCondition::Free:
      break;
  }
  return {{{1.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 1.0, 0.0, -follower_thrust, 0.0}}};
}

/// What the condition at the nose wants to be zero.
std::array<double, 2> residual(const EndCondition fore_end, const Lateral& nose)
{
  switch (fore_end)
  {
    case EndCondition::Pinned:
      return {nose.v, nose.moment};
    case EndCondition::Clamped:
      return {nose.v, nose.psi};
    case EndCondition::Free:
      break;
  }
  return {nose.moment, nose.force};
}

/// Zero where lambda is the square of a frequency.
double lateral_determinant(
  const Beam& beam,
  const BeamModel<double>& model,
  const Loading& loading,
  const double lambda)
{
  std::array<std::array<double, 2>, 2> rows;
  const auto first = starts(model.aft_end, loading.follower_thrust);
  for (std::size_t i {0}; i < 2; ++i)
  {
    rows[i] = residual(
      model.fore_end,
      march(beam, model.theory, loading, lambda, first[i], {}).back());
  }
  return rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0];
}

/// A zero of f between two arguments with opposite signs of it.
template <typename Function>
std::optional<double> bisect(Function&& f, double lower, double upper)
{
  double at_lower {f(lower)};
  if (!(at_lower * f(upper) < 0.0))
  {
    return std::nullopt;
  }
  for (int i {0}; i < 60; ++i)
  {
    const double middle {0.5 * (lower + upper)};
    const double value {f(middle)};
    if (value * at_lower > 0.0)
    {
      lower = middle;
      at_lower = value;
    }
    else
    {
      upper = middle;
    }
  }
  return 0.5 * (lower + upper);
}

/// The first zero of f below an estimate, or above it by rounding only, within
/// 2 %. Rayleigh and Ritz put the exact value there. The steps grow from 1e-9,
/// so that two close zeros are told apart.
template <typename Function>
double zero_below(Function&& f, const double estimate)
{
  double upper {estimate * (1.0 + 1.0e-9)};
  for (double distance {1.0e-9}; distance < 0.02; distance *= 1.5)
  {
    const double lower {estimate * (1.0 - distance)};
    const auto zero = bisect(f, lower, upper);
    if (zero)
    {
      return *zero;
    }
    upper = lower;
  }
  ADD_FAILURE() << "no exact value below " << estimate;
  return nan;
}

/// The exact lambda below an estimate.
double exact_lambda(
  const Beam& beam,
  const BeamModel<double>& model,
  const Loading& loading,
  const double estimate)
{
  return zero_below(
    [&](const double lambda)
    {
      return lateral_determinant(beam, model, loading, lambda);
    },
    estimate);
}

/// Wall and liquid along the axis: u, the force F in the wall, and for every
/// column w and P = p A.
struct Axial
{
  double u;
  double force;
  std::vector<double> w;
  std::vector<double> pressure_force;
};

/// The determinant of the conditions P = 0 at every surface and of the nose,
/// over the motions that the aft end and every tank bottom leave free.
double axial_determinant(
  const Beam& beam,
  const bool aft_is_held,
  const bool fore_is_held,
  const double lambda)
{
  const auto& columns = beam.liquid_columns();
  const std::size_t count {columns.size()};
  const std::vector<double> none(count, 0.0);
  std::vector<Axial> states {
    aft_is_held ? Axial {0.0, 1.0, none, none} : Axial {1.0, 0.0, none, none}};
  std::vector<std::vector<double>> conditions;
  std::vector<bool> is_wet(count, false);
  const std::vector<double> breaks {breaks_of(beam, {})};
  for (std::size_t b {0}; b < breaks.size(); ++b)
  {
    for (std::size_t c {0}; c < count; ++c)
    {
      if (columns[c].surface_station() == breaks[b])
      {
        conditions.emplace_back();
        for (Axial& state : states)
        {
          conditions.back().push_back(state.pressure_force[c]);
          state.pressure_force[c] = 0.0;
        }
        is_wet[c] = false;
      }
    }
    for (const auto& point : beam.point_masses())
    {
      if (point.station == breaks[b])
      {
        for (Axial& state : states)
        {
          state.force -= lambda * point.mass * state.u;
        }
      }
    }
    for (std::size_t c {0}; c < count; ++c)
    {
      if (columns[c].bottom_station == breaks[b])
      {
        // Without load on the bottom w = u. The new motion is a unit of w,
        // whose spring pulls the liquid aft and the wall forward.
        for (Axial& state : states)
        {
          state.w[c] = state.u;
        }
        Axial own {0.0, -columns[c].bottom_stiffness, none, none};
        own.w[c] = 1.0;
        own.pressure_force[c] = -columns[c].bottom_stiffness;
        states.push_back(own);
        is_wet[c] = true;
      }
    }
    if (b + 1 == breaks.size())
    {
      break;
    }
    const std::vector<double> cuts {
      cuts_between(beam, breaks[b], breaks[b + 1])};
    for (std::size_t part {0}; part + 1 < cuts.size(); ++part)
    {
      const Stretch stretch {
        stretch_between(beam, cuts[part], cuts[part + 1])};
      const Linear stiffness {stretch.property(&Section::axial_stiffness)};
      const Linear mass {stretch.property(&Section::mass_per_length)};
      for (Axial& state : states)
      {
        Series u {};
        Series force {};
        std::vector<Series> w(count, Series {});
        std::vector<Series> pressure(count, Series {});
        u[0] = state.u;
        force[0] = state.force;
        for (std::size_t c {0}; c < count; ++c)
        {
          w[c][0] = state.w[c];
          pressure[c][0] = state.pressure_force[c];
        }
        for (int k {0}; k < series_terms; ++k)
        {
          const std::size_t i {static_cast<std::size_t>(k)};
          // EA u' = F - 2 nu P.
          double pull {force[i]};
          for (std::size_t c {0}; c < count; ++c)
          {
            pull -= is_wet[c] ?
              2.0 * columns[c].wall_poisson_ratio * pressure[c][i] : 0.0;
          }
          const double strain {
            (pull - stiffness.slope * k * u[i]) / stiffness.at_aft};
          u[i + 1] = strain / (k + 1);
          force[i + 1] = -lambda * mass.times(u, k) / (k + 1);
          for (std::size_t c {0}; c < count; ++c)
          {
            if (is_wet[c])
            {
              const auto& column = columns[c];
              w[c][i + 1] = (2.0 * column.wall_poisson_ratio * strain -
                pressure[c][i] /
                  (column.area * column.effective_bulk_modulus)) / (k + 1);
              pressure[c][i + 1] =
                lambda * column.density * column.area * w[c][i] / (k + 1);
            }
          }
        }
        state.u = sum_at(u, stretch.length);
        state.force = sum_at(force, stretch.length);
        for (std::size_t c {0}; c < count; ++c)
        {
          state.w[c] = sum_at(w[c], stretch.length);
          state.pressure_force[c] = sum_at(pressure[c], stretch.length);
        }
      }
    }
  }
  conditions.emplace_back();
  for (const Axial& state : states)
  {
    conditions.back().push_back(fore_is_held ? state.u : state.force);
  }

  // Gauss with pivots. A motion that began after a surface has no part in it.
  double determinant {1.0};
  const std::size_t size {states.size()};
  for (auto& row : conditions)
  {
    row.resize(size, 0.0);
  }
  for (std::size_t p {0}; p < size; ++p)
  {
    std::size_t best {p};
    for (std::size_t i {p + 1}; i < size; ++i)
    {
      best = std::abs(conditions[i][p]) > std::abs(conditions[best][p]) ?
        i : best;
    }
    if (best != p)
    {
      std::swap(conditions[p], conditions[best]);
      determinant = -determinant;
    }
    determinant *= conditions[p][p];
    for (std::size_t i {p + 1}; i < size; ++i)
    {
      const double factor {conditions[i][p] / conditions[p][p]};
      for (std::size_t j {p}; j < size; ++j)
      {
        conditions[i][j] -= factor * conditions[p][j];
      }
    }
  }
  return determinant;
}

double exact_axial_lambda(
  const Beam& beam,
  const BeamModel<double>& model,
  const double estimate)
{
  return zero_below(
    [&](const double lambda)
    {
      return axial_determinant(
        beam,
        model.aft_end != EndCondition::Free,
        model.fore_end != EndCondition::Free,
        lambda);
    },
    estimate);
}

//------------------------------------------------------------------------------
// Vehicles
//------------------------------------------------------------------------------

/// The same numbers on every platform: the engine is specified by the standard,
/// its distributions are not.
class RandomNumbers
{
  public:

    explicit RandomNumbers(const std::uint64_t seed):
      engine_{seed}
    {}

    double between(const double lower, const double upper)
    {
      return lower + (upper - lower) *
        (static_cast<double>(engine_() >> 11) * 0x1.0p-53);
    }

    /// Uniform in the logarithm.
    double decades(const double lower, const double upper)
    {
      return std::pow(10.0, between(std::log10(lower), std::log10(upper)));
    }

    int integer(const int lower, const int upper)
    {
      return lower + static_cast<int>(engine_() %
        static_cast<std::uint64_t>(upper - lower + 1));
    }

  private:

    std::mt19937_64 engine_;
};

/// One to four intervals with tapers and jumps, point masses and columns
/// anywhere, all scales random.
Beam random_vehicle(RandomNumbers& random)
{
  const double length {random.decades(0.3, 200.0)};
  const double aft {random.between(-1.0, 1.0) * length};
  const double stiffness {random.decades(1.0e-2, 1.0e9)};
  const double mass {random.decades(1.0e-2, 1.0e5)};
  const double shear {random.decades(100.0, 3000.0)};
  const double stretch {random.decades(50.0, 1000.0)};
  const auto section = [&]() -> Section
  {
    const double m {mass * random.between(0.2, 1.0)};
    return Section {
      stiffness * random.between(0.2, 1.0),
      stiffness / (length * length) * shear * random.between(0.2, 1.0),
      stiffness / (length * length) * stretch * random.between(0.2, 1.0),
      stiffness * random.between(0.2, 1.0),
      m,
      m * length * length * random.between(0.0, 0.003)};
  };
  const int intervals {random.integer(1, 4)};
  std::vector<double> ends {0.0, 1.0};
  for (int i {1}; i < intervals; ++i)
  {
    ends.push_back((i + random.between(-0.3, 0.3)) / intervals);
  }
  std::sort(ends.begin(), ends.end());
  std::vector<BeamStation<double>> rows;
  for (std::size_t i {0}; i < ends.size(); ++i)
  {
    const double station {aft + length * ends[i]};
    rows.push_back({station, section()});
    if (i > 0 && i + 1 < ends.size() && random.integer(0, 1) == 1)
    {
      rows.push_back({station, section()});
    }
  }
  std::vector<PointMass<double>> points;
  for (int i {random.integer(0, 3)}; i > 0; --i)
  {
    const double m {mass * length * random.between(0.0, 0.5)};
    points.push_back({
      aft + length * random.between(0.02, 0.98),
      m,
      m * length * length * random.between(0.0, 0.003),
      m * length * length * random.between(0.0, 0.003)});
  }
  if (random.integer(0, 1) == 1)
  {
    points.push_back({
      aft, mass * length * 0.2, 0.0, mass * length * length * length * 1.0e-4});
  }
  std::vector<LiquidColumn<double>> columns;
  for (int i {random.integer(0, 2)}; i > 0; --i)
  {
    const double bottom {random.between(0.02, 0.6)};
    const double height {random.between(0.1, 0.95 - bottom)};
    const double area {length * length * random.decades(1.0e-4, 1.0e-2)};
    columns.push_back({
      aft + length * bottom,
      length * height,
      area,
      mass * random.between(0.5, 5.0) / area,
      stiffness / (length * length) * random.decades(20.0, 1000.0) / area,
      random.between(0.0, 0.5),
      stiffness / (length * length * length) * random.decades(50.0, 5000.0)});
  }
  return Beam {rows, points, columns};
}

BeamModel<double> model_of(
  const BeamTheory theory,
  const EndCondition aft_end,
  const EndCondition fore_end,
  const double maximum_element_length)
{
  return BeamModel<double> {theory, aft_end, fore_end, maximum_element_length};
}

double square(const double x)
{
  return x * x;
}

/// All ones but for shear: J = 0 and kappa G A as given.
Section unit_section(const double shear_stiffness)
{
  return Section {1.0, shear_stiffness, 1.0, 1.0, 1.0, 0.0};
}

Beam uniform_beam(const Section& section, const double length)
{
  return Beam {{{0.0, section}, {length, section}}, {}, {}};
}

template <typename Function>
void expect_refused(
  Function&& build,
  const StructuralModesError error,
  const std::optional<std::size_t> index = std::nullopt)
{
  try
  {
    build();
    ADD_FAILURE() << "not refused: " << name_of(error);
  }
  catch (const StructuralModesException& refusal)
  {
    EXPECT_EQ(refusal.error(), error) << refusal.what();
    EXPECT_EQ(refusal.index(), index) << refusal.what();
  }
}

/// The integral of f over the vehicle: Gauss with four points on `parts` equal
/// parts between every two breaks.
template <typename Function>
double integral(const Beam& beam, const int parts, Function&& f)
{
  const double a {std::sqrt(3.0 / 7.0 + 2.0 / 7.0 * std::sqrt(6.0 / 5.0))};
  const double b {std::sqrt(3.0 / 7.0 - 2.0 / 7.0 * std::sqrt(6.0 / 5.0))};
  const double at_a {(18.0 - std::sqrt(30.0)) / 72.0};
  const double at_b {(18.0 + std::sqrt(30.0)) / 72.0};
  const std::vector<double> breaks {breaks_of(beam, {})};
  double sum {0.0};
  for (std::size_t i {0}; i + 1 < breaks.size(); ++i)
  {
    const double width {(breaks[i + 1] - breaks[i]) / parts};
    for (int part {0}; part < parts; ++part)
    {
      const double middle {breaks[i] + (part + 0.5) * width};
      sum += width * (
        at_a * (f(middle - 0.5 * a * width) + f(middle + 0.5 * a * width)) +
        at_b * (f(middle - 0.5 * b * width) + f(middle + 0.5 * b * width)));
    }
  }
  return sum;
}

} // namespace

//------------------------------------------------------------------------------
// Bending
//------------------------------------------------------------------------------

TEST(StructuralModesTests, AUniformFreeBeamHasTheClosedFormShapes)
{
  // phi = cosh kx + cos kx - s (sinh kx + sin kx), of mean square 1.
  const double length {2.5};
  Section section {unit_section(1.0)};
  section.bending_stiffness = 7.0;
  section.mass_per_length = 0.3;
  const BendingModes<double> modes {
    uniform_beam(section, length),
    model_of(BeamTheory::EulerBernoulli, EndCondition::Free, EndCondition::Free,
      length / 40.0),
    3};
  // The zeros of cosh b cos b = 1: note, equation (13).
  const std::array<double, 3> zeros {4.730040745, 7.853204624, 10.99560784};
  for (std::size_t i {0}; i < zeros.size(); ++i)
  {
    const double k {zeros[i] / length};
    const double s {(std::cosh(zeros[i]) - std::cos(zeros[i])) /
      (std::sinh(zeros[i]) - std::sin(zeros[i]))};
    const double scale {1.0 / std::sqrt(0.3 * length)};
    // Largest errors of the Hermite cubic through exact nodal values, l^4/384
    // and l^3 / (72 sqrt 3) times the fourth derivative, at most 2 k^4 scale.
    const double step {zeros[i] / 40.0};
    const double tolerance {std::pow(step, 4) / 384.0 * 2.0 * scale};
    const double slope_tolerance {
      k * std::pow(step, 3) / (72.0 * std::sqrt(3.0)) * 2.0 * scale};
    EXPECT_NEAR(
      modes.angular_frequencies()[i] / (k * k * std::sqrt(7.0 / 0.3)), 1.0,
      std::pow(zeros[i] / 40.0, 4) / 1440.0 * 1.05);
    for (const double xi : {0.0, 0.11, 0.224, 0.5, 0.77, 1.0})
    {
      const double x {xi * length};
      const double shape {std::cosh(k * x) + std::cos(k * x) -
        s * (std::sinh(k * x) + std::sin(k * x))};
      const double slope {k * (std::sinh(k * x) - std::sin(k * x) -
        s * (std::cosh(k * x) + std::cos(k * x)))};
      EXPECT_NEAR(modes.displacement(i, x), scale * shape, 1.1 * tolerance);
      EXPECT_NEAR(modes.slope(i, x), scale * slope, 1.1 * slope_tolerance);
      EXPECT_EQ(modes.slope(i, x), modes.rotation(i, x));
    }
  }
}

TEST(StructuralModesTests, TheFrequencyErrorIsThatOfTheProjectionOnTheElement)
{
  // Equation (22) for the wave v = A sin kx, psi = B cos kx that fits between
  // two pins, whose lambda is the lower zero of a quadratic.
  const double shear {60.0};
  const double inertia {0.004};
  Section section {unit_section(shear)};
  section.rotary_inertia_per_length = inertia;
  const int elements {16};
  const BendingModes<double> modes {
    uniform_beam(section, 1.0),
    model_of(BeamTheory::Timoshenko, EndCondition::Pinned, EndCondition::Pinned,
      1.0 / elements),
    3};
  for (int n {1}; n <= 3; ++n)
  {
    const double k {n * pi};
    // (S k^2 - m w^2)(EI k^2 + S - J w^2) = (S k)^2 with EI = m = 1.
    const double b {shear * k * k * inertia + k * k + shear};
    const double lambda {
      (b - std::sqrt(b * b - 4.0 * inertia * shear * square(k * k))) /
        (2.0 * inertia)};
    const double ratio {(shear * k * k - lambda) / (shear * k)};
    // m A^2 / 2 + J B^2 / 2 = 1.
    const double a {std::sqrt(2.0 / (1.0 + inertia * ratio * ratio))};
    const double rotation {ratio * a};
    const double strain {k * a - rotation};
    const double predicted {std::pow(1.0 / elements, 4) / 720.0 * 0.5 *
      (square(k * k * k * rotation) + shear * square(k * k * strain))};
    const double error {
      square(modes.angular_frequencies()[static_cast<std::size_t>(n - 1)]) -
        lambda};
    EXPECT_NEAR(error / predicted, 1.0, 0.01 * n * n);
  }
}

TEST(StructuralModesTests, RandomVehiclesBendJustAboveTheirExactFrequencies)
{
  RandomNumbers random {20261226};
  const std::array<EndCondition, 3> ends {
    EndCondition::Free, EndCondition::Pinned, EndCondition::Clamped};
  double worst {0.0};
  for (int vehicle {0}; vehicle < 40; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const BeamTheory theory {vehicle % 4 == 0 ?
      BeamTheory::EulerBernoulli : BeamTheory::Timoshenko};
    const bool is_free {vehicle % 2 == 1};
    const auto model = [&](const int elements)
    {
      return model_of(
        theory,
        is_free ? EndCondition::Free : ends[static_cast<std::size_t>(
          vehicle / 2 % 3)],
        is_free ? EndCondition::Free : ends[static_cast<std::size_t>(
          vehicle / 6 % 3)],
        beam.length() / elements);
    };
    const BendingModes<double> coarse {beam, model(8), 3};
    const BendingModes<double> fine {beam, model(24), 3};
    for (std::size_t i {0}; i < 3; ++i)
    {
      const double lambda {square(fine.angular_frequencies()[i])};
      const double exact {exact_lambda(beam, model(24), {}, lambda)};
      const double error {lambda / exact - 1.0};
      // Rayleigh and Ritz, and every element of the coarse mesh is divided.
      EXPECT_GE(error, -1.0e-10) << vehicle << " " << i;
      EXPECT_GE(square(coarse.angular_frequencies()[i]), lambda);
      worst = std::max(worst, error);
    }
  }
  // Tapers of five to one in a quarter of the length: a median of 1e-5.
  EXPECT_LT(worst, 5.0e-4);
  RecordProperty("worst", std::to_string(worst));
}

TEST(StructuralModesTests, ShapesOfRandomVehiclesSolveTheExactEquations)
{
  RandomNumbers random {5};
  for (int vehicle {0}; vehicle < 12; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const auto model = BeamModel<double>::in_flight(beam.length() / 40.0);
    const BendingModes<double> modes {beam, model, 2};
    std::vector<double> stations;
    for (const double xi : {0.0, 0.13, 0.31, 0.52, 0.68, 0.87})
    {
      stations.push_back(beam.aft_station() + xi * beam.length());
    }
    for (std::size_t i {0}; i < 2; ++i)
    {
      const double lambda {
        exact_lambda(beam, model, {}, square(modes.angular_frequencies()[i]))};
      const auto start = starts(EndCondition::Free, 0.0);
      const auto shift = march(
        beam, model.theory, {}, lambda, start[0], stations);
      const auto turn = march(
        beam, model.theory, {}, lambda, start[1], stations);
      const double angle {-shift.back().moment / turn.back().moment};
      const double scale {modes.displacement(i, stations[0])};
      for (std::size_t j {0}; j < stations.size(); ++j)
      {
        const double x {stations[j]};
        EXPECT_NEAR(
          modes.displacement(i, x) / scale, shift[j].v + angle * turn[j].v,
          3.0e-4) << vehicle << " " << i << " " << j;
        const double psi {
          (shift[j].psi + angle * turn[j].psi) * beam.length()};
        const double slope {
          (shift[j].slope + angle * turn[j].slope) * beam.length()};
        EXPECT_NEAR(modes.rotation(i, x) / scale * beam.length(), psi,
          1.0e-3 * (1.0 + std::abs(psi)));
        EXPECT_NEAR(modes.slope(i, x) / scale * beam.length(), slope,
          3.0e-3 * (1.0 + std::abs(slope)));
      }
    }
  }
}

TEST(StructuralModesTests, AnAddedMassLowersTheFrequencyByItsOwnMotion)
{
  // First-order perturbation of the exact frequency: d lambda / dM = -lambda
  // phi(x)^2 and d lambda / dI = -lambda psi(x)^2. Only shapes of unit modal
  // mass can satisfy it.
  RandomNumbers random {77};
  for (int vehicle {0}; vehicle < 6; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const auto model = BeamModel<double>::in_flight(beam.length() / 40.0);
    const BendingModes<double> modes {beam, model, 2};
    const double x {
      beam.aft_station() + beam.length() * random.between(0.1, 0.9)};
    const double step {1.0e-4 * beam.total_mass()};
    const auto with = [&](const double mass, const double inertia)
    {
      std::vector<PointMass<double>> points {beam.point_masses()};
      points.push_back({x, mass, inertia, 0.0});
      return Beam {beam.stations(), points, beam.liquid_columns()};
    };
    for (std::size_t i {0}; i < 2; ++i)
    {
      const double lambda {square(modes.angular_frequencies()[i])};
      const double exact {exact_lambda(beam, model, {}, lambda)};
      const double inertia {step * square(0.1 * beam.length())};
      const double by_mass {
        exact_lambda(with(step, 0.0), model, {}, lambda) - exact};
      const double by_inertia {
        exact_lambda(with(0.0, inertia), model, {}, lambda) - exact};
      const double scale {step * lambda / beam.total_mass()};
      EXPECT_NEAR(by_mass / scale, -square(modes.displacement(i, x)) *
        beam.total_mass(), 5.0e-3 * (1.0 - by_mass / scale));
      EXPECT_NEAR(by_inertia / scale, -square(modes.rotation(i, x)) *
        beam.total_mass() * square(0.1 * beam.length()),
        5.0e-3 * (1.0 - by_inertia / scale));
    }
  }
}

TEST(StructuralModesTests, AllModesTogetherGiveTheStaticFlexibility)
{
  // A unit force at one end of a free uniform beam moves the other end, without
  // the rigid part, by the integral of M_1 M_2 / EI + Q_1 Q_2 / S, where M_i
  // and Q_i belong to a unit force at end i and the inertia that balances it.
  // The element sees only the part of M and Q that is linear in it, so what it
  // misses is known too: with P_2 and P_3 the amplitudes f'' l^2 / 12 and f'''
  // l^3 / 120, of mean square 1/5 and 1/7.
  const double length {3.0};
  const double shear {5.0};
  const double mass {1.3};
  const double inertia {0.2};
  constexpr int elements {4};
  Section section {unit_section(shear)};
  section.bending_stiffness = 2.0;
  section.mass_per_length = mass;
  section.rotary_inertia_per_length = inertia;

  using Polynomial = std::array<double, 4>;
  // Q' = m (a + alpha (x - l/2)) and M' = J alpha - Q.
  const auto force_at = [&](const bool is_at_nose)
  {
    const double arm {is_at_nose ? 0.5 * length : -0.5 * length};
    const double a {1.0 / (mass * length)};
    const double alpha {
      arm / (mass * std::pow(length, 3) / 12.0 + inertia * length)};
    const double at_aft {is_at_nose ? 0.0 : -1.0};
    const Polynomial q {
      at_aft, mass * (a - 0.5 * alpha * length), 0.5 * mass * alpha, 0.0};
    const Polynomial m {
      0.0, inertia * alpha - q[0], -0.5 * q[1], -q[2] / 3.0};
    return std::pair {m, q};
  };
  const auto product = [&](const Polynomial& f, const Polynomial& g)
  {
    double exact {0.0};
    for (std::size_t i {0}; i < 4; ++i)
    {
      for (std::size_t j {0}; j < 4; ++j)
      {
        const double power {static_cast<double>(i + j + 1)};
        exact += f[i] * g[j] * std::pow(length, power) / power;
      }
    }
    const double l {length / elements};
    double missed {0.0};
    for (int e {0}; e < elements; ++e)
    {
      const double x {(e + 0.5) * l};
      missed += l * (2.0 * f[2] + 6.0 * f[3] * x) *
        (2.0 * g[2] + 6.0 * g[3] * x) * std::pow(l, 4) / 720.0;
      missed += l * 36.0 * f[3] * g[3] * std::pow(l, 6) / (14400.0 * 7.0);
    }
    return exact - missed;
  };

  // Two values of every node and of every element less two rigid motions.
  constexpr std::size_t count {4 * elements};
  const BendingModes<double> modes {
    uniform_beam(section, length),
    BeamModel<double>::in_flight(length / elements),
    count};
  const auto [moment_aft, force_aft] = force_at(false);
  const auto [moment_nose, force_nose] = force_at(true);
  double aft_to_aft {0.0};
  double aft_to_nose {0.0};
  for (std::size_t i {0}; i < count; ++i)
  {
    const double aft {modes.displacement(i, 0.0)};
    const double lambda {square(modes.angular_frequencies()[i])};
    aft_to_aft += aft * aft / lambda;
    aft_to_nose += aft * modes.displacement(i, length) / lambda;
  }
  EXPECT_NEAR(
    aft_to_aft,
    product(moment_aft, moment_aft) / 2.0 +
      product(force_aft, force_aft) / shear, 1.0e-12);
  EXPECT_NEAR(
    aft_to_nose,
    product(moment_aft, moment_nose) / 2.0 +
      product(force_aft, force_nose) / shear, 1.0e-12);
}

TEST(StructuralModesTests, AVehicleSeenFromTheNoseIsTheSameVehicle)
{
  RandomNumbers random {31};
  for (int vehicle {0}; vehicle < 5; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    std::vector<BeamStation<double>> stations;
    for (auto row = beam.stations().rbegin(); row != beam.stations().rend();
      ++row)
    {
      stations.push_back({-row->station, row->section});
    }
    std::vector<PointMass<double>> points {beam.point_masses()};
    for (auto& point : points)
    {
      point.station = -point.station;
    }
    std::vector<LiquidColumn<double>> columns {beam.liquid_columns()};
    for (auto& column : columns)
    {
      column.bottom_station = -column.surface_station();
    }
    const Beam mirrored {stations, points, columns};
    const auto model = BeamModel<double>::in_flight(beam.length() / 10.0);
    const BendingModes<double> modes {beam, model, 3};
    const BendingModes<double> seen {mirrored, model, 3};
    const TorsionalModes<double> twist {beam, model, 2};
    const TorsionalModes<double> twist_seen {mirrored, model, 2};
    for (std::size_t i {0}; i < 3; ++i)
    {
      EXPECT_NEAR(
        modes.angular_frequencies()[i] / seen.angular_frequencies()[i], 1.0,
        1.0e-9);
      const double x {beam.aft_station() + 0.37 * beam.length()};
      const double scale {1.0 / std::sqrt(beam.total_mass())};
      const double parity {modes.displacement(i, beam.fore_station()) *
        seen.displacement(i, -beam.fore_station()) > 0.0 ? 1.0 : -1.0};
      EXPECT_NEAR(
        modes.displacement(i, x), parity * seen.displacement(i, -x),
        1.0e-8 * scale);
      EXPECT_NEAR(
        modes.rotation(i, x), -parity * seen.rotation(i, -x),
        1.0e-7 * scale / beam.length());
    }
    for (std::size_t i {0}; i < 2; ++i)
    {
      EXPECT_NEAR(
        twist.angular_frequencies()[i] / twist_seen.angular_frequencies()[i],
        1.0, 1.0e-10);
    }
  }
}

TEST(StructuralModesTests, TheSignIsThatOfTheFirstValueAboveTheNoise)
{
  // An engine 10^10 times as heavy as the beam hardly moves, and against the
  // beam. The next value from the aft end is the turn of the section there.
  const Section section {unit_section(100.0)};
  const Beam beam {
    {{0.0, section}, {1.0, section}}, {{0.0, 1.0e10, 0.0, 0.0}}, {}};
  const BendingModes<double> modes {
    beam,
    model_of(
      BeamTheory::EulerBernoulli, EndCondition::Free, EndCondition::Free, 0.1),
    2};
  for (std::size_t i {0}; i < 2; ++i)
  {
    EXPECT_LT(modes.displacement(i, 0.0), 0.0);
    EXPECT_GT(modes.displacement(i, 0.0), -1.0e-9);
    EXPECT_GT(modes.rotation(i, 0.0), 1.0);
  }
}

TEST(StructuralModesTests, AnOddModeOfASymmetricVehicleIsThatOfItsPinnedHalf)
{
  // In an odd mode v = 0 and M = 0 in the middle: a pin. The bar and the shaft
  // are held there, which for the shaft takes a clamp.
  const Section root {2.0, 90.0, 60.0, 1.4, 3.0, 0.02};
  const Section tip {0.7, 40.0, 30.0, 0.6, 1.0, 0.01};
  const PointMass<double> aft {-0.6, 0.4, 0.002, 0.003};
  const PointMass<double> fore {0.6, 0.4, 0.002, 0.003};
  const Beam whole {
    {{-1.0, tip}, {0.0, root}, {1.0, tip}}, {aft, fore}, {}};
  const Beam half {{{0.0, root}, {1.0, tip}}, {fore}, {}};
  const auto free = BeamModel<double>::in_flight(0.05);
  auto held = free;
  held.aft_end = EndCondition::Pinned;
  const auto omega = BendingModes<double> {whole, free, 4}
    .angular_frequencies();
  const auto odd = BendingModes<double> {half, held, 2}.angular_frequencies();
  EXPECT_NEAR(omega[1] / odd[0], 1.0, 1.0e-10);
  EXPECT_NEAR(omega[3] / odd[1], 1.0, 1.0e-10);
  EXPECT_NEAR(
    AxialModes<double>(whole, free, 1).angular_frequencies()[0] /
      AxialModes<double>(half, held, 1).angular_frequencies()[0],
    1.0, 1.0e-10);
  held.aft_end = EndCondition::Clamped;
  EXPECT_NEAR(
    TorsionalModes<double>(whole, free, 1).angular_frequencies()[0] /
      TorsionalModes<double>(half, held, 1).angular_frequencies()[0],
    1.0, 1.0e-10);
}

//------------------------------------------------------------------------------
// Axial load
//------------------------------------------------------------------------------

/// Gravity or thrust with two forces along the vehicle.
static AxialLoad<double> random_load(RandomNumbers& random, const Beam& beam)
{
  AxialLoad<double> load {random.between(5.0, 30.0), {}};
  const double weight {load.acceleration * beam.total_mass()};
  for (int i {0}; i < 2; ++i)
  {
    load.forces.push_back({
      beam.aft_station() + beam.length() * random.between(0.1, 1.0),
      weight * random.between(-0.4, 0.2)});
  }
  return load;
}

TEST(StructuralModesTests, TheCompressionBalancesEverythingAhead)
{
  RandomNumbers random {8};
  for (int vehicle {0}; vehicle < 20; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const AxialLoad<double> load {random_load(random, beam)};
    const double weight {load.acceleration * beam.total_mass()};
    EXPECT_EQ(load.compression(beam, beam.fore_station()), 0.0);
    EXPECT_NEAR(
      load.compression(beam, beam.aft_station()),
      compression_at_aft_end(beam, {load, 1.0, 0.0}), 1.0e-13 * weight);
    EXPECT_NEAR(
      beam.total_mass(),
      beam.mass_ahead(beam.aft_station() - 1.0e-9 * beam.length()),
      1.0e-8 * beam.total_mass());
    // The section between two stations pushes with its mass less its forces.
    const double a {beam.aft_station() + 0.21 * beam.length()};
    const double b {beam.aft_station() + 0.74 * beam.length()};
    double expected {load.acceleration * integral(beam, 400, [&](double x)
    {
      return x > a && x < b ?
        stretch_between(beam, x, x).at_aft.mass_per_length +
          beam.liquid_mass_per_length(x) : 0.0;
    })};
    for (const auto& point : beam.point_masses())
    {
      expected += point.station > a && point.station <= b ?
        load.acceleration * point.mass : 0.0;
    }
    for (const auto& force : load.forces)
    {
      expected -= force.station > a && force.station <= b ? force.force : 0.0;
    }
    EXPECT_NEAR(
      load.compression(beam, a) - load.compression(beam, b), expected,
      5.0e-3 * weight);
  }
}

TEST(StructuralModesTests, ALoadSoftensAHeldVehicleByItsGeometricStiffness)
{
  // d lambda_i / df = -(K_N)_ii at f = 0, with the exact lambda of the loaded
  // vehicle on the left: masses, liquid, shear and forces of fixed direction.
  RandomNumbers random {13};
  for (int vehicle {0}; vehicle < 8; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const auto model = model_of(
      vehicle % 2 == 0 ? BeamTheory::Timoshenko : BeamTheory::EulerBernoulli,
      EndCondition::Clamped, EndCondition::Free, beam.length() / 40.0);
    const BendingModes<double> modes {beam, model, 2};
    const AxialLoad<double> load {random_load(random, beam)};
    const Matrix softening {modes.geometric_stiffness(beam, load)};
    for (std::size_t i {0}; i < 2; ++i)
    {
      const double lambda {square(modes.angular_frequencies()[i])};
      const double factor {
        1.0e-4 * lambda / std::abs(softening.get(i, i))};
      const auto at = [&](const double f)
      {
        // The estimate lies above the zero whatever the sign of the load.
        return exact_lambda(
          beam, model, {load, f, 0.0}, lambda * (1.0 + 3.0e-4));
      };
      EXPECT_NEAR(
        (at(factor) - at(-factor)) / (2.0 * factor * softening.get(i, i)),
        -1.0, 2.0e-3) << vehicle << " " << i;
    }
  }
}

TEST(StructuralModesTests, EveryMassSoftensTheShapesByItsOwnShare)
{
  // Equation (41) is a sum over masses, also over those that the modes know
  // nothing of: a payload where they have no node, and ballast in a part of the
  // wall that their table does not name.
  const Section section {unit_section(80.0)};
  const Beam beam {uniform_beam(section, 1.0)};
  const BendingModes<double> modes {
    beam, BeamModel<double>::in_flight(0.25), 3};
  const auto load = AxialLoad<double>::from_acceleration(9.0);
  const Matrix bare {modes.geometric_stiffness(beam, load)};

  const Beam with_payload {beam.stations(), {{0.57, 0.4, 0.0, 0.0}}, {}};
  const Matrix payload {modes.geometric_stiffness(with_payload, load)};
  Section heavy {section};
  heavy.mass_per_length = 3.0;
  const Beam with_ballast {
    {{0.0, section}, {0.3, section}, {0.3, heavy}, {0.6, heavy}, {0.6, section},
      {1.0, section}}, {}, {}};
  const Matrix ballast {modes.geometric_stiffness(with_ballast, load)};
  for (std::size_t i {0}; i < 3; ++i)
  {
    for (std::size_t j {0}; j < 3; ++j)
    {
      const double scale {bare.get(2, 2)};
      EXPECT_NEAR(
        payload.get(i, j) - bare.get(i, j),
        9.0 * 0.4 * modes.slope_products(0.0, 0.57).get(i, j), 1.0e-13 * scale);
      const double share {integral(with_ballast, 60, [&](const double x)
      {
        return x > 0.3 && x < 0.6 ?
          2.0 * modes.slope_products(0.0, x).get(i, j) : 0.0;
      })};
      EXPECT_NEAR(
        ballast.get(i, j) - bare.get(i, j), 9.0 * share, 1.0e-10 * scale);
    }
  }
}

TEST(StructuralModesTests, AThrustThatTurnsWithTheMountAddsItsOwnTerm)
{
  // The same for a vehicle in flight, equation (43): the thrust pushes at the
  // aft end along the section there and accelerates the whole vehicle.
  RandomNumbers random {41};
  for (int vehicle {0}; vehicle < 8; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const auto model = BeamModel<double>::in_flight(beam.length() / 40.0);
    const BendingModes<double> modes {beam, model, 2};
    for (std::size_t i {0}; i < 2; ++i)
    {
      const double lambda {square(modes.angular_frequencies()[i])};
      const double thrust {1.0e-4 * lambda * beam.total_mass() * beam.length()};
      const auto load = AxialLoad<double>::from_acceleration(
        thrust / beam.total_mass());
      const double expected {
        modes.geometric_stiffness(beam, load).get(i, i) +
          thrust * modes.displacement(i, beam.aft_station()) *
            modes.rotation(i, beam.aft_station())};
      const auto at = [&](const double sign)
      {
        return exact_lambda(
          beam, model, {load, sign, sign * thrust}, lambda * (1.0 + 1.0e-2));
      };
      // Both terms are of the order thrust phi psi; so is the tolerance.
      const double scale {modes.geometric_stiffness(beam, load).get(i, i)};
      EXPECT_NEAR(
        0.5 * (at(1.0) - at(-1.0)) / scale, -expected / scale, 3.0e-3)
        << vehicle << " " << i;
    }
  }
}

TEST(StructuralModesTests, TheCriticalLoadHoldsTheExactBeamBent)
{
  // At lambda = 0 the lateral force V is constant. A free beam has V = 0, so
  // what is left of its conditions is no moment at the nose.
  RandomNumbers random {99};
  const std::array<std::pair<EndCondition, EndCondition>, 5> ends {{
    {EndCondition::Free, EndCondition::Free},
    {EndCondition::Clamped, EndCondition::Free},
    {EndCondition::Pinned, EndCondition::Free},
    {EndCondition::Pinned, EndCondition::Pinned},
    {EndCondition::Free, EndCondition::Clamped}}};
  for (std::size_t vehicle {0}; vehicle < 15; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const auto model = model_of(
      vehicle % 3 == 0 ? BeamTheory::EulerBernoulli : BeamTheory::Timoshenko,
      ends[vehicle % 5].first, ends[vehicle % 5].second, beam.length() / 30.0);
    const AxialLoad<double> load {random_load(random, beam)};
    const auto factor = critical_load_factor(beam, model, load);
    ASSERT_TRUE(factor.has_value());
    const bool can_turn {vehicle % 5 == 0 || vehicle % 5 == 2};
    const auto condition = [&](const double f)
    {
      const Loading loading {load, f, 0.0};
      return can_turn ?
        march(beam, model.theory, loading, 0.0, {0.0, 1.0, 0.0, 0.0, 0.0}, {})
          .back().moment :
        lateral_determinant(beam, model, loading, 0.0);
    };
    // Rayleigh and Ritz again: the exact factor is below, and none is lower.
    const double exact {zero_below(condition, *factor)};
    EXPECT_NEAR(*factor / exact, 1.0, 1.0e-4) << vehicle;
    const double small {condition(1.0e-3 * exact)};
    for (int i {1}; i < 50; ++i)
    {
      EXPECT_GT(condition(0.02 * i * exact) * small, 0.0) << vehicle;
    }
    // Linear in the load.
    AxialLoad<double> double_load {load};
    double_load.acceleration *= 2.0;
    for (auto& force : double_load.forces)
    {
      force.force *= 2.0;
    }
    EXPECT_NEAR(
      *critical_load_factor(beam, model, double_load) / *factor, 0.5, 1.0e-9);
  }
}

TEST(StructuralModesTests, AVehicleInNetTensionBucklesWhereItIsCompressed)
{
  // The weight is held up by a pull ahead of it, so that the integral of N is
  // negative and the rigid rotation has a negative load factor.
  RandomNumbers random {17};
  for (int vehicle {0}; vehicle < 5; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const double weight {10.0 * beam.total_mass()};
    const AxialLoad<double> load {
      10.0, {{beam.aft_station() + 0.55 * beam.length(), 2.0 * weight}}};
    EXPECT_LT(integral(beam, 200, [&](const double x)
    {
      return load.compression(beam, x);
    }), 0.0);
    const auto model = BeamModel<double>::in_flight(beam.length() / 30.0);
    const auto factor = critical_load_factor(beam, model, load);
    ASSERT_TRUE(factor.has_value());
    const auto condition = [&](const double f)
    {
      return march(beam, model.theory, {load, f, 0.0}, 0.0,
        {0.0, 1.0, 0.0, 0.0, 0.0}, {}).back().moment;
    };
    const double exact {zero_below(condition, *factor)};
    EXPECT_NEAR(*factor / exact, 1.0, 1.0e-3) << vehicle;
    const double small {condition(1.0e-3 * exact)};
    for (int i {1}; i < 50; ++i)
    {
      EXPECT_GT(condition(0.02 * i * exact) * small, 0.0) << vehicle;
    }
  }
}

TEST(StructuralModesTests, ABeamThatNothingCompressesNeverBuckles)
{
  const Beam beam {uniform_beam(unit_section(100.0), 1.0)};
  const auto clamped = model_of(
    BeamTheory::Timoshenko, EndCondition::Clamped, EndCondition::Free, 0.25);
  const auto flying = BeamModel<double>::in_flight(0.25);
  const auto none = AxialLoad<double>::from_acceleration(0.0);
  const auto hanging = AxialLoad<double>::from_acceleration(-9.8);
  for (const auto& model : {clamped, flying})
  {
    EXPECT_FALSE(critical_load_factor(beam, model, none).has_value());
    EXPECT_FALSE(critical_load_factor(beam, model, hanging).has_value());
  }
  // Nor does the rounding of any mesh make it.
  const Section heavy {2.0, 50.0, 30.0, 1.0, 3.0, 0.0};
  const Beam rope {uniform_beam(heavy, 2.0)};
  for (int elements {1}; elements <= 24; ++elements)
  {
    for (const auto end : {
      EndCondition::Free, EndCondition::Pinned, EndCondition::Clamped})
    {
      const auto model = model_of(
        BeamTheory::Timoshenko, EndCondition::Free, end, 2.0 / elements);
      EXPECT_FALSE(critical_load_factor(rope, model, hanging).has_value())
        << elements;
    }
  }

  // In tension over most of its length and compressed at the end, a free beam
  // buckles at the factor that the exact equation gives.
  const AxialLoad<double> mixed {10.0, {{0.3, 14.0}}};
  const auto fine = BeamModel<double>::in_flight(0.02);
  const auto factor = critical_load_factor(beam, fine, mixed);
  ASSERT_TRUE(factor.has_value());
  EXPECT_LT(mixed.compression(beam, 0.1), 0.0);
  const double exact {zero_below([&](const double f)
  {
    return march(beam, fine.theory, {mixed, f, 0.0}, 0.0,
      {0.0, 1.0, 0.0, 0.0, 0.0}, {}).back().moment;
  }, *factor)};
  EXPECT_NEAR(*factor / exact, 1.0, 1.0e-5);
}

//------------------------------------------------------------------------------
// Along the axis and about it
//------------------------------------------------------------------------------

TEST(StructuralModesTests, WallAndLiquidRingJustAboveTheirExactFrequencies)
{
  RandomNumbers random {977};
  double worst {0.0};
  for (int vehicle {0}; vehicle < 40; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    const auto model = model_of(
      BeamTheory::Timoshenko,
      vehicle % 4 == 3 ? EndCondition::Pinned : EndCondition::Free,
      vehicle % 5 == 4 ? EndCondition::Clamped : EndCondition::Free,
      beam.length() / 30.0);
    const AxialModes<double> modes {beam, model, 3};
    for (std::size_t i {0}; i < 3; ++i)
    {
      const double lambda {square(modes.angular_frequencies()[i])};
      const double error {
        lambda / exact_axial_lambda(beam, model, lambda) - 1.0};
      EXPECT_GE(error, -1.0e-10) << vehicle << " " << i;
      worst = std::max(worst, error);
    }
  }
  EXPECT_LT(worst, 5.0e-4);
  RecordProperty("worst", std::to_string(worst));
}

TEST(StructuralModesTests, WallAndLiquidMoveAsTheirFrequencyAsks)
{
  // Perturbations of the exact frequency again: a mass on the wall, the density
  // of the liquid and the spring of the bottom.
  RandomNumbers random {4};
  int vehicles {0};
  while (vehicles < 6)
  {
    const Beam beam {random_vehicle(random)};
    if (beam.liquid_columns().empty())
    {
      continue;
    }
    ++vehicles;
    const auto model = BeamModel<double>::in_flight(beam.length() / 24.0);
    const AxialModes<double> modes {beam, model, 2};
    const LiquidColumn<double> liquid {beam.liquid_columns()[0]};
    const double x {beam.aft_station() + 0.43 * beam.length()};
    for (std::size_t i {0}; i < 2; ++i)
    {
      const double lambda {square(modes.angular_frequencies()[i])};
      // Only a start for the search, which needs it above the exact value and
      // within 2 % of it.
      const auto coarse = BeamModel<double>::in_flight(beam.length() / 12.0);
      const auto change = [&](
        const double mass, const double density, const double spring)
      {
        const auto at = [&](const double sign)
        {
          std::vector<PointMass<double>> points {beam.point_masses()};
          // A base mass, so that the change may be negative.
          points.push_back(
            {x, beam.total_mass() * (1.0e-2 + sign * mass), 0.0, 0.0});
          std::vector<LiquidColumn<double>> columns {beam.liquid_columns()};
          columns[0].density *= 1.0 + sign * density;
          columns[0].bottom_stiffness *= 1.0 + sign * spring;
          const Beam changed {beam.stations(), points, columns};
          const AxialModes<double> estimate {changed, coarse, i + 1};
          return exact_axial_lambda(
            changed, model, square(estimate.angular_frequencies()[i]));
        };
        return 0.5 * (at(1.0) - at(-1.0)) / lambda;
      };
      std::vector<PointMass<double>> points {beam.point_masses()};
      points.push_back({x, beam.total_mass() * 1.0e-2, 0.0, 0.0});
      const Beam base {beam.stations(), points, beam.liquid_columns()};
      const AxialModes<double> shapes {base, model, 2};
      const double step {1.0e-3};
      const double kinetic {-liquid.mass_per_length() * integral(base, 60,
        [&](const double at)
        {
          return at > liquid.bottom_station && at < liquid.surface_station() ?
            square(shapes.liquid_displacement(i, 0, at)) : 0.0;
        })};
      const double bottom {liquid.bottom_station};
      const double strain {liquid.bottom_stiffness * square(
        shapes.liquid_displacement(i, 0, bottom) -
          shapes.displacement(i, bottom)) /
        square(shapes.angular_frequencies()[i])};
      EXPECT_NEAR(
        change(step, 0.0, 0.0) / step,
        -square(shapes.displacement(i, x)) * beam.total_mass(), 0.03);
      EXPECT_NEAR(change(0.0, step, 0.0) / step, kinetic, 2.0e-2);
      EXPECT_NEAR(change(0.0, 0.0, step) / step, strain, 1.0e-2);
    }
  }
}

TEST(StructuralModesTests, AFullTankSagsUnderItsWeightAsStaticsSays)
{
  // All modes of a tank that stands on its foot, under a unit of gravity,
  // against the parabola (33) of an elastic liquid: with F(z) the weight of the
  // wall above and P = L (1 - z / h),
  //   EA u' = F - 2 nu P,  w' = 2 nu u' - P / (A K_e),  P(0) = k_b (u - w).
  Section section {unit_section(1.0)};
  section.axial_stiffness = 9.0;
  section.mass_per_length = 0.4;
  LiquidColumn<double> liquid {0.0, 1.0, 0.2, 15.0, 30.0, 0.3, 11.0};
  const Beam beam {uniform_beam(section, 1.0).stations(), {}, {liquid}};
  const auto model = model_of(
    BeamTheory::Timoshenko, EndCondition::Clamped, EndCondition::Free, 0.5);
  // Four values of the wall and five of the liquid.
  const AxialModes<double> modes {beam, model, 9};
  const auto sag = [&](const double z, const bool of_liquid)
  {
    double sum {0.0};
    for (std::size_t i {0}; i < 9; ++i)
    {
      // Work of a unit of gravity, pointing aft.
      const double work {-integral(beam, 4, [&](const double x)
      {
        return 0.4 * modes.displacement(i, x) +
          3.0 * modes.liquid_displacement(i, 0, x);
      })};
      sum += work / square(modes.angular_frequencies()[i]) * (of_liquid ?
        modes.liquid_displacement(i, 0, z) : modes.displacement(i, z));
    }
    return sum;
  };
  const double weight {3.0};
  for (const double z : {0.0, 0.25, 0.6, 1.0})
  {
    const double column {weight * (z - 0.5 * z * z)};
    const double wall {(-0.4 * (z - 0.5 * z * z) - 0.6 * column) / 9.0};
    EXPECT_NEAR(sag(z, false), wall, 1.0e-12);
    EXPECT_NEAR(
      sag(z, true), -weight / 11.0 + 0.6 * wall - column / 6.0, 1.0e-12);
  }
}

TEST(StructuralModesTests, TorsionIsTheAxialMotionOfAnotherDryVehicle)
{
  // GJ for EA, 2 J for the mass per length, C_p for M_p: equation (24).
  RandomNumbers random {61};
  for (int vehicle {0}; vehicle < 6; ++vehicle)
  {
    const Beam beam {random_vehicle(random)};
    std::vector<BeamStation<double>> rows {beam.stations()};
    for (auto& row : rows)
    {
      row.section.axial_stiffness = row.section.torsional_stiffness;
      row.section.mass_per_length =
        2.0 * row.section.rotary_inertia_per_length;
    }
    std::vector<PointMass<double>> points {beam.point_masses()};
    for (auto& point : points)
    {
      point.mass = point.axial_inertia;
    }
    const Beam dry {rows, points, {}};
    const auto model = BeamModel<double>::in_flight(beam.length() / 9.0);
    const TorsionalModes<double> torsion {beam, model, 3};
    const AxialModes<double> axial {dry, model, 3};
    for (std::size_t i {0}; i < 3; ++i)
    {
      EXPECT_NEAR(
        torsion.angular_frequencies()[i] / axial.angular_frequencies()[i], 1.0,
        1.0e-13);
      const double x {beam.aft_station() + 0.7 * beam.length()};
      EXPECT_NEAR(
        torsion.twist(i, x) / axial.displacement(i, x), 1.0, 1.0e-9);
    }
  }
}

//------------------------------------------------------------------------------
// The wall and the liquid
//------------------------------------------------------------------------------

TEST(StructuralModesTests, TheShellIsTheSumOfItsStringersAroundTheRing)
{
  const ThinCircularShell<double> shell {4.5, 0.004, 2.0e11, 0.3, 7900.0};
  const Section section {shell.section()};
  // Thin strips of area R t d(theta) with their own axial stiffness.
  const int strips {720};
  double area {0.0};
  double second_moment {0.0};
  for (int i {0}; i < strips; ++i)
  {
    const double strip {2.0 * pi / strips * shell.radius * shell.thickness};
    area += strip;
    second_moment +=
      strip * square(shell.radius * std::sin(2.0 * pi * i / strips));
  }
  EXPECT_NEAR(section.axial_stiffness / (area * 2.0e11), 1.0, 1.0e-12);
  EXPECT_NEAR(
    section.bending_stiffness / (second_moment * 2.0e11), 1.0, 1.0e-12);
  EXPECT_NEAR(section.mass_per_length / (area * 7900.0), 1.0, 1.0e-12);
  EXPECT_NEAR(
    section.rotary_inertia_per_length / (second_moment * 7900.0), 1.0,
    1.0e-12);
  // The polar moment is twice the transverse one, and E = 2 (1 + nu) G.
  EXPECT_NEAR(
    section.torsional_stiffness * 1.3 / section.bending_stiffness, 1.0,
    1.0e-12);
  // Hutchinson's coefficient of a thin tube, (1 + nu) / (2 + nu), times G A.
  EXPECT_NEAR(
    section.shear_stiffness / (1.3 / 2.3 * 2.0e11 / 2.6 * area), 1.0, 1.0e-12);
}

TEST(StructuralModesTests, TheShearStiffnessMinimizesTheEnergyOfTheMembrane)
{
  // The frequency of the wave v = cos kx of an empty membrane shell, from the
  // strains (3) by eliminating the three amplitudes numerically, has the
  // expansion (9) whose second term fixes the shear stiffness. R = E t = 1.
  const double nu {0.27};
  const auto shell_wave = [nu](const double k)
  {
    const double c {1.0 / (1.0 - nu * nu)};
    const double g {0.5 / (1.0 + nu)};
    // Values (axial, tangential, radial): eps_x, eps_theta, gamma.
    const std::array<std::array<double, 3>, 3> strain {
      {{-k, 0.0, 0.0}, {0.0, -1.0, 1.0}, {1.0, k, 0.0}}};
    Matrix stiffness {Matrix::zeros(3, 3)};
    for (std::size_t i {0}; i < 3; ++i)
    {
      for (std::size_t j {0}; j < 3; ++j)
      {
        const double x {strain[0][i] * strain[0][j]};
        const double t {strain[1][i] * strain[1][j]};
        const double xt {
          strain[0][i] * strain[1][j] + strain[1][i] * strain[0][j]};
        stiffness.set(i, j,
          c * (x + t + nu * xt) + g * strain[2][i] * strain[2][j]);
      }
    }
    return Numerical::LinearAlgebra::symmetric_eigen_decomposition(stiffness)
      .values[0];
  };
  const ThinCircularShell<double> shell {
    1.0, 1.0e-3, 1.0e3 / pi, nu, 1.0e3 / pi};
  const Section section {shell.section()};
  // EI = kappa-free 1, m = 2, J = 1 in these units.
  const auto beam_wave = [&](const double k)
  {
    const double s {section.shear_stiffness * k * k};
    const double m {section.mass_per_length};
    const double j {section.rotary_inertia_per_length};
    const double b {s * j + m * (section.bending_stiffness * k * k +
      section.shear_stiffness)};
    const double c {s * section.bending_stiffness * k * k};
    return 2.0 * c / (b + std::sqrt(b * b - 4.0 * m * j * c));
  };
  double previous {0.0};
  for (const double k : {0.2, 0.1})
  {
    const double difference {beam_wave(k) / shell_wave(k) - 1.0};
    // The next term is of the order (kR)^4.
    EXPECT_LT(std::abs(difference), 10.0 * std::pow(k, 4));
    if (previous != 0.0)
    {
      EXPECT_NEAR(previous / difference, 16.0, 1.5);
    }
    previous = difference;
  }
}

TEST(StructuralModesTests, TheLiquidOpensTheHoopsAndPullsOnTheWall)
{
  // Hooke's law of the wall and the bulk modulus of the liquid for given
  // strains of both, against (25) and (26).
  const ThinCircularShell<double> shell {4.5, 0.004, 2.0e11, 0.3, 7900.0};
  const auto column = LiquidColumn<double>::in_shell(
    shell, 1.0, 20.0, 1141.0, 1.0e9, shell.hemispherical_bottom_stiffness());
  EXPECT_NEAR(column.area, pi * 4.5 * 4.5, 1.0e-12);
  EXPECT_EQ(column.surface_station(), 21.0);
  EXPECT_NEAR(column.mass(), 1141.0 * column.area * 20.0, 1.0e-6);
  const double plane {2.0e11 * 0.004 / (1.0 - 0.09)};
  for (const auto& [wall_strain, liquid_strain] :
    {std::pair {1.0e-4, -3.0e-4}, std::pair {-2.0e-4, 1.0e-4}})
  {
    // C (eps + nu u') = p R and p = -K_l (w' + 2 eps) for the hoop strain eps.
    const double hoop {-(1.0e9 * liquid_strain * 4.5 + plane * 0.3 *
      wall_strain) / (plane + 2.0e9 * 4.5)};
    const double pressure {-1.0e9 * (liquid_strain + 2.0 * hoop)};
    EXPECT_NEAR(
      -column.effective_bulk_modulus * (liquid_strain -
        2.0 * column.wall_poisson_ratio * wall_strain) / pressure,
      1.0, 1.0e-12);
    const double force {2.0 * pi * 4.5 * plane * (wall_strain + 0.3 * hoop)};
    EXPECT_NEAR(
      (shell.section().axial_stiffness * wall_strain +
        2.0 * column.wall_poisson_ratio * column.area * pressure) / force,
      1.0, 1.0e-12);
  }
  EXPECT_NEAR(
    column.wave_speed(), std::sqrt(column.effective_bulk_modulus / 1141.0),
    1.0e-12);
  // Growth of a sphere under a pressure p: p R^2 (1 - nu) / (2 E t).
  const double growth {square(4.5) * 0.7 / (2.0 * 2.0e11 * 0.004)};
  EXPECT_NEAR(
    column.bottom_stiffness /
      (square(column.area) / (2.0 * pi * square(4.5) * growth)),
    1.0, 1.0e-12);
}

TEST(StructuralModesTests, LiquidAroundACoreOpensMoreThanItsOwnShare)
{
  // Equation (25a): the hull opens by 2 pi R^2 eps whatever stands inside, and
  // the liquid has only the area A of the annulus to fill it from. Hooke's law
  // again, with the strain 2 alpha eps of the liquid, alpha = pi R^2 / A.
  const ThinCircularShell<double> shell {4.5, 0.004, 2.0e11, 0.3, 7900.0};
  const auto annulus = LiquidColumn<double>::around_core(
    shell, pi * square(1.5), 0.0, 20.0, 1238.0, 1.4e9, 1.0e9);
  const double area {pi * (square(4.5) - square(1.5))};
  const double alpha {square(4.5) / (square(4.5) - square(1.5))};
  EXPECT_NEAR(annulus.area, area, 1.0e-12);
  EXPECT_NEAR(annulus.mass(), 1238.0 * area * 20.0, 1.0e-6);
  const double plane {2.0e11 * 0.004 / (1.0 - 0.09)};
  const double wall_strain {1.0e-4};
  const double liquid_strain {-3.0e-4};
  const double hoop {-(1.4e9 * liquid_strain * 4.5 + plane * 0.3 *
    wall_strain) / (plane + 2.0 * alpha * 1.4e9 * 4.5)};
  const double pressure {-1.4e9 * (liquid_strain + 2.0 * alpha * hoop)};
  EXPECT_NEAR(
    -annulus.effective_bulk_modulus * (liquid_strain -
      2.0 * annulus.wall_poisson_ratio * wall_strain) / pressure,
    1.0, 1.0e-12);
  // The pull on the wall is that of the hoops, 2 nu pi R^2 p.
  EXPECT_NEAR(
    (shell.section().axial_stiffness * wall_strain +
      2.0 * annulus.wall_poisson_ratio * area * pressure) /
      (2.0 * pi * 4.5 * plane * (wall_strain + 0.3 * hoop)),
    1.0, 1.0e-12);
}

//------------------------------------------------------------------------------
// The basis
//------------------------------------------------------------------------------

/// A vehicle with everything in it. Every node of its meshes with elements of
/// 0.1 is at a multiple of 0.01, except those of the mass at 0.28.
static Beam small_vehicle()
{
  const Section aft {1.0, 200.0, 8.0, 0.7, 1.0, 0.002};
  const Section fore {0.25, 80.0, 5.0, 0.3, 0.5, 0.001};
  Section nose {fore};
  nose.mass_per_length = 0.2;
  return Beam {
    {{-0.3, aft}, {0.1, aft}, {0.1, fore}, {0.4, fore}, {0.7, nose}},
    {{-0.3, 0.2, 0.001, 0.002}, {0.28, 0.1, 0.0005, 0.001}},
    {{-0.21, 0.27, 0.05, 60.0, 40.0, 0.3, 6.0},
      {0.13, 0.2, 0.05, 40.0, 40.0, 0.3, 6.0}}};
}

TEST(StructuralModesTests, FlexibleBodyFindsUnitModalMassesAndNoCoupling)
{
  using Shape = AssumedShape;
  namespace Flexible = ::Dynamics::FlexibleBody;
  constexpr int N {7};
  const Beam beam {small_vehicle()};
  const ModalBasis<double, N> basis {
    beam,
    BeamModel<double>::in_flight(0.1),
    {Shape::bending_z(1), Shape::axial(0), Shape::unassigned(),
      Shape::bending_y(0), Shape::torsion(1), Shape::bending_z(0),
      Shape::axial(2)}};
  auto integrals = Flexible::ShapeIntegrals<double, N>::zero();
  const auto add_ring = [&](const double x, const double mass,
    const double transverse_inertia, const double axial_inertia)
  {
    // A ring has twice the inertia about the axis, and so have the point masses
    // of this vehicle.
    EXPECT_DOUBLE_EQ(axial_inertia, 2.0 * transverse_inertia);
    for (const auto& particle : basis.structure_section(x)
      .ring_of_particles<5>(mass, std::sqrt(transverse_inertia / mass)))
    {
      integrals.add_particle(particle);
    }
  };
  // Gauss with three points on parts that no node divides.
  constexpr int parts {200};
  const std::array<std::pair<double, double>, 3> rule {{
    {-std::sqrt(0.6), 5.0 / 18.0}, {0.0, 8.0 / 18.0},
    {std::sqrt(0.6), 5.0 / 18.0}}};
  const double width {beam.length() / parts};
  for (int part {0}; part < parts; ++part)
  {
    for (const auto& [node, weight] : rule)
    {
      const double x {
        beam.aft_station() + (part + 0.5 + 0.5 * node) * width};
      const Section section {stretch_between(beam, x, x).at_aft};
      const double inertia {
        weight * width * section.rotary_inertia_per_length};
      add_ring(x, weight * width * section.mass_per_length, inertia,
        2.0 * inertia);
      for (std::size_t c {0}; c < 2; ++c)
      {
        const auto& column = beam.liquid_columns()[c];
        if (x > column.bottom_station && x < column.surface_station())
        {
          integrals.add_particle(Flexible::MassParticle<double, N>::make(
            weight * width * column.mass_per_length(),
            basis.liquid_section(c, x).point(0.0, 0.0)));
        }
      }
    }
  }
  for (const auto& point : beam.point_masses())
  {
    add_ring(point.station, point.mass, point.transverse_inertia,
      point.axial_inertia);
  }
  // Three points are exact to degree five, the products of cubics have six: the
  // parts are short enough to hide it.
  EXPECT_NEAR(integrals.mass, beam.total_mass(), 1.0e-12);
  for (int i {0}; i < N; ++i)
  {
    for (std::size_t axis {0}; axis < 3; ++axis)
    {
      EXPECT_NEAR(integrals.translation_coupling[i][axis], 0.0, 1.0e-10);
      EXPECT_NEAR(integrals.rotation_coupling[i][axis], 0.0, 1.0e-10);
    }
    for (int j {0}; j < N; ++j)
    {
      EXPECT_NEAR(
        integrals.modal_mass[i][j], i == j && i != 2 ? 1.0 : 0.0, 1.0e-10)
        << i << " " << j;
    }
  }

  // The contract's G: the sum of m_k S(O, x_k) over particles, here on parts of
  // the vehicle in the apparent gravity of 20 m/s^2, against K_N.
  const auto load = AxialLoad<double>::from_acceleration(20.0);
  const auto softening = basis.geometric_stiffness(beam, load);
  double sums[N][N] {};
  const auto add_mass = [&](const double x, const double mass)
  {
    const auto products = basis.slope_products(beam.aft_station(), x);
    for (int i {0}; i < N; ++i)
    {
      for (int j {0}; j < N; ++j)
      {
        sums[i][j] += 20.0 * mass * products.entries[i][j];
      }
    }
  };
  for (int part {0}; part < parts; ++part)
  {
    for (const auto& [node, weight] : rule)
    {
      const double x {
        beam.aft_station() + (part + 0.5 + 0.5 * node) * width};
      add_mass(x, weight * width *
        (stretch_between(beam, x, x).at_aft.mass_per_length +
          beam.liquid_mass_per_length(x)));
    }
  }
  for (const auto& point : beam.point_masses())
  {
    add_mass(point.station, point.mass);
  }
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j < N; ++j)
    {
      EXPECT_NEAR(
        softening.entries[i][j], sums[i][j],
        1.0e-7 * softening.entries[5][5]) << i << " " << j;
    }
  }
  // Only the two coordinates in the plane of x and z act on each other.
  EXPECT_NE(softening.entries[0][5], 0.0);
  EXPECT_EQ(softening.entries[0][3], 0.0);
  EXPECT_EQ(softening.entries[1][1], 0.0);
  EXPECT_GT(softening.entries[3][3], 0.0);

  const double damping[N] {0.01, 0.02, 0.0, 0.03, 0.01, 0.005, 0.02};
  const auto structure = basis.structural_model(damping);
  const auto omega = basis.angular_frequencies();
  EXPECT_EQ(omega[2], 0.0);
  EXPECT_EQ(omega[3], omega[5]);
  EXPECT_EQ(omega[6], basis.axial().angular_frequencies()[2]);
  EXPECT_EQ(omega[4], basis.torsion().angular_frequencies()[1]);
  EXPECT_DOUBLE_EQ(structure.stiffness[4][4], omega[4] * omega[4]);
  EXPECT_DOUBLE_EQ(structure.damping[6][6], 2.0 * 0.02 * omega[6]);
  EXPECT_EQ(structure.stiffness[0][5], 0.0);
}

TEST(StructuralModesTests, ASliceOfLiquidThatIsNotThereIsRefusedByEveryBasis)
{
  using Error = StructuralModesError;
  const Beam beam {small_vehicle()};
  for (const auto shape : {AssumedShape::axial(0), AssumedShape::bending_y(0),
    AssumedShape::torsion(0), AssumedShape::unassigned()})
  {
    const ModalBasis<double, 1> basis {
      beam, BeamModel<double>::in_flight(0.2), {shape}};
    expect_refused(
      [&] { basis.liquid_section(2, 0.2); }, Error::LiquidColumnOutOfRange);
    for (const double station : {0.129, 0.331, nan})
    {
      expect_refused(
        [&] { basis.liquid_section(1, station); }, Error::StationOutsideLiquid);
    }
    const auto section = basis.liquid_section(1, 0.2);
    const auto wall = basis.structure_section(0.2);
    // An inviscid liquid does not turn with its tank.
    EXPECT_EQ(section.torsion[0], 0.0);
    EXPECT_EQ(section.lateral_y[0], wall.lateral_y[0]);
    EXPECT_EQ(section.slope_y[0], wall.slope_y[0]);
  }
}

TEST(StructuralModesTests, LiquidCanBeAskedForAtBothOfItsEnds)
{
  // One surface is a node, the other column begins so little aft of a station
  // that the station is its node.
  const Beam full {small_vehicle()};
  std::vector<LiquidColumn<double>> columns {full.liquid_columns()};
  columns[1].bottom_station = 0.1 - 1.0e-9;
  const Beam beam {full.stations(), full.point_masses(), columns};
  const AxialModes<double> modes {
    beam, BeamModel<double>::in_flight(0.05), 2};
  for (std::size_t c {0}; c < 2; ++c)
  {
    const double bottom {columns[c].bottom_station};
    const double surface {columns[c].surface_station()};
    for (std::size_t i {0}; i < 2; ++i)
    {
      EXPECT_NEAR(
        modes.liquid_displacement(i, c, bottom),
        modes.liquid_displacement(i, c, bottom + 1.0e-7), 1.0e-5);
      EXPECT_NEAR(
        modes.liquid_displacement(i, c, surface),
        modes.liquid_displacement(i, c, surface - 1.0e-7), 1.0e-5);
      EXPECT_GT(std::abs(modes.liquid_displacement(i, c, surface)), 1.0e-3);
    }
  }
}

//------------------------------------------------------------------------------
// Mesh, rounding and refusals
//------------------------------------------------------------------------------

TEST(StructuralModesTests, TheMeshPutsNodesWhereTheRulesSay)
{
  // Note, section 9.1.
  const Section section {unit_section(1.0)};
  const Beam beam {
    {{0.0, section}, {0.3, section}, {0.3, section}, {1.0, section}}, {}, {}};
  const double nearest {1.0 / 1024.0};
  const Details::Mesh<double> mesh {
    beam, 0.1, {0.62, 0.3005, 0.6201, 1.0 - nearest, 0.55}, nearest};
  // 0.3 is three limits long and gets three elements in spite of rounding. The
  // first extra is within the distance of a station, the second of another
  // extra aft of it, the third exactly at the distance from the end.
  const std::vector<double> expected {
    0.0, 0.1, 0.2, 0.3, 0.3 + 0.25 / 3.0, 0.3 + 0.5 / 3.0, 0.55, 0.62,
    0.62 + 0.095, 0.62 + 0.19, 0.62 + 0.285, 1.0};
  ASSERT_EQ(mesh.nodes().size(), expected.size());
  for (std::size_t i {0}; i < expected.size(); ++i)
  {
    EXPECT_NEAR(mesh.nodes()[i], expected[i], 1.0e-15) << i;
  }
  EXPECT_EQ(mesh.element_count(), 11u);
  EXPECT_EQ(mesh.element_at(0.0), 0u);
  EXPECT_EQ(mesh.element_at(0.3), 3u);
  EXPECT_EQ(mesh.element_at(std::nextafter(0.3, 0.0)), 2u);
  EXPECT_EQ(mesh.element_at(1.0), 10u);
  EXPECT_EQ(mesh.nearest_node(0.6209), 7u);
}

TEST(StructuralModesTests, AnIntervalOfThreeLimitsUpToRoundingGetsThreeElements)
{
  const double end {0.1 + 0.2};
  ASSERT_GT(end / 0.1, 3.0);
  const Beam beam {uniform_beam(unit_section(1.0), end)};
  EXPECT_EQ((Details::Mesh<double> {beam, 0.1, {}, 0.0}).element_count(), 3u);
  EXPECT_EQ(
    (Details::Mesh<double> {beam, 0.0999, {}, 0.0}).element_count(), 4u);
}

TEST(StructuralModesTests, TheEstimateOfRoundingAddsEveryTermThatWasAdded)
{
  // Equation (49) for K = ((2, 1), (1, 2)) and W = M - g g^T = ((3, 1), (1, 3))
  // from M = ((7, 1), (1, 3)) and g = (2, 0): mu = 2 with (1, -1) / sqrt(2),
  // and 4 / 3 with (1, 1) / sqrt(6).
  Matrix stiffness {Matrix::zeros(2, 2)};
  Matrix mass {Matrix::zeros(2, 2)};
  for (const std::size_t i : {0u, 1u})
  {
    stiffness.set(i, i, 2.0);
    stiffness.set(i, 1 - i, 1.0);
    mass.set(i, 1 - i, 1.0);
  }
  mass.set(0, 0, 7.0);
  mass.set(1, 1, 3.0);
  const Details::ReducedProblem<double> problem {
    stiffness, mass, {{2.0, 0.0}}, 1.0, {0, 1}};
  // Entries of K: 2, 1, 1, 2; of M with g g^T added: 11, 1, 1, 3.
  const std::array<std::pair<double, double>, 2> values {{
    {2.0, 2.0}, {4.0 / 3.0, 6.0}}};
  for (std::size_t i {0}; i < 2; ++i)
  {
    const auto [mu, norm] = values[i];
    EXPECT_NEAR(problem.value(i), mu, 1.0e-14);
    const double elastic {(4.0 + 1.0 + 1.0 + 4.0) / square(norm)};
    const double inertial {(121.0 + 1.0 + 1.0 + 9.0) / square(norm * mu)};
    EXPECT_NEAR(
      problem.round_off(i) / std::numeric_limits<double>::epsilon(),
      std::sqrt(elastic + inertial), 1.0e-13);
  }
}

TEST(StructuralModesTests, AMassWithoutItsOwnNodeCostsTheJumpOfTheStrain)
{
  // Nearer than d = 4 eps^(1/4) lengths to a station a mass has no node, and
  // lambda rises by (22a) with b = d / l to first order: d (lambda M v)^2 / S.
  const Beam plain {
    {{0.0, unit_section(50.0)}, {0.5, unit_section(50.0)},
      {1.0, unit_section(50.0)}}, {}, {}};
  const double mass {0.8};
  const double distance {
    4.0 * std::pow(std::numeric_limits<double>::epsilon(), 0.25)};
  const auto modes = [&](const double offset)
  {
    return BendingModes<double> {
      Beam {plain.stations(), {{0.5 + offset, mass, 0.0, 0.0}}, {}},
      BeamModel<double>::in_flight(0.05),
      1};
  };
  const auto inside = modes(0.999 * distance);
  const auto outside = modes(1.001 * distance);
  const double lambda {square(outside.angular_frequencies()[0])};
  const double b {distance / 0.05};
  const double rise {distance * (1.0 - 3.0 * b) *
    square(lambda * mass * outside.displacement(0, 0.5)) / 50.0};
  EXPECT_NEAR(
    (square(inside.angular_frequencies()[0]) - lambda) / rise, 1.0, 0.03);
}

TEST(StructuralModesTests, SinglePrecisionAgreesUntilRoundingIsRefused)
{
  const auto uniform = []<typename Field>(const Field)
  {
    const SectionProperties<Field> section {
      Field {1}, Field {100}, Field {1}, Field {1}, Field {1}, Field {0.001f}};
    return VehicleBeam<Field> {
      {{Field {0}, section}, {Field {1}, section}}, {}, {}};
  };
  const BendingModes<double> exact {
    uniform(0.0), BeamModel<double>::in_flight(0.125), 2};
  const BendingModes<float> rounded {
    uniform(0.0f), BeamModel<float>::in_flight(0.125f), 2};
  for (std::size_t i {0}; i < 2; ++i)
  {
    EXPECT_NEAR(
      static_cast<double>(rounded.angular_frequencies()[i]) /
        exact.angular_frequencies()[i], 1.0, 5.0e-4);
  }
  expect_refused(
    [&] { BendingModes<float> {
      uniform(0.0f), BeamModel<float>::in_flight(0.03f), 1}; },
    StructuralModesError::LostToRoundOff);
}

TEST(StructuralModesTests, WhatIsNotAVehicleIsRefused)
{
  using Error = StructuralModesError;
  const Section good {unit_section(1.0)};
  const auto beam = [&](std::vector<double> stations)
  {
    std::vector<BeamStation<double>> rows;
    for (const double station : stations)
    {
      rows.push_back({station, good});
    }
    return Beam {rows, {}, {}};
  };
  expect_refused([&] { beam({}); }, Error::TooFewStations);
  expect_refused([&] { beam({0.0}); }, Error::TooFewStations);
  expect_refused([&] { beam({0.0, -1.0}); }, Error::StationsNotAscending, 1);
  expect_refused([&] { beam({nan, 1.0}); }, Error::StationsNotAscending, 0);
  expect_refused(
    [&] { beam({0.0, 1.0, infinity}); }, Error::StationsNotAscending, 2);
  expect_refused(
    [&] { beam({0.0, 1.0, 1.0, 1.0, 2.0}); }, Error::StationsNotAscending, 3);
  expect_refused([&] { beam({0.0, 0.0, 1.0}); }, Error::JumpAtEnd);
  expect_refused([&] { beam({0.0, 1.0, 1.0}); }, Error::JumpAtEnd);
  EXPECT_NO_THROW(beam({0.0, 0.5, 0.5, 1.0}));

  for (const auto member : {&Section::bending_stiffness,
    &Section::shear_stiffness, &Section::axial_stiffness,
    &Section::torsional_stiffness, &Section::mass_per_length})
  {
    for (const double value : {0.0, -1.0, nan, infinity})
    {
      Section bad {good};
      bad.*member = value;
      expect_refused(
        [&] { Beam {{{0.0, good}, {1.0, bad}}, {}, {}}; },
        Error::NonPositiveSectionProperty, 1);
    }
  }
  Section turning {good};
  turning.rotary_inertia_per_length = -1.0e-9;
  expect_refused(
    [&] { uniform_beam(turning, 1.0); }, Error::NegativeRotaryInertia, 0);

  const std::vector<BeamStation<double>> rows {{0.0, good}, {1.0, good}};
  for (const PointMass<double>& point : {
    PointMass<double> {0.5, -1.0, 0.0, 0.0},
    PointMass<double> {0.5, 1.0, nan, 0.0},
    PointMass<double> {0.5, 1.0, 0.0, -1.0}})
  {
    expect_refused(
      [&] { Beam {rows, {{0.5, 1.0, 0.0, 0.0}, point}, {}}; },
      Error::InvalidPointMass, 1);
  }
  expect_refused(
    [&] { Beam {rows, {{1.1, 1.0, 0.0, 0.0}}, {}}; },
    Error::PointMassOutsideBeam, 0);
  const LiquidColumn<double> liquid {0.2, 0.5, 1.0, 1.0, 1.0, 0.3, 1.0};
  for (const auto member : {&LiquidColumn<double>::height,
    &LiquidColumn<double>::area, &LiquidColumn<double>::density,
    &LiquidColumn<double>::effective_bulk_modulus,
    &LiquidColumn<double>::bottom_stiffness})
  {
    LiquidColumn<double> bad {liquid};
    bad.*member = 0.0;
    expect_refused(
      [&] { Beam {rows, {}, {liquid, bad}}; }, Error::InvalidLiquidColumn, 1);
  }
  for (const double nu : {-0.1, 0.51, nan})
  {
    LiquidColumn<double> bad {liquid};
    bad.wall_poisson_ratio = nu;
    expect_refused(
      [&] { Beam {rows, {}, {bad}}; }, Error::InvalidLiquidColumn, 0);
  }
  LiquidColumn<double> high {liquid};
  high.bottom_station = 0.6;
  expect_refused(
    [&] { Beam {rows, {}, {high}}; }, Error::LiquidColumnOutsideBeam, 0);

  const ThinCircularShell<double> shell {4.5, 0.004, 2.0e11, 0.3, 7900.0};
  ThinCircularShell<double> bad {shell};
  bad.thickness = 4.0;
  expect_refused([&] { bad.section(); }, Error::ShellNotThin);
  bad = shell;
  bad.poisson_ratio = 0.6;
  expect_refused(
    [&] { bad.hemispherical_bottom_stiffness(); },
    Error::PoissonRatioOutOfRange);
  bad = shell;
  bad.density = 0.0;
  expect_refused([&] { bad.section(); }, Error::NonPositiveShellProperty);
  expect_refused(
    [&] { LiquidColumn<double>::in_shell(shell, 0.0, 1.0, 1.0, 0.0, 1.0); },
    Error::NonPositiveLiquidProperty);
  expect_refused(
    [&] { LiquidColumn<double>::in_shell(shell, 0.0, 1.0, -1.0, 1.0, 1.0); },
    Error::NonPositiveLiquidProperty);
  // With nu = 0.3 a core may take up 1 - 2 nu of the section.
  const double inside {pi * square(4.5)};
  for (const double part : {-0.1, 0.401, 1.0, 1.1, nan})
  {
    expect_refused(
      [&] { LiquidColumn<double>::around_core(
        shell, part * inside, 0.0, 1.0, 1.0, 1.0, 1.0); },
      Error::NonPositiveLiquidProperty);
  }
  EXPECT_NO_THROW(LiquidColumn<double>::around_core(
    shell, 0.399 * inside, 0.0, 1.0, 1.0, 1.0, 1.0));
}

TEST(StructuralModesTests, WhatTheMeshCannotGiveIsRefused)
{
  using Error = StructuralModesError;
  const Beam beam {uniform_beam(unit_section(100.0), 1.0)};
  const auto model = [](const double length)
  {
    return model_of(BeamTheory::EulerBernoulli, EndCondition::Free,
      EndCondition::Free, length);
  };
  for (const double length : {0.0, -1.0, nan, infinity})
  {
    expect_refused(
      [&] { BendingModes<double> {beam, model(length), 1}; },
      Error::NonPositiveElementLength);
  }
  for (const double length : {1.0 / 501.0, 1.0e-300})
  {
    expect_refused(
      [&] { BendingModes<double> {beam, model(length), 1}; },
      Error::TooManyElements);
  }
  expect_refused(
    [&] { BendingModes<double> {beam, model(1.0), 3}; }, Error::TooManyModes);
  // Without J the two values of the strain leave four modes of one element at
  // most, and a shaft has none.
  expect_refused(
    [&] { BendingModes<double> {
      beam, BeamModel<double>::in_flight(1.0), 5}; },
    Error::TooManyModes);
  expect_refused(
    [&] { TorsionalModes<double> {beam, model(0.5), 1}; },
    Error::TooManyModes);
  EXPECT_NO_THROW((TorsionalModes<double> {beam, model(0.5), 0}));
  const Beam sliver {
    {{0.0, unit_section(1.0)}, {1.0 - 1.0e-5, unit_section(1.0)},
      {1.0, unit_section(1.0)}}, {}, {}};
  expect_refused(
    [&] { BendingModes<double> {sliver, model(0.25), 1}; },
    Error::LostToRoundOff);
  Section huge {unit_section(1.0)};
  huge.bending_stiffness = 1.0e307;
  expect_refused(
    [&] { BendingModes<double> {uniform_beam(huge, 1.0), model(0.1), 1}; },
    Error::EigenvaluesNotFound);

  const Beam film {beam.stations(), {}, {
    LiquidColumn<double> {0.2, 0.5, 1.0, 1.0, 1.0, 0.3, 1.0},
    LiquidColumn<double> {0.5, 1.0e-9, 1.0, 1.0, 1.0, 0.3, 1.0}}};
  expect_refused(
    [&] { AxialModes<double> {film, model(0.25), 1}; },
    Error::LiquidColumnTooShort, 1);
  EXPECT_NO_THROW((ModalBasis<double, 1> {
    film, model(0.25), {AssumedShape::bending_y(0)}}));

  const BendingModes<double> modes {beam, model(0.25), 2};
  expect_refused([&] { modes.displacement(2, 0.5); }, Error::ModeOutOfRange);
  const AxialModes<double> axial {film, model(0.25), 0};
  expect_refused([&] { axial.displacement(0, 0.5); }, Error::ModeOutOfRange);
  for (const double station : {-1.0e-9, 1.0 + 1.0e-9, nan})
  {
    expect_refused(
      [&] { modes.rotation(0, station); }, Error::StationOutsideBeam);
    expect_refused(
      [&] { modes.slope_products(0.0, station); }, Error::StationOutsideBeam);
    expect_refused(
      [&] { modes.slope_products(station, 0.0); }, Error::StationOutsideBeam);
  }
  EXPECT_EQ(
    modes.slope_products(0.2, 0.9).get(0, 1),
    -modes.slope_products(0.9, 0.2).get(0, 1));
  expect_refused(
    [&] { ModalBasis<double, 2> {beam, model(0.25),
      {AssumedShape::bending_z(1), AssumedShape::bending_z(1)}}; },
    Error::RepeatedShape);

  const auto weight = AxialLoad<double>::from_acceleration(1.0);
  expect_refused(
    [&] { modes.geometric_stiffness(beam, {nan, {}}); }, Error::NonFiniteLoad);
  expect_refused(
    [&] { modes.geometric_stiffness(beam, {1.0, {{0.5, infinity}}}); },
    Error::NonFiniteLoad);
  expect_refused(
    [&] { critical_load_factor(
      beam, model(0.25), AxialLoad<double> {1.0, {{1.5, 1.0}}}); },
    Error::LoadOutsideBeam);
  expect_refused(
    [&] { modes.geometric_stiffness(
      uniform_beam(unit_section(1.0), 1.5), weight); },
    Error::DifferentEnds);
  // The nose pulls as hard as the weight presses: the integral of N is zero.
  expect_refused(
    [&] { critical_load_factor(
      beam, model(0.25), AxialLoad<double> {1.0, {{1.0, 0.5}}}); },
    Error::LoadWithoutNetCompression);
}

//------------------------------------------------------------------------------
// A stack like Starship
//------------------------------------------------------------------------------

/// From the table of the note, section 13: estimates throughout.
static Beam starship_like_stack(const bool counts_the_whole_opening)
{
  const auto wall = [](const double radius, const double modulus,
    const double mass_per_area)
  {
    const double thickness {0.00397};
    return ThinCircularShell<double> {
      radius, thickness, modulus, 0.3, mass_per_area / thickness}.section();
  };
  const double cold {214.1e9};
  const double warm {199.5e9};
  const double booster {(319.0e3 - 33.0 * 1720.0) / (2.0 * pi * 4.5 * 69.85)};
  const std::array<std::pair<double, double>, 5> nose {{
    {0.0, 4.5}, {3.425, 4.245}, {6.85, 3.461}, {10.275, 2.090},
    {13.0, 0.496}}};
  double nose_area {0.0};
  for (std::size_t i {1}; i < nose.size(); ++i)
  {
    nose_area += pi * (nose[i].first - nose[i - 1].first) *
      (nose[i].second + nose[i - 1].second);
  }
  const double ship {(126.0e3 - 6.0 * 1720.0) /
    (2.0 * pi * 4.5 * (108.25 - 69.85) + nose_area)};
  std::vector<BeamStation<double>> stations {
    {0.0, wall(4.5, cold, booster)}, {65.85, wall(4.5, cold, booster)},
    {65.85, wall(4.5, warm, booster)}, {69.85, wall(4.5, warm, booster)},
    {69.85, wall(4.5, warm, ship)}, {75.75, wall(4.5, warm, ship)},
    {75.75, wall(4.5, cold, ship)}, {101.75, wall(4.5, cold, ship)},
    {101.75, wall(4.5, warm, ship)}};
  for (const auto& [x, radius] : nose)
  {
    stations.push_back({108.25 + x, wall(radius, warm, ship)});
  }
  const ThinCircularShell<double> tank {4.5, 0.00397, cold, 0.3, 7900.0};
  const double bottom {tank.hemispherical_bottom_stiffness()};
  const auto column = [&](const double from, const double mass,
    const double density, const double modulus, const double core_area)
  {
    const double area {pi * square(4.5) - core_area};
    auto result = LiquidColumn<double>::around_core(
      tank, counts_the_whole_opening ? core_area : 0.0, from,
      mass / (density * area), density, modulus, bottom);
    result.area = area;
    return result;
  };
  const double tube {pi * square(1.5)};
  const double in_tube {446.1 * tube * 42.6};
  auto tube_column = column(0.25, in_tube, 446.1, 1.008e9, 0.0);
  tube_column.area = tube;
  tube_column.height = 42.6;
  tube_column.wall_poisson_ratio = 0.0;
  return Beam {
    stations,
    {{0.0, 33.0 * 1720.0, 0.0, 0.0}, {73.05, 6.0 * 1720.0, 0.0, 0.0}},
    {column(74.25, 1600.0e3 * 3.6 / 4.6, 1237.8, 1.412e9, 0.0),
      column(90.55, 1600.0e3 / 4.6, 446.1, 1.008e9, 0.0),
      column(0.25, 3650.0e3 * 3.6 / 4.6, 1237.8, 1.412e9, tube),
      tube_column,
      column(42.85, 3650.0e3 / 4.6 - in_tube, 446.1, 1.008e9, 0.0)}};
}

TEST(StructuralModesTests, AStackLikeStarshipHasTheNumbersOfTheNote)
{
  const Beam stack {starship_like_stack(true)};
  EXPECT_NEAR(stack.total_mass(), 5695.0e3, 1.0);
  const auto model = BeamModel<double>::in_flight(10.0);
  const BendingModes<double> bending {stack, model, 3};
  // By the power series, as the numbers below.
  const std::array<double, 3> expected {0.7193, 1.7855, 3.1027};
  for (std::size_t i {0}; i < 3; ++i)
  {
    const double lambda {square(bending.angular_frequencies()[i])};
    const double hertz {
      std::sqrt(exact_lambda(stack, model, {}, lambda)) / (2.0 * pi)};
    EXPECT_NEAR(hertz, expected[i], 5.0e-4);
    // Elements of 10 m: 0.01 % in the first mode, 0.1 % in the third.
    EXPECT_NEAR(std::sqrt(lambda) / (2.0 * pi) / hertz, 1.0,
      1.0e-4 * std::pow(3.2, static_cast<double>(i)));
  }
  const auto load =
    AxialLoad<double>::from_acceleration(80.81e6 / stack.total_mass());
  // The thrust over that of static divergence, and the factor by the exact
  // equation.
  const double factor {*critical_load_factor(stack, model, load)};
  EXPECT_NEAR(1.0 / factor, 0.132, 5.0e-4);
  const double exact_factor {zero_below([&](const double f)
  {
    return march(stack, model.theory, {load, f, 0.0}, 0.0,
      {0.0, 1.0, 0.0, 0.0, 0.0}, {}).back().moment;
  }, factor)};
  EXPECT_NEAR(factor / exact_factor, 1.0, 1.0e-3);
  // The first frequency with both effects of the thrust.
  const double loaded {exact_lambda(
    stack, model, {load, 1.0, 80.81e6}, square(2.0 * pi * 0.702))};
  EXPECT_NEAR(std::sqrt(loaded) / (2.0 * pi), 0.7005, 5.0e-4);

  // The oxygen of the booster on the hoops of the hull, which open for the
  // tube of methane inside it too. With the opening of its own share only, the
  // first axial frequency would be 3 % too high.
  const AxialModes<double> axial {stack, model, 1};
  const double lambda {square(axial.angular_frequencies()[0])};
  EXPECT_NEAR(std::sqrt(lambda) / (2.0 * pi), 1.793, 5.0e-4);
  EXPECT_NEAR(lambda / exact_axial_lambda(stack, model, lambda), 1.0, 1.0e-4);
  EXPECT_NEAR(
    AxialModes<double>(starship_like_stack(false), model, 1)
      .angular_frequencies()[0] / (2.0 * pi),
    1.846, 5.0e-4);
  const TorsionalModes<double> torsion {stack, model, 1};
  EXPECT_NEAR(torsion.angular_frequencies()[0] / (2.0 * pi), 7.585, 5.0e-3);
}

} // namespace Dynamics
} // namespace GoogleUnitTests
