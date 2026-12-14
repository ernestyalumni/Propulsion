#ifndef ASTRODYNAMICS_PROPAGATION_H
#define ASTRODYNAMICS_PROPAGATION_H

#include "Algebra/Modules/Vectors/Vector3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace Astrodynamics
{
namespace Propagation
{

using Vector3 = Algebra::Modules::Vectors::Vector3<double>;
using State6 = std::array<double, 6>;

/// Elliptic elements. Anomalies are radians. Only eccentricity < 1.
struct KeplerOrbit
{
  double gravitational_parameter;
  double semimajor_axis;
  double eccentricity;
  double inclination;
  double right_ascension;
  double argument_of_periapsis;
  double mean_anomaly;
};

struct CartesianState
{
  Vector3 position;
  Vector3 velocity;
};

inline constexpr double kepler_tolerance {1.0e-12};
inline constexpr std::size_t rk89_stages {16};

/// Order used in the step-size exponent.
inline constexpr unsigned rk89_order {8};

/// First abscissa after the zero stage, copied from the Dart tableau.
inline constexpr double rk89_first_node {0.3462e-1};

/// Abscissae. Entry 1 is 0.03462.
inline constexpr std::array<double, rk89_stages> rk89_nodes {{
  0.0,
  0.3462e-1,
  0.9702435063878044594828361677100617517633e-1,
  0.1455365259581706689224254251565092627645,
  0.561,
  0.2290079115904850126662751771814700052182,
  0.5449920884095149873337248228185299947818,
  0.645,
  0.4837500000000000000000000000000000000000,
  0.6757e-1,
  0.2500,
  0.6590650618730998549405331618649220295334,
  0.8206,
  0.9012,
  1.0,
  1.0,
}};

/// Accepted weights, the Dart `_ch` row.
inline constexpr std::array<double, rk89_stages> rk89_weights_high {{
  0.1996996514886773085518508418098868756464e-1,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  2.191499304949330054530747099310837524864,
  0.8857071848208438030833722031786358862953e-1,
  0.1140560234865965622484956605091432032674,
  0.2533163805345107065564577734569651977347,
  -2.056564386240941011158999594595981300493,
  0.3408096799013119935160094894224543812830,
  0.0,
  0.0,
  0.4834231373823958314376726739772871714902e-1,
}};

/// Low-order weights, the Dart `_c` row.
inline constexpr std::array<double, rk89_stages> rk89_weights_low {{
  0.1461197685842315252051541915018784713459e-1,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  -0.3915211862331339089410228267288242030810,
  0.2310932500289506415909675644868993669908,
  0.1274766769992852382560589467488989175618,
  0.2246434176204157731566981937082069688984,
  0.5684352689748512932705226972873692126743,
  0.5825871557215827200814768021863420902155e-1,
  0.1364317403482215641609022744494239843327,
  0.3057013983082797397721005067920369646664e-1,
  0.0,
}};

/// Coupling matrix. Row i weights stages 0 .. i-1; the rest are zero.
inline constexpr std::array<std::array<double, 15>, rk89_stages>
rk89_coupling {{
  {{
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.3462e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    -0.389335438857287327017042687229284478532e-1,
    0.1359578945245091786499878854939346230295,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.3638413148954266723060635628912731569111e-1,
    0.0,
    0.1091523944686280016918190688673819470733,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    2.025763914393969636805657604282571047511,
    0.0,
    -7.638023836496292020387602153091964592952,
    6.173259922102322383581944548809393545442,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.5112275589406060872792270881648288397197e-1,
    0.0,
    0.0,
    0.1770823794555021537929910813839068684087,
    0.80277624092225014536138698108025283759e-3,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.1316006357975216279279871693164256985334,
    0.0,
    0.0,
    -0.2957276252669636417685183174672273730699,
    0.878137803564295237421124704053886667082e-1,
    0.6213052975225274774321435005639430026100,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.7166666666666666666666666666666666666667e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3305533578915319409260346730051472207728,
    0.2427799754418013924072986603281861125606,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.7180664062500000000000000000000000000000e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3294380283228177160744825466257672816401,
    0.1165190029271822839255174533742327183599,
    -0.3401367187500000000000000000000000000000e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.4836757646340646986611287718844085773549e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3928989925676163974333190042057047002852e-1,
    0.1054740945890344608263649267140088017604,
    -0.2143865284648312665982642293830533996214e-1,
    -0.1041229174627194437759832813847147895623,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    -0.2664561487201478635337289243849737340534e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3333333333333333333333333333333333333333e-1,
    -0.1631072244872467239162704487554706387141,
    0.3396081684127761199487954930015522928244e-1,
    0.1572319413814626097110769806810024118077,
    0.2152267478031879552303534778794770376960,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.3689009248708622334786359863227633989718e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    -0.1465181576725542928653609891758501156785,
    0.2242577768172024345345469822625833796001,
    0.2294405717066072637090897902753790803034e-1,
    -0.35850052905728761357394424889330334334e-2,
    0.8669223316444385506869203619044453906053e-1,
    0.4383840651968337846196219974168630120572,
    0.0,
    0.0,
    0.0,
    0.0,
  }},
  {{
    -0.4866012215113340846662212357570395295088,
    0.0,
    0.0,
    0.0,
    0.0,
    -6.304602650282852990657772792012007122988,
    -0.281245618289472564778284183790118418111,
    -2.679019236219849057687906597489223155566,
    0.518815663924157511565311164615012522024,
    1.365353187603341710683633635235238678626,
    5.885091088503946585721274891680604830712,
    2.802808786272062889819965117517532194812,
    0.0,
    0.0,
    0.0,
  }},
  {{
    0.4185367457753471441471025246471931649633,
    0.0,
    0.0,
    0.0,
    0.0,
    6.724547581906459363100870806514855026676,
    -0.425444280164611790606983409697113064616,
    3.343279153001265577811816947557982637749,
    0.617081663117537759528421117507709784737,
    -0.929966123939932833937749523988800852013,
    -6.099948804751010722472962837945508844846,
    -3.002206187889399044804158084895173690015,
    0.2553202529443445472336424602988558373637,
    0.0,
    0.0,
  }},
  {{
    -0.779374086122884664644623040843840506343,
    0.0,
    0.0,
    0.0,
    0.0,
    -13.93734253810777678786523664804936051203,
    1.252048853379357320949735183924200895136,
    -14.69150040801686878191527989293072091588,
    -0.494705058533141685655191992136962873577,
    2.242974909146236657906984549543692874755,
    13.36789380382864375813864978592679139881,
    14.39665048665068644512236935340272139005,
    -0.7975813331776800379127866056663258667437,
    0.4409353709534277758753793068298041158235,
    0.0,
  }},
  {{
    2.058051337466886442151242368989994043993,
    0.0,
    0.0,
    0.0,
    0.0,
    22.35793772796803295519317565842520212899,
    0.90949810997556332745009198137971890783,
    35.89110098240264104710550686568482456493,
    -3.442515027624453437985000403608480262211,
    -4.865481358036368826566013387928704014496,
    -18.90980381354342625688427480879773032857,
    -34.26354448030451782929251177395134170515,
    1.264756521695642578827783499806516664686,
    0.0,
    0.0,
  }},
}};


constexpr double sum_weights(const std::array<double, rk89_stages>& values)
{
  double total {0.0};
  for (const double value : values)
  {
    total += value;
  }
  return total;
}

static_assert(rk89_nodes[1] == rk89_first_node);
static_assert(rk89_first_node == 0.03462);
static_assert(sum_weights(rk89_weights_high) == 1.0);
static_assert(sum_weights(rk89_weights_low) == 1.0);


inline double wrap_two_pi(const double angle)
{
  const double turn {2.0 * std::numbers::pi};
  double wrapped {std::fmod(angle, turn)};
  if (wrapped < 0.0)
  {
    wrapped += turn;
  }
  return wrapped;
}

inline void validate_ellipse(const KeplerOrbit& orbit)
{
  if (!(orbit.gravitational_parameter > 0.0) || !(orbit.semimajor_axis > 0.0)
      || !std::isfinite(orbit.inclination)
      || !std::isfinite(orbit.right_ascension)
      || !std::isfinite(orbit.argument_of_periapsis)
      || !std::isfinite(orbit.mean_anomaly))
  {
    throw std::invalid_argument("Kepler elements are not an ellipse");
  }
  if (!(orbit.eccentricity >= 0.0) || !(orbit.eccentricity < 1.0))
  {
    throw std::invalid_argument("Kepler propagation needs an ellipse");
  }
}

inline double mean_motion(const KeplerOrbit& orbit)
{
  validate_ellipse(orbit);
  const double cube {orbit.semimajor_axis * orbit.semimajor_axis
    * orbit.semimajor_axis};
  return std::sqrt(orbit.gravitational_parameter / cube);
}

/// Solve M = E - e sin E by Newton,
/// E ← E - (E - e sin E - M) / (1 - e cos E).
/// Ellipses only. The residual tolerance is 1e-12.
inline double eccentric_anomaly(
  const double mean_anomaly,
  const double eccentricity)
{
  if (!std::isfinite(mean_anomaly) || !(eccentricity >= 0.0)
      || !(eccentricity < 1.0))
  {
    throw std::invalid_argument("Kepler solver needs an ellipse");
  }
  const double mean {wrap_two_pi(mean_anomaly)};
  double eccentric {eccentricity < 0.8 ? mean : std::numbers::pi};
  for (int iteration {0}; iteration < 100; ++iteration)
  {
    const double residual {
      eccentric - eccentricity * std::sin(eccentric) - mean};
    const double derivative {1.0 - eccentricity * std::cos(eccentric)};
    if (!(std::abs(derivative) > 0.0))
    {
      throw std::runtime_error("Kepler derivative vanished");
    }
    eccentric -= residual / derivative;
    const double updated {
      eccentric - eccentricity * std::sin(eccentric) - mean};
    if (std::abs(updated) <= kepler_tolerance)
    {
      return eccentric;
    }
  }
  throw std::runtime_error("Kepler solver did not converge");
}

inline double true_anomaly(
  const double eccentric_anomaly,
  const double eccentricity)
{
  const double cosine {std::cos(eccentric_anomaly)};
  const double sine {std::sin(eccentric_anomaly)};
  const double denominator {1.0 - eccentricity * cosine};
  const double cos_nu {(cosine - eccentricity) / denominator};
  const double sin_nu {
    std::sqrt(1.0 - eccentricity * eccentricity) * sine / denominator};
  return std::atan2(sin_nu, cos_nu);
}

inline CartesianState kepler_state(const KeplerOrbit& orbit)
{
  validate_ellipse(orbit);
  const double eccentric {
    eccentric_anomaly(orbit.mean_anomaly, orbit.eccentricity)};
  const double nu {true_anomaly(eccentric, orbit.eccentricity)};
  const double semilatus {
    orbit.semimajor_axis * (1.0 - orbit.eccentricity * orbit.eccentricity)};
  const double radius {
    semilatus / (1.0 + orbit.eccentricity * std::cos(nu))};
  const double radial_p {radius * std::cos(nu)};
  const double radial_q {radius * std::sin(nu)};
  const double speed {std::sqrt(orbit.gravitational_parameter / semilatus)};
  const double velocity_p {-speed * std::sin(nu)};
  const double velocity_q {speed * (orbit.eccentricity + std::cos(nu))};
  const double node_cos {std::cos(orbit.right_ascension)};
  const double node_sin {std::sin(orbit.right_ascension)};
  const double inc_cos {std::cos(orbit.inclination)};
  const double inc_sin {std::sin(orbit.inclination)};
  const double peri_cos {std::cos(orbit.argument_of_periapsis)};
  const double peri_sin {std::sin(orbit.argument_of_periapsis)};
  const double px {node_cos * peri_cos - node_sin * peri_sin * inc_cos};
  const double py {node_sin * peri_cos + node_cos * peri_sin * inc_cos};
  const double pz {peri_sin * inc_sin};
  const double qx {-node_cos * peri_sin - node_sin * peri_cos * inc_cos};
  const double qy {-node_sin * peri_sin + node_cos * peri_cos * inc_cos};
  const double qz {peri_cos * inc_sin};
  return CartesianState {
    Vector3 {
      px * radial_p + qx * radial_q,
      py * radial_p + qy * radial_q,
      pz * radial_p + qz * radial_q},
    Vector3 {
      px * velocity_p + qx * velocity_q,
      py * velocity_p + qy * velocity_q,
      pz * velocity_p + qz * velocity_q}};
}

/// Advance the mean anomaly by n Δt and return the Cartesian state.
inline CartesianState propagate_kepler(
  KeplerOrbit orbit,
  const double delta_time)
{
  if (!std::isfinite(delta_time))
  {
    throw std::invalid_argument("Kepler time step");
  }
  orbit.mean_anomaly += mean_motion(orbit) * delta_time;
  return kepler_state(orbit);
}

struct Rk89Step
{
  State6 state;
  double error;
  double next_step;
  bool accepted;
};

struct Rk89Settings
{
  double tolerance;
  double absolute_floor;
  double absolute_cap;
  double initial_step;
  std::size_t max_steps;
};

inline Rk89Settings default_rk89_settings()
{
  return Rk89Settings {1.0e-9, 1.0e-5, 1000.0, 60.0, 100000};
}

inline double propose_step(
  const double step,
  const double error,
  const double tolerance,
  const double absolute_floor,
  const double absolute_cap)
{
  const double previous {std::abs(step)};
  const double ratio {error == 0.0
    ? std::numeric_limits<double>::infinity()
    : std::pow(tolerance / error, 1.0 / static_cast<double>(rk89_order))};
  double proposed {0.9 * previous * ratio};
  if (!std::isfinite(proposed))
  {
    proposed = 5.0 * previous;
  }
  const double lower {0.2 * previous};
  const double upper {5.0 * previous};
  if (upper >= lower)
  {
    proposed = std::clamp(proposed, lower, upper);
  }
  return std::clamp(proposed, absolute_floor, absolute_cap);
}

/// One step of the 16-stage 8(9) pair. The high-order weights are accepted.
/// The error is the Euclidean norm of the high-order state minus the
/// low-order state. A step is rejected when that error exceeds the tolerance.
template <typename Derivative>
Rk89Step rk89_step(
  const double time,
  const State6& state,
  const double step,
  double tolerance,
  const double absolute_floor,
  const double absolute_cap,
  const Derivative& derivative)
{
  if (!std::isfinite(time) || !std::isfinite(step) || !std::isfinite(tolerance))
  {
    throw std::invalid_argument("Runge-Kutta 8(9) step");
  }
  if (!std::isfinite(absolute_floor) || !std::isfinite(absolute_cap)
      || !(absolute_floor >= 0.0) || !(absolute_cap >= absolute_floor))
  {
    throw std::invalid_argument("Runge-Kutta 8(9) step bounds");
  }
  tolerance = std::abs(tolerance);
  std::array<State6, rk89_stages> stages {};
  for (std::size_t stage {0}; stage < rk89_stages; ++stage)
  {
    State6 argument {};
    for (std::size_t earlier {0}; earlier < stage; ++earlier)
    {
      const double weight {rk89_coupling[stage][earlier]};
      if (weight == 0.0)
      {
        continue;
      }
      for (std::size_t component {0}; component < 6; ++component)
      {
        argument[component] += weight * stages[earlier][component];
      }
    }
    State6 sample {state};
    for (std::size_t component {0}; component < 6; ++component)
    {
      sample[component] += argument[component];
    }
    const State6 slope {derivative(time + rk89_nodes[stage] * step, sample)};
    for (std::size_t component {0}; component < 6; ++component)
    {
      stages[stage][component] = slope[component] * step;
    }
  }
  State6 high {state};
  State6 low {state};
  for (std::size_t stage {0}; stage < rk89_stages; ++stage)
  {
    for (std::size_t component {0}; component < 6; ++component)
    {
      high[component] += rk89_weights_high[stage] * stages[stage][component];
      low[component] += rk89_weights_low[stage] * stages[stage][component];
    }
  }
  double error_squared {0.0};
  for (std::size_t component {0}; component < 6; ++component)
  {
    const double difference {high[component] - low[component]};
    error_squared += difference * difference;
  }
  const double error {std::sqrt(error_squared)};
  if (!std::isfinite(error))
  {
    throw std::runtime_error("Runge-Kutta 8(9) error is not finite");
  }
  return Rk89Step {
    high,
    error,
    propose_step(step, error, tolerance, absolute_floor, absolute_cap),
    error <= tolerance};
}

template <typename Derivative>
State6 rk89_propagate(
  double time,
  State6 state,
  const double target,
  const Rk89Settings& settings,
  const Derivative& derivative)
{
  if (!std::isfinite(time) || !std::isfinite(target)
      || !std::isfinite(settings.initial_step) || settings.initial_step == 0.0
      || !std::isfinite(settings.tolerance))
  {
    throw std::invalid_argument("Runge-Kutta 8(9) propagation");
  }
  double step_size {std::abs(settings.initial_step)};
  for (std::size_t attempts {0}; time != target; ++attempts)
  {
    if (attempts >= settings.max_steps)
    {
      throw std::runtime_error("Runge-Kutta 8(9) step limit");
    }
    const double remaining {target - time};
    const double direction {remaining > 0.0 ? 1.0 : -1.0};
    const double magnitude {std::min(std::abs(remaining), step_size)};
    const Rk89Step trial {rk89_step(
      time,
      state,
      direction * magnitude,
      settings.tolerance,
      settings.absolute_floor,
      settings.absolute_cap,
      derivative)};
    step_size = trial.next_step;
    if (!trial.accepted)
    {
      continue;
    }
    state = trial.state;
    if (magnitude == std::abs(remaining))
    {
      time = target;
    }
    else
    {
      time += direction * magnitude;
    }
  }
  return state;
}

} // namespace Propagation
} // namespace Astrodynamics

#endif // ASTRODYNAMICS_PROPAGATION_H
