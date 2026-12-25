#include "VehicleSimulation/PointMass.hpp"
#include "VehicleSimulation/Propagate.hpp"
#include "OrbitalMechanics/OrbitalElements.hpp"
#include "OrbitalMechanics/Propagator.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace V = VehicleSimulation;
namespace O = OrbitalMechanics;

void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

template<class Exception, class Function>
void rejects(Function function)
{
  try { function(); }
  catch (const Exception&) { return; }
  throw std::runtime_error("Expected exception not thrown");
}

void near(double value, double expected, double tolerance, const std::string& label)
{
  require(std::isfinite(value) && std::abs(value - expected) <= tolerance, label);
}

void rhs()
{
  const V::PointMass model{2000., V::UniformGravity{{0., 0., -9.80665}},
    V::Vector3{3000., -4000., 25000.}};
  const V::State state{100., -200., 300., 7., -8., 9.};
  const auto derivative = model(37., state);
  const V::State expected{7., -8., 9., 1.5, -2., 2.69335};
  for (std::size_t i=0; i<6; ++i)
    near(derivative[i], expected[i], 2e-15, "RHS component " + std::to_string(i));
  require(state == V::State{100., -200., 300., 7., -8., 9.}, "RHS mutated state");
}

void coast()
{
  // The oracle is the existing application propagator, not a copied gravity law.
  // This is a composition regression; circular() supplies an independent oracle.
  for (const auto elements : {
      O::KeplerianElements{6.778e6, .001, .90059, .3, .4, .2},
      O::KeplerianElements{24.5e6, .73, .47, .2, .6, .3}})
  {
    const auto initial = O::elements_to_state(elements);
    const double start = 137.;
    const double end = start + O::orbital_period(elements.a);
    const V::IntegrationOptions options{1e-9, 1e-10, 10., 1000000};
    const auto reference = O::propagate(initial, start, end, O::Constants::MU_EARTH,
      options.atol, options.rtol, options.initial_step);
    const V::PointMass model{12345., V::TwoBodyGravity{O::Constants::MU_EARTH}};
    const auto actual = V::propagate(model, initial, start, end, options);
    require(actual.times.size() == reference.times.size(), "Coast mesh size");
    require(actual.accepted_steps == reference.n_steps, "Coast step count");
    double position_error = 0., velocity_error = 0.;
    for (std::size_t n=0; n<actual.times.size(); ++n)
    {
      near(actual.times[n], reference.times[n], 1e-9, "Coast epoch");
      for (std::size_t i=0; i<6; ++i)
      {
        const double error = std::abs(actual.states[n][i] - reference.states[n][i]);
        auto& maximum = i < 3 ? position_error : velocity_error;
        maximum = std::max(maximum, error);
      }
    }
    near(position_error, 0., 1e-5, "Coast position <= 10 micrometres");
    near(velocity_error, 0., 1e-8, "Coast velocity <= 1e-8 m/s");
    std::cout << "a=" << elements.a << " e=" << elements.e
      << " points=" << actual.times.size() << " max component error: "
      << position_error << " m, " << velocity_error << " m/s\n";
  }
}

void circular()
{
  const double radius = 7e6;
  const double mu = O::Constants::MU_EARTH;
  const double omega = std::sqrt(mu/(radius*radius*radius));
  const double end = 2.*std::acos(-1.)/omega;
  const V::State initial{radius, 0., 0., 0., radius*omega, 0.};
  const V::PointMass model{100., V::TwoBodyGravity{mu}};
  const auto actual = V::propagate(model, initial, 0., end,
    V::IntegrationOptions{1e-10, 1e-11, 1., 1000000});
  double position_error = 0., velocity_error = 0.;
  for (std::size_t n=0; n<actual.times.size(); ++n)
  {
    const double angle = omega*actual.times[n];
    const V::State expected{radius*std::cos(angle), radius*std::sin(angle), 0.,
      -radius*omega*std::sin(angle), radius*omega*std::cos(angle), 0.};
    for (std::size_t i=0; i<6; ++i)
    {
      auto& maximum = i < 3 ? position_error : velocity_error;
      maximum = std::max(maximum, std::abs(actual.states[n][i] - expected[i]));
    }
  }
  near(position_error, 0., .01, "Circular analytic position <= 1 cm");
  near(velocity_error, 0., 1e-5, "Circular analytic velocity <= 1e-5 m/s");
  std::cout << "Circular max component error: " << position_error << " m, "
    << velocity_error << " m/s\n";
}

void check_closed_form(const V::Trajectory& actual, const V::State& initial,
  double start, const V::Vector3& acceleration)
{
  require(actual.times.size() == actual.states.size(), "Trajectory shape");
  require(actual.times.size() == actual.accepted_steps+1, "Initial + accepted steps");
  double position_error = 0., velocity_error = 0.;
  for (std::size_t n=0; n<actual.times.size(); ++n)
  {
    const double dt = actual.times[n] - start;
    for (std::size_t i=0; i<3; ++i)
    {
      const double position = initial[i] + initial[i+3]*dt + .5*acceleration[i]*dt*dt;
      const double velocity = initial[i+3] + acceleration[i]*dt;
      position_error = std::max(position_error, std::abs(actual.states[n][i]-position));
      velocity_error = std::max(velocity_error, std::abs(actual.states[n][i+3]-velocity));
    }
  }
  near(position_error, 0., 1e-7, "Closed-form position <= 1e-7 m");
  near(velocity_error, 0., 1e-9, "Closed-form velocity <= 1e-9 m/s");
  std::cout << "Closed-form max component error: " << position_error << " m, "
    << velocity_error << " m/s\n";
}

void thrust()
{
  const V::State initial{100., -200., 300., 7., -8., 9.};
  const V::PointMass model{2000., V::UniformGravity{{0., 0., -9.80665}},
    V::Vector3{3000., -4000., 25000.}};
  const auto actual = V::propagate(model, initial, 37., 157.,
    V::IntegrationOptions{1e-10, 1e-11, .37, 1000000});
  require(actual.times.front() == 37. && actual.times.back() == 157., "Thrust endpoints");
  check_closed_form(actual, initial, 37., {1.5, -2., 2.69335});
  // Hand-computed vertical result at dt=120: altitude=20772.12 m, vz=332.202 m/s.
  near(actual.states.back()[2], 20772.12, 1e-7, "Vertical altitude");
  near(actual.states.back()[5], 332.202, 1e-9, "Vertical speed");
}

void ballistic()
{
  const V::State initial{10., 20., 1000., 30., -40., 50.};
  const V::PointMass model{2000., V::UniformGravity{{0., 0., -9.80665}}};
  check_closed_form(V::propagate(model, initial, 5., 15.), initial, 5., {0., 0., -9.80665});
  const V::PointMass free{2000., V::UniformGravity{}};
  check_closed_form(V::propagate(free, initial, 5., 15.), initial, 5., {0., 0., 0.});
}

void mass()
{
  const V::State state{7e6, -2e6, 1e6, 10., 20., 30.};
  const V::TwoBodyGravity gravity{O::Constants::MU_EARTH};
  const auto coast1 = V::PointMass{100., gravity}(0., state);
  const auto coast2 = V::PointMass{200., gravity}(0., state);
  require(coast1 == coast2, "Coast must not depend on vehicle mass");
  const V::Vector3 force{200., -400., 600.};
  const V::PointMass light{100., gravity, force};
  const V::PointMass heavy{200., gravity, force};
  const auto a = light(0., state);
  const auto b = heavy(0., state);
  for (std::size_t i=3; i<6; ++i)
    near(a[i]-coast1[i], 2.*(b[i]-coast1[i]), 2e-15, "Thrust inverse-mass scaling");
  require(light.mass_kg() == 100., "Mass accessor");
}

const double not_a_number = std::numeric_limits<double>::quiet_NaN();
const double infinity = std::numeric_limits<double>::infinity();

void drag()
{
  // U.S. Standard Atmosphere 1976 sea-level density. The vehicle is a
  // constant-mass cannonball in a non-rotating atmosphere.
  const double density = 1.225;
  const double coefficient = 1.;
  const double area = 1.;
  const double mass = 1000.;
  const double k = 0.5*density*coefficient*area/mass;
  const V::State initial{0., 0., 0., 100., 0., 0.};
  const V::PointMass model{mass, V::UniformGravity{}, {},
    V::CannonballDrag{density, coefficient, area}};
  const auto derivative = model(0., initial);
  near(derivative[3], -k*100.*100., 1e-12, "Hand drag acceleration");
  near(derivative[0], 100., 0., "Drag does not change the velocity state");
  const double end = 2.;
  const auto actual = V::propagate(model, initial, 0., end,
    V::IntegrationOptions{1e-12, 1e-12, 1e-3, 1000000});
  const double factor = 1. + k*100.*end;
  near(actual.states.back()[3], 100./factor, 1e-8, "Quadratic-drag speed");
  near(actual.states.back()[0], std::log(factor)/k, 1e-6, "Quadratic-drag distance");
  near(actual.states.back()[1], 0., 1e-9, "Drag stays on the velocity line");
  const V::PointMass heavy{2.*mass, V::UniformGravity{}, {},
    V::CannonballDrag{density, coefficient, area}};
  near(heavy(0., initial)[3], 0.5*derivative[3], 1e-12, "Drag scales as 1/mass");
  for (double value : {-1., not_a_number, infinity})
  {
    rejects<std::invalid_argument>([&]{
      V::PointMass bad{mass, V::UniformGravity{}, {}, V::CannonballDrag{value, 1., 1.}};
    });
    rejects<std::invalid_argument>([&]{
      V::PointMass bad{mass, V::UniformGravity{}, {}, V::CannonballDrag{1., value, 1.}};
    });
    rejects<std::invalid_argument>([&]{
      V::PointMass bad{mass, V::UniformGravity{}, {}, V::CannonballDrag{1., 1., value}};
    });
  }
}

void time_interval()
{
  const V::State initial{100., -200., 300., 7., -8., 9.};
  const V::PointMass model{2000., V::UniformGravity{{0., 0., -9.80665}},
    V::Vector3{3000., -4000., 25000.}};
  const auto zero = V::propagate(model, initial, 37., 37.);
  require(zero.accepted_steps == 0 && zero.times == std::vector<double>{37.}
    && zero.states == std::vector<V::State>{initial}, "Zero-duration contract");
  const auto reverse = V::propagate(model, initial, 37., -83.);
  require(reverse.times.back() == -83., "Backward endpoint");
  for (std::size_t n=1; n<reverse.times.size(); ++n)
    require(reverse.times[n] < reverse.times[n-1], "Backward epochs decrease");
  check_closed_form(reverse, initial, 37., {1.5, -2., 2.69335});
}

void invalid_model()
{
  for (double mass : {0., -1., not_a_number, infinity})
    rejects<std::invalid_argument>([&]{ V::PointMass model{mass, V::UniformGravity{}}; });
  for (double mu : {0., -1., not_a_number, infinity})
    rejects<std::invalid_argument>([&]{ V::TwoBodyGravity gravity{mu}; });
  for (double value : {not_a_number, infinity})
    for (std::size_t axis=0; axis<3; ++axis)
    {
      V::Vector3 vector{};
      vector[axis] = value;
      rejects<std::invalid_argument>([&]{ V::UniformGravity gravity{vector}; });
      rejects<std::invalid_argument>([&]{ V::PointMass model{1., V::UniformGravity{}, vector}; });
    }
}

void invalid_run()
{
  const V::PointMass model{1., V::UniformGravity{}};
  const V::State initial{};
  for (double value : {not_a_number, infinity})
  {
    rejects<std::invalid_argument>([&]{ V::propagate(model, initial, value, 1.); });
    rejects<std::invalid_argument>([&]{ V::propagate(model, initial, 0., value); });
    for (std::size_t i=0; i<6; ++i)
    {
      auto state = initial;
      state[i] = value;
      rejects<std::domain_error>([&]{ V::propagate(model, state, 0., 1.); });
      rejects<std::domain_error>([&]{ model(0., state); });
    }
  }
  for (double value : {0., -1., not_a_number, infinity})
  {
    rejects<std::invalid_argument>([&]{
      V::propagate(model, initial, 0., 1., V::IntegrationOptions{value, 1e-9, .1, 100});
    });
    rejects<std::invalid_argument>([&]{
      V::propagate(model, initial, 0., 1., V::IntegrationOptions{1e-9, value, .1, 100});
    });
  }
  for (double value : {-1., not_a_number, infinity})
    rejects<std::invalid_argument>([&]{
      V::propagate(model, initial, 0., 1., V::IntegrationOptions{1e-9, 1e-9, value, 100});
    });
  rejects<std::invalid_argument>([&]{
    V::propagate(model, initial, 0., 1., V::IntegrationOptions{1e-9, 1e-9, .1, 0});
  });
  rejects<std::runtime_error>([&]{
    V::propagate(model, initial, 0., 1., V::IntegrationOptions{1e-9, 1e-9, .1, 1});
  });
}

void singularity()
{
  const V::PointMass model{1., V::TwoBodyGravity{O::Constants::MU_EARTH}};
  rejects<std::domain_error>([&]{ model(0., V::State{}); });
  rejects<std::domain_error>([&]{ V::propagate(model, V::State{}, 0., 1.); });
}

int main(int argc, char** argv)
{
  const std::vector<std::pair<std::string, std::function<void()>>> cases{
    {"rhs", rhs}, {"coast", coast}, {"circular", circular}, {"thrust", thrust},
    {"ballistic", ballistic}, {"mass", mass}, {"drag", drag}, {"time", time_interval},
    {"invalid_model", invalid_model}, {"invalid_run", invalid_run}, {"singularity", singularity}};
  try
  {
    require(argc == 2, "Supply one test case name");
    for (const auto& test : cases)
      if (test.first == argv[1])
      {
        std::cout << std::setprecision(12);
        test.second();
        std::cout << "PASS " << test.first << '\n';
        return 0;
      }
    throw std::runtime_error("Unknown test case");
  }
  catch (const std::exception& error)
  {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
