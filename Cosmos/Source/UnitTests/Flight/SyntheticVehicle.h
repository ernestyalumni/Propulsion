//------------------------------------------------------------------------------
/// \file SyntheticVehicle.h
/// \brief Vehicles made up for the tests of Flight/Simulation and for its
///   golden vectors. None of them resembles a real one.
///
/// complete_parts() is the same vehicle as in the Rust twin,
/// cosmos_flight/src/simulation/tests/synthetic.rs. Change both or neither.
//------------------------------------------------------------------------------
#ifndef UNIT_TESTS_FLIGHT_SYNTHETIC_VEHICLE_H
#define UNIT_TESTS_FLIGHT_SYNTHETIC_VEHICLE_H

#include "Aerodynamics/Coefficients.h"
#include "Atmosphere/Earth.h"
#include "Flight/Simulation/FlyPhase.h"

#include <optional>
#include <vector>

namespace SyntheticVehicle
{

using namespace Flight::Simulation;
using Algebra::FixedSize::Vector3;

/// P_n, its first and its second derivative by the three-term recurrence.
struct Legendre
{
  double value;
  double slope;
  double curvature;

  static Legendre at(const int n, const double x)
  {
    Legendre previous {0.0, 0.0, 0.0};
    Legendre current {1.0, 0.0, 0.0};
    for (int k {1}; k <= n; ++k)
    {
      const double k1 {static_cast<double>(2 * k - 1)};
      const double k2 {static_cast<double>(k - 1)};
      const double by {static_cast<double>(k)};
      const Legendre next {
        (k1 * x * current.value - k2 * previous.value) / by,
        (k1 * (current.value + x * current.slope) - k2 * previous.slope) / by,
        (k1 * (2.0 * current.slope + x * current.curvature) -
          k2 * previous.curvature) / by};
      previous = current;
      current = next;
    }
    return current;
  }
};

/// A uniform beam whose shapes are Legendre polynomials of degree 2 and up.
/// They contain no rigid motion, and with a uniform mass they are orthogonal.
/// Coordinate first + 2 k bends in y, first + 2 k + 1 in z.
template <int N>
class PolynomialBeam: public VehicleShapes<double, N>
{
  public:

    PolynomialBeam(const double length, const int first, const int shapes):
      length_{length},
      first_{first},
      shapes_{shapes}
    {}

    bool section(
      const double station,
      BeamSection<double, N>& result) const override
    {
      const double ratio {2.0 / length_};
      result = BeamSection<double, N>::undeformed(station);
      for (int shape {0}; shape < shapes_; ++shape)
      {
        const Legendre at {Legendre::at(shape + 2, ratio * station - 1.0)};
        const int index {first_ + 2 * shape};
        result.lateral_y[index] = at.value;
        result.slope_y[index] = at.slope * ratio;
        result.lateral_z[index + 1] = at.value;
        result.slope_z[index + 1] = at.slope * ratio;
      }
      return true;
    }

    /// K_ij, the integral of EI v_i'' v_j'', and beta K.
    StructuralModel<double, N> structural_model(
      const double bending_stiffness,
      const double damping_time) const
    {
      const auto rule = GaussLegendreRule<double, 32>::make();
      const double ratio {2.0 / length_};
      double stiffness[N][N] {};
      double damping[N][N] {};
      for (int i {0}; i < shapes_; ++i)
      {
        for (int j {0}; j <= i; ++j)
        {
          const double value {bending_stiffness * rule.integrate(
            [&](const double x)
            {
              const double at {ratio * x - 1.0};
              return Legendre::at(i + 2, at).curvature * ratio * ratio *
                (Legendre::at(j + 2, at).curvature * ratio * ratio);
            },
            0.0, length_)};
          for (int plane {0}; plane < 2; ++plane)
          {
            const int row {first_ + 2 * i + plane};
            const int column {first_ + 2 * j + plane};
            stiffness[row][column] = value;
            stiffness[column][row] = value;
            damping[row][column] = damping_time * value;
            damping[column][row] = damping_time * value;
          }
        }
      }
      return StructuralModel<double, N>::make(stiffness, damping);
    }

  private:

    double length_;
    int first_;
    int shapes_;
};

/// Rings at Gauss points: every integral of a uniform tube is exact, as far as
/// COUNT points go.
template <int COUNT, int N>
std::vector<MassParticle<double, N>> tube(
  const VehicleShapes<double, N>& shapes,
  const double length,
  const double mass,
  const double radius_of_gyration)
{
  const auto rule = GaussLegendreRule<double, COUNT>::make();
  std::vector<MassParticle<double, N>> particles;
  for (int k {0}; k < COUNT; ++k)
  {
    BeamSection<double, N> section;
    if (!shapes.section(0.5 * length * (1.0 + rule.nodes[k]), section))
    {
      throw std::invalid_argument("no shapes at a ring");
    }
    for (const auto& particle : section.template ring_of_particles<4>(
      0.5 * mass * rule.weights[k], radius_of_gyration))
    {
      particles.push_back(particle);
    }
  }
  return particles;
}

/// An engine of 1.0 MN in vacuum with round numbers.
inline Propulsion::LiquidRocketEngine::FlightEngineParameters<double>
engine_parameters()
{
  return {
    1.0e7, 0.056, 1.1, 1800.0, 1.2, 0.98, 3.0, 0.4, 1.0, 0.2,
    Propulsion::LiquidRocketEngine::Nozzle::SeparationCriterion<double>
      ::stark()};
}

inline EngineInstallation<double> installation(
  const Vector3<double>& gimbal_point)
{
  const PropellantFeed feed {0, 1};
  return {
    Propulsion::LiquidRocketEngine::make_flight_engine(engine_parameters()),
    gimbal_point, GimbalActuator<double>::make(20.0, 0.8, 0.15, 0.3),
    GimbalAngles<double>::zero(), 2.0, feed, feed};
}

/// A tank of radius 2.5 m, filled to `most` kilograms at the last of `count`
/// knots.
inline TankParts<double> tank(
  const double base_station,
  const double density,
  const double least,
  const double most,
  const int count,
  const std::optional<SloshCoordinates>& slosh)
{
  TankParts<double> parts {
    Dynamics::PropellantSlosh::make_tank_geometry(2.5, 1.0, 14.0, 1.0),
    base_station, density, 2.0e-7, 0.013, slosh, {}};
  for (int k {0}; k < count; ++k)
  {
    parts.knots.push_back({
      least + (most - least) * static_cast<double>(k) /
        static_cast<double>(count - 1),
      0.01});
  }
  return parts;
}

inline constexpr double LENGTH {40.0};
inline constexpr double DRY_MASS {3.0e4};

/// Coordinates 0 to 3 belong to slosh, 4 to 7 to two bending shapes per plane.
inline constexpr int FULL {8};

inline PolynomialBeam<FULL> beam()
{
  return PolynomialBeam<FULL> {LENGTH, 4, 2};
}

inline AerodynamicParts<double> aerodynamic_parts()
{
  using namespace Aerodynamics;
  std::vector<double> stations;
  std::vector<double> radii;
  for (int k {0}; k <= 16; ++k)
  {
    const double x {2.5 * static_cast<double>(k)};
    stations.push_back(x);
    radii.push_back(x <= 30.0 ? 2.5 : 2.5 * (1.0 - (x - 30.0) / 12.5));
  }
  const auto flap = [](const double side)
  {
    return ControlSurface<double> {
      ControlSurfaceGeometry<double>::from(FlapSurface<double>::create(
        12.0, 3.0, 4.0, 1.5, {{4.0, side * 2.5, 0.0}}, {{side, 0.0, 0.0}},
        {{0.0, side, 0.0}})),
      4.0, SurfaceActuator<double>::make(0.1, 0.4, -0.3, 1.4)};
  };
  return {
    BodyAerodynamics<double>::create(
      5.0, LENGTH, AerodynamicCoefficients<double>::published()),
    strips_along_profile<double>(stations, radii),
    {{EndFace<double>::create(0.0, 2.5, Facing::Aft), 0.0},
      {EndFace<double>::create(LENGTH, 0.5, Facing::Forward), std::nullopt}},
    {flap(1.0), flap(-1.0)},
    StagnationPoint<double>::create(air_heating_coefficient, 2.5, 0.8),
    1500.0};
}

/// Three engines, two sloshing tanks, bending, two flaps and jets.
inline FlightVehicleParts<double, FULL> complete_parts()
{
  const PolynomialBeam<FULL> shapes {beam()};
  std::vector<double> load_stations;
  for (int k {0}; k <= 20; ++k)
  {
    load_stations.push_back(2.0 * static_cast<double>(k));
  }
  return {
    tube<12>(shapes, LENGTH, DRY_MASS, 1.8),
    shapes.structural_model(6.0e9, 1.0e-3),
    {tank(2.0, 1100.0, 2.0e3, 1.8e5, 6, SloshCoordinates {0, 1}),
      tank(20.0, 420.0, 1.0e3, 6.0e4, 6, SloshCoordinates {2, 3})},
    {installation({{0.0, 1.0, 0.0}}), installation({{0.0, -1.0, 0.0}}),
      installation({{0.0, 0.0, 1.0}})},
    aerodynamic_parts(),
    ReactionJets<double> {
      30.0, Dynamics::AttitudeControl::PulsedJets<double>::make(
        {{2.0e3, 2.0e4, 2.0e4}}, 0.02, 0.1)},
    28.0,
    load_stations};
}

inline std::unique_ptr<FlightVehicle<double, FULL>> complete_vehicle()
{
  return make_flight_vehicle(complete_parts(), beam());
}

/// The same loop on every axis, with limits that nothing reaches.
inline AttitudeController<double> feedback(
  const double natural_frequency,
  const double damping_ratio)
{
  const auto same = [](const double value)
  {
    return Vector3<double> {{value, value, value}};
  };
  return AttitudeController<double>::without_filters(
    QuaternionFeedback<double>::make(
      same(natural_frequency), same(damping_ratio), same(10.0), same(100.0)));
}

} // namespace SyntheticVehicle

#endif // UNIT_TESTS_FLIGHT_SYNTHETIC_VEHICLE_H
