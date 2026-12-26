//------------------------------------------------------------------------------
/// \file VehicleShapes.h
/// \brief The assumed shapes of a vehicle at every station, as the builder of a
///   FlightVehicle asks for them. Host only.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 4.3.
/// Rust twin: cosmos_flight::simulation::vehicle_shapes, a trait there and an
/// interface with virtual functions here.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_VEHICLE_SHAPES_H
#define FLIGHT_SIMULATION_VEHICLE_SHAPES_H

#include "Dynamics/FlexibleBody/BeamSection.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Flight
{
namespace Simulation
{

using Dynamics::FlexibleBody::BeamSection;

/// Panels of the default quadrature of VehicleShapes::slope_products. With
/// SLOPE_NODES nodes each it is exact for shapes that are polynomials up to
/// degree 8, and for the first bending modes of a beam to round-off.
inline constexpr int SLOPE_PANELS {32};
inline constexpr int SLOPE_NODES {8};

/// Nodes in (-1, 1) in ascending order and weights of the Gauss-Legendre rule
/// with an even number of nodes, by Newton's method on the Legendre polynomial.
/// It integrates polynomials up to degree 2 COUNT - 1. Host only.
template <std::floating_point Field, int COUNT>
requires (COUNT >= 2 && COUNT % 2 == 0)
struct GaussLegendreRule
{
  Field nodes[COUNT];
  Field weights[COUNT];

  static GaussLegendreRule make()
  {
    // Newton doubles the digits: from two at the start to all in four steps.
    constexpr int newton_steps {8};
    const Field one {static_cast<Field>(1)};
    GaussLegendreRule rule {};
    for (int k {1}; k <= COUNT / 2; ++k)
    {
      Field x {std::cos(std::numbers::pi_v<Field> *
        ((static_cast<Field>(k) - static_cast<Field>(0.25)) /
          (static_cast<Field>(COUNT) + static_cast<Field>(0.5))))};
      Field slope {one};
      for (int step {0}; step <= newton_steps; ++step)
      {
        // P_n and (1 - x^2) P_n' from the three-term recurrence.
        Field previous {one};
        Field value {x};
        for (int n {2}; n <= COUNT; ++n)
        {
          const Field next {(static_cast<Field>(2 * n - 1) * x * value -
            static_cast<Field>(n - 1) * previous) / static_cast<Field>(n)};
          previous = value;
          value = next;
        }
        slope = static_cast<Field>(COUNT) * (previous - x * value);
        if (step < newton_steps)
        {
          x -= value * (one - x) * (one + x) / slope;
        }
      }
      // 2 / ((1 - x^2) P_n'^2) with the slope above.
      const Field weight {
        static_cast<Field>(2) * (one - x) * (one + x) / (slope * slope)};
      rule.nodes[COUNT - k] = x;
      rule.nodes[k - 1] = -x;
      rule.weights[COUNT - k] = weight;
      rule.weights[k - 1] = weight;
    }
    return rule;
  }

  /// The integral of `function` from `lower` to `upper`.
  template <typename Function>
  Field integrate(
    const Function& function,
    const Field lower,
    const Field upper) const
  {
    const Field half {static_cast<Field>(0.5)};
    const Field middle {half * (lower + upper)};
    const Field half_length {half * (upper - lower)};
    Field sum {static_cast<Field>(0)};
    for (int k {0}; k < COUNT; ++k)
    {
      sum += weights[k] * function(middle + half_length * nodes[k]);
    }
    return half_length * sum;
  }
};

/// The shapes of one vehicle. Coordinates that belong to slosh have no shape.
template <std::floating_point Field, int N>
class VehicleShapes
{
  public:

    virtual ~VehicleShapes() = default;

    /// The structure at `station` (m). False outside the domain of the shapes.
    [[nodiscard]] virtual bool section(
      const Field station,
      BeamSection<Field, N>& result) const = 0;

    /// The liquid of tank `tank` that rests at `station` (m). It differs from
    /// the structure in its axial displacement when axial modes are kept.
    [[nodiscard]] virtual bool liquid_section(
      const int /* tank */,
      const Field station,
      BeamSection<Field, N>& result) const
    {
      return section(station, result);
    }

    /// S_ij, the integral of v_i' v_j' + w_i' w_j' from O to `station` (m),
    /// m/([eta_i][eta_j]): how far shapes i and j together draw a point at the
    /// station toward O. Negative behind O. Override it when the slope of the
    /// axis is not the rotation of the section, as with shear.
    [[nodiscard]] virtual bool slope_products(
      const Field station,
      Field (&result)[N][N]) const
    {
      const auto rule = GaussLegendreRule<Field, SLOPE_NODES>::make();
      const Field half {static_cast<Field>(0.5)};
      const Field panel {station / static_cast<Field>(SLOPE_PANELS)};
      for (int i {0}; i < N; ++i)
      {
        for (int j {0}; j < N; ++j)
        {
          result[i][j] = static_cast<Field>(0);
        }
      }
      for (int index {0}; index < SLOPE_PANELS; ++index)
      {
        const Field middle {panel * (static_cast<Field>(index) + half)};
        for (int k {0}; k < SLOPE_NODES; ++k)
        {
          BeamSection<Field, N> at;
          if (!section(middle + half * panel * rule.nodes[k], at))
          {
            return false;
          }
          for (int i {0}; i < N; ++i)
          {
            for (int j {0}; j < N; ++j)
            {
              result[i][j] += half * panel * rule.weights[k] *
                (at.slope_y[i] * at.slope_y[j] + at.slope_z[i] * at.slope_z[j]);
            }
          }
        }
      }
      return true;
    }
};

/// A vehicle that does not bend. Its generalized coordinates belong to slosh.
template <std::floating_point Field, int N>
class RigidShapes: public VehicleShapes<Field, N>
{
  public:

    bool section(
      const Field station,
      BeamSection<Field, N>& result) const override
    {
      result = BeamSection<Field, N>::undeformed(station);
      return true;
    }
};

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_VEHICLE_SHAPES_H
