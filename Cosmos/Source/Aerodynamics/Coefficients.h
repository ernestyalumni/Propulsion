//------------------------------------------------------------------------------
/// \file Coefficients.h
/// \brief Every measured number of the module, as tables that can be replaced.
///
/// Linear between the knots and constant beyond them. The comment of each table
/// names its source and says where a number is an estimate. Note, sections 4,
/// 5, 8, 9 and 14. All were measured in air: for another gas each one is an
/// ESTIMATE.
///
/// Rust twin: cosmos_aerodynamics::coefficients.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_COEFFICIENTS_H
#define AERODYNAMICS_COEFFICIENTS_H

#include "Aerodynamics/Blending.h"
#include "Numerical/Interpolation/FixedTable.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <initializer_list>
#include <numbers>
#include <type_traits>
#include <utility>
#include <vector>

namespace Aerodynamics
{

/// Largest number of knots of a table.
inline constexpr int table_capacity {32};

/// A coefficient as a function of one number.
template <std::floating_point Field = double>
using CoefficientTable =
  Numerical::Interpolation::FixedTable<Field, table_capacity>;

/// The tables of the module. published() fills them with the values of the
/// note; a better value replaces a field.
template <std::floating_point Field = double>
struct AerodynamicCoefficients
{
  /// Section drag of a long cylinder against crossflow Mach number, below the
  /// critical Reynolds number.
  CoefficientTable<Field> subcritical_crossflow_drag;
  /// The same with a turbulent boundary layer.
  CoefficientTable<Field> supercritical_crossflow_drag;
  /// Factor for finite length at low speed, against ln(length / diameter).
  CoefficientTable<Field> low_speed_end_factor;
  /// Share of the end effect left, against crossflow Mach number.
  CoefficientTable<Field> end_effect_share;
  /// P of eq. (17) against Mach number.
  CoefficientTable<Field> crossflow_axial_pressure;
  /// Minus the base pressure coefficient, against axial Mach number.
  CoefficientTable<Field> base_suction;
  /// Base pressure with engines over that without, against Mach number.
  CoefficientTable<Field> engine_on_base_ratio;
  /// Share of the load on a leading face, against thrust coefficient.
  CoefficientTable<Field> retained_face_share;
  /// F of eq. (32), against Mach number.
  CoefficientTable<Field> plate_level;
  /// Axial force of a grid fin on its frontal area, against Mach number.
  CoefficientTable<Field> grid_fin_axial;
  /// Normal-force slope of a grid fin on its frontal area, 1/rad.
  Field grid_fin_normal_slope;

  /// Host only. The values of the note.
  static AerodynamicCoefficients published()
  {
    AerodynamicCoefficients coefficients {};

    // NASA TR R-474, Fig. 1 (p. 75) to Mach 0.8 and above 1.6. Between them
    // Fig. 5 (p. 78): the peak of 2.1 that Fig. 1 has at Mach 1 does not appear
    // on bodies.
    coefficients.subcritical_crossflow_drag = table({
      {0.0, 1.20}, {0.2, 1.20}, {0.3, 1.22}, {0.4, 1.27}, {0.5, 1.35},
      {0.6, 1.48}, {0.7, 1.55}, {0.8, 1.51}, {0.87, 1.57}, {0.9, 1.55},
      {0.95, 1.52}, {1.0, 1.53}, {1.1, 1.62}, {1.2, 1.61}, {1.25, 1.57},
      {1.4, 1.51}, {1.5, 1.485}, {1.6, 1.455}, {1.8, 1.42}, {2.0, 1.41},
      {2.4, 1.36}, {2.8, 1.33}, {3.2, 1.31}, {3.6, 1.30}, {5.0, 1.265},
      {6.0, 1.25}});

    // TR R-474, Fig. 3 (p. 77), for a smooth cylinder at a Reynolds number of
    // 1e7. Other measurements at low speed reach 0.76 (Fig. 2). From Mach 0.6
    // on it is the curve above, where the boundary layer no longer matters.
    coefficients.supercritical_crossflow_drag = table({
      {0.0, 0.53}, {0.25, 0.53}, {0.30, 0.54}, {0.35, 0.57}, {0.40, 0.61},
      {0.45, 0.76}, {0.50, 1.10},
      {0.6, 1.48}, {0.7, 1.55}, {0.8, 1.51}, {0.87, 1.57}, {0.9, 1.55},
      {0.95, 1.52}, {1.0, 1.53}, {1.1, 1.62}, {1.2, 1.61}, {1.25, 1.57},
      {1.4, 1.51}, {1.5, 1.485}, {1.6, 1.455}, {1.8, 1.42}, {2.0, 1.41},
      {2.4, 1.36}, {2.8, 1.33}, {3.2, 1.31}, {3.6, 1.30}, {5.0, 1.265},
      {6.0, 1.25}});

    // TR R-474, Fig. 4 (p. 77), against length over diameter, measured at a
    // Reynolds number of 88 000. Interpolated in the logarithm of the ratio.
    // ESTIMATE above the critical Reynolds number, where it was not measured.
    coefficients.low_speed_end_factor = table({
      {std::log(1.0), 0.53}, {std::log(2.0), 0.57}, {std::log(3.0), 0.61},
      {std::log(5.0), 0.62}, {std::log(10.0), 0.68}, {std::log(20.0), 0.76},
      {std::log(40.0), 0.82}});

    // TR R-474, Fig. 6 (p. 78): no loss from Mach 0.8.
    coefficients.end_effect_share = table({
      {0.0, 1.0}, {0.4, 0.90}, {0.5, 0.76}, {0.6, 0.58}, {0.7, 0.32},
      {0.8, 0.0}});

    // The first value is potential flow, the last Newtonian.
    // ESTIMATE between them: reduced for this library from the axial force of
    // one body, N3C1 in NASA TM X-3128, Fig. 27(c) (p. 86), scatter 1.
    coefficients.crossflow_axial_pressure = table({
      {0.0, -2.0 * std::numbers::pi}, {0.6, -6.2}, {0.9, -4.9}, {1.2, -1.0},
      {1.5, 0.7}, {2.0, 2.3}, {3.0, 2.76}, {5.0, 2.84}});

    // To 1.25: Hart, NACA RM L52E06, the body without fins. Above: NASA
    // TN D-6996, Fig. 8 (p. 11), after Love.
    coefficients.base_suction = table({
      {0.0, 0.156}, {0.9, 0.156}, {0.93, 0.16}, {1.0, 0.215}, {1.05, 0.24},
      {1.1, 0.226}, {1.25, 0.224}, {1.5, 0.17}, {2.0, 0.148}, {2.5, 0.12},
      {3.0, 0.098}, {4.0, 0.068}, {5.0, 0.048}, {6.0, 0.036}, {7.0, 0.028},
      {8.0, 0.022}});

    // The external tank of the Space Shuttle, NASA CR-150889, Fig. 8-2
    // (p. 8-8), to Mach 1.4.
    // ESTIMATE: the zero at Mach 2 and above. In flight the base pressure of
    // that tank and of Artemis I crosses the ambient pressure and stays above
    // it (NTRS 20240000053, slides 12 and 13), by an amount that is not
    // published.
    coefficients.engine_on_base_ratio = table({
      {0.6, 1.10}, {0.8, 1.065}, {0.9, 1.08}, {0.95, 1.19}, {1.0, 1.06},
      {1.1, 0.89}, {1.15, 0.88}, {1.25, 0.82}, {1.4, 0.785}, {2.0, 0.0}});

    // Jarvinen & Adams, NASA CR-124720, Figs. 32, 33 and 53 to 55, the mean
    // from Mach 0.6 to 2, over thrust per dynamic pressure and area.
    // ESTIMATE for a flat base: measured on a 60 degree cone with one nozzle,
    // scatter 0.3. Three nozzles near the rim keep 0.91 at 1.05, 0.35 at 1.66
    // and none at 2.9.
    coefficients.retained_face_share = table({
      {0.0, 1.0}, {0.5, 0.40}, {1.0, 0.23}, {2.0, 0.08}, {4.0, 0.0}});

    // At low speed 1.11 + 0.018 AR of NASA TM-82944, eq. (12), for an aspect
    // ratio of 1 to 2; from Mach 1.6 to 4.6 a fit to the rectangular wings of
    // NASA TP-1889, Fig. 14; Newtonian at Mach 8.
    // ESTIMATE between Mach 0 and 1.6: no data for large angles were found.
    coefficients.plate_level = table({
      {0.0, 1.14}, {1.0, 1.14}, {1.6, 1.32}, {2.16, 1.16}, {2.86, 1.09},
      {3.5, 1.08}, {4.6, 1.035}, {8.0, 1.0}});

    // A quarter of the increment for four fins in NTRS 20110013520, Fig. 18
    // (p. 11), on 30 800 in^2, times 30 800 / 3030.
    // ESTIMATE for any other lattice than the one tested.
    coefficients.grid_fin_axial = table({
      {0.5, 0.353}, {0.7, 0.43}, {0.9, 0.61}, {1.1, 0.74}, {1.3, 0.546},
      {1.6, 0.546}, {1.8, 0.475}, {2.0, 0.437}, {2.5, 0.406}});

    // 0.060 at 14.7 degrees and Mach 0.9 on 30 800 in^2 in Fig. 23 (p. 14) of
    // the same paper, times 30 800 / 3030. Fig. 12 shows no change from Mach
    // 0.5 to 2.5.
    // ESTIMATE beyond 15 degrees and for any other lattice.
    coefficients.grid_fin_normal_slope = static_cast<Field>(2.4);

    return coefficients;
  }

  /// C_dn of a long cylinder, eq. (16), from the Mach number and the Reynolds
  /// number of the crossflow, the latter on the diameter.
  COSMOS_HOST_DEVICE Field crossflow_drag(
    const Field crossflow_mach,
    const Field crossflow_reynolds) const
  {
    const Field supercritical {logarithmic_smooth_step(
      crossflow_reynolds,
      static_cast<Field>(subcritical_reynolds_number),
      static_cast<Field>(supercritical_reynolds_number))};
    const Field laminar {subcritical_crossflow_drag.value(crossflow_mach)};
    const Field turbulent {supercritical_crossflow_drag.value(crossflow_mach)};
    return laminar + supercritical * (turbulent - laminar);
  }

  /// eta of eq. (16) from the crossflow Mach number and the factor of the body
  /// at low speed.
  COSMOS_HOST_DEVICE Field end_factor(
    const Field crossflow_mach,
    const Field low_speed_factor) const
  {
    const Field one {static_cast<Field>(1)};
    return one -
      (one - low_speed_factor) * end_effect_share.value(crossflow_mach);
  }

private:

  static CoefficientTable<Field> table(
    const std::initializer_list<std::pair<double, double>> knots)
  {
    std::vector<Field> abscissae {};
    std::vector<Field> ordinates {};
    for (const std::pair<double, double>& knot : knots)
    {
      abscissae.push_back(static_cast<Field>(knot.first));
      ordinates.push_back(static_cast<Field>(knot.second));
    }
    return CoefficientTable<Field>::from_knots(abscissae, ordinates);
  }
};

static_assert(std::is_trivially_copyable_v<AerodynamicCoefficients<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_COEFFICIENTS_H
