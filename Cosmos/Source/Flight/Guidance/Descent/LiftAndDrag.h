//------------------------------------------------------------------------------
/// \file LiftAndDrag.h
/// \brief What guidance knows about the aerodynamics of an entry vehicle.
///
/// Rust twin: cosmos_flight::guidance::descent::lift_and_drag.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_LIFT_AND_DRAG_H
#define FLIGHT_GUIDANCE_DESCENT_LIFT_AND_DRAG_H

#include "Flight/Guidance/Descent/Common.h"
#include "Numerical/Interpolation/FixedTable.h"
#include "Utilities/HostDevice.h"

#include <concepts>
#include <vector>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// Lift and drag per dynamic pressure and mass, C_L S / m and C_D S / m,
/// against Mach number.
///
/// The angle of attack follows a schedule in speed, so at each Mach number the
/// trimmed vehicle has one lift and one drag. The mass is that of the entry,
/// during which no engine runs; for another mass the table is another one.
template <std::floating_point Field, int CAPACITY>
struct LiftAndDrag
{
  Numerical::Interpolation::FixedTable<Field, CAPACITY> lift_table;
  Numerical::Interpolation::FixedTable<Field, CAPACITY> drag_table;

  /// From up to CAPACITY Mach numbers in increasing order, with lift (zero or
  /// more) and drag (above zero) per dynamic pressure and mass in m^2/kg. Host
  /// only.
  /// \throws std::invalid_argument for other numbers.
  static LiftAndDrag create(
    const std::vector<Field>& mach,
    const std::vector<Field>& lift,
    const std::vector<Field>& drag)
  {
    for (const Field value : lift)
    {
      Details::checked_not_negative(value, "lift");
    }
    for (const Field value : drag)
    {
      Details::checked_positive(value, "drag");
    }
    using Table = Numerical::Interpolation::FixedTable<Field, CAPACITY>;
    return LiftAndDrag {
      Table::from_knots(mach, lift), Table::from_knots(mach, drag)};
  }

  /// m^2/kg, linear between the Mach numbers of the table and constant beyond.
  COSMOS_HOST_DEVICE Field lift(const Field mach) const
  {
    return lift_table.value(mach);
  }

  /// m^2/kg, linear between the Mach numbers of the table and constant beyond.
  COSMOS_HOST_DEVICE Field drag(const Field mach) const
  {
    return drag_table.value(mach);
  }
};

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_LIFT_AND_DRAG_H
