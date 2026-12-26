//------------------------------------------------------------------------------
/// \file Capacities.h
/// \brief Sizes of the fixed arrays of a flight, and small choices that several
///   files share.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 15.
/// Rust twins: the constants of cosmos_flight::simulation.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_CAPACITIES_H
#define FLIGHT_SIMULATION_CAPACITIES_H

#include "Dynamics/AttitudeControl/Allocation.h"

namespace Flight
{
namespace Simulation
{

using Dynamics::AttitudeControl::ENGINE_CAPACITY;

/// Most tanks of one vehicle, header tanks included.
inline constexpr int TANK_CAPACITY {6};
/// Most knots of the table of one tank.
inline constexpr int TANK_KNOT_CAPACITY {12};
/// Particles that stand for the liquid at one knot: two for the part that is
/// fixed to the tank, then the slosh mass.
inline constexpr int TANK_PARTICLE_COUNT {3};
/// Most different stations of gimbal points.
inline constexpr int ENGINE_SECTION_CAPACITY {4};
/// Most aerodynamic strips along the body.
inline constexpr int STRIP_CAPACITY {48};
/// Most flat faces across the body: base, interstage ring, blunt top.
inline constexpr int END_FACE_CAPACITY {4};
/// Most flaps and grid fins together.
inline constexpr int SURFACE_CAPACITY {8};
/// Most stations at which the bending moment is recorded.
inline constexpr int LOAD_STATION_CAPACITY {32};
/// Most filters in a row on one axis of the attitude loop.
inline constexpr int FILTER_CAPACITY {3};
/// Most engine failures of one flight.
inline constexpr int ENGINE_FAILURE_CAPACITY {4};

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_CAPACITIES_H
