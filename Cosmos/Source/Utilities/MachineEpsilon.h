//------------------------------------------------------------------------------
/// \file MachineEpsilon.h
/// \brief The distance from 1 to the next larger number, for host and device.
///
/// std::numeric_limits<Field>::epsilon() is a constexpr host function, and nvcc
/// does not let device code call one (CUDA C++ Programming Guide 13.0.2,
/// sections 18.5.22.4 and 18.5.22.5). Device code may read the value of a
/// scalar constant at namespace scope, which this is.
//------------------------------------------------------------------------------
#ifndef UTILITIES_MACHINE_EPSILON_H
#define UTILITIES_MACHINE_EPSILON_H

#include <concepts>
#include <limits>

namespace Utilities
{

template <std::floating_point Field>
inline constexpr Field MACHINE_EPSILON {std::numeric_limits<Field>::epsilon()};

} // namespace Utilities

#endif // UTILITIES_MACHINE_EPSILON_H
