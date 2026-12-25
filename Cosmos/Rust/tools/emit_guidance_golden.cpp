//------------------------------------------------------------------------------
/// \file emit_guidance_golden.cpp
/// \brief Golden vectors of the attitude constructions shared by the guidance
///   laws, from Cosmos/Source/Flight/Guidance, for the Rust twin
///   cosmos_flight::guidance::attitude_reference.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh guidance
//------------------------------------------------------------------------------
#include "Flight/Guidance/AttitudeReference.h"

#include <cstdio>
#include <string>

using namespace Algebra::FixedSize;
using namespace Flight::Guidance;

namespace
{

/// Columns: the function, its two directions, its two angles, the quaternion,
/// and the bank angle recovered from it.
void emit_attitude_reference()
{
  std::printf("# source: Cosmos/Source/Flight/Guidance/AttitudeReference.h\n");
  std::printf(
    "function\tax\tay\taz\tbx\tby\tbz\talpha\tbank\tw\tx\ty\tz\tfound_bank\n");
  const Vector3<double> first[] {
    {{7300.0, -900.0, 220.0}},
    {{-3.0, 0.2, -68.0}},
    {{0.0, 510.0, 0.0}},
    {{-1200.0, -2100.0, 640.0}},
    {{0.0, 0.0, -70.0}}};
  const Vector3<double> second[] {
    {{0.6, 0.0, 0.8}}, {{-0.48, 0.6, 0.64}}, {{0.0, 0.0, 1.0}}};
  for (const Vector3<double>& a : first)
  {
    for (const Vector3<double>& b : second)
    {
      const auto row = [&](
        const char* const name,
        const double alpha,
        const double bank,
        const Quaternion<double>& q)
      {
        std::printf("%s", name);
        for (const double value : {a[0], a[1], a[2], b[0], b[1], b[2], alpha,
          bank, q[0], q[1], q[2], q[3], bank_angle(q, a, b)})
        {
          std::printf("\t%.17g", value);
        }
        std::printf("\n");
      };
      row("nose", 0.0, 0.0, attitude_from_nose(a, b));
      for (const double alpha : {-0.4, 0.05, 1.2, 2.8})
      {
        for (const double bank : {-2.5, 0.0, 0.7})
        {
          row("wind", alpha, bank, attitude_from_wind_angles(a, b, alpha, bank));
        }
      }
    }
  }
}

} // namespace

int main(const int argc, const char* const* const argv)
{
  const std::string table {argc > 1 ? argv[1] : ""};
  if (table == "list")
  {
    std::printf("attitude_reference\n");
    return 0;
  }
  if (table == "attitude_reference")
  {
    emit_attitude_reference();
    return 0;
  }
  std::fprintf(stderr, "usage: emit_guidance_golden list|attitude_reference\n");
  return 1;
}
