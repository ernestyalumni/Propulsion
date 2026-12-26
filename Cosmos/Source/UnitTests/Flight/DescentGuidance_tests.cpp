#include "Flight/Guidance/Descent/BellyFlop.h"
#include "Flight/Guidance/Descent/DivertReach.h"
#include "Flight/Guidance/Descent/EntryGuidance.h"
#include "Flight/Guidance/Descent/LandingGuidance.h"
#include <gtest/gtest.h>
using namespace Flight::Guidance::Descent;
namespace FG = Flight::Guidance;
template struct Flight::Guidance::Descent::EntryGuidance<double, 4>;
TEST(DescentGuidance, Instantiates)
{
  auto a = &landing_guidance<double>; auto b = &divert_reach<float>;
  auto c = &belly_flop_guidance<double>; auto d = &straight_fall_miss<float>;
  auto e = &natural_displacement<double>; auto f = &landing_ignition<double>;
  EXPECT_TRUE(a && b && c && d && e && f);
}
