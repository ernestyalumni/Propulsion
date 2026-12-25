#include "Astrodynamics/Ephemeris.h"

#include "gtest/gtest.h"

#include <cmath>
#include <limits>

using Algebra::Modules::Vectors::Vector3;
using Astrodynamics::Ephemeris::moon_position_km;
using Astrodynamics::Ephemeris::sun_position_km;

namespace
{

void expect_vector(const Vector3<double>& value, const Vector3<double>& expected)
{
  EXPECT_NEAR(value.x(), expected.x(), 1e-3);
  EXPECT_NEAR(value.y(), expected.y(), 1e-3);
  EXPECT_NEAR(value.z(), expected.z(), 1e-3);
}

} // namespace

TEST(Ephemeris, SunAtJ2000)
{
  const Vector3<double> sun {sun_position_km(0.0)};
  expect_vector(sun, Vector3<double>{26493237.736087766, -132755465.69393678, -57556538.13923584});
  EXPECT_NEAR(sun.norm(), 147100851.1189796, 1e-4);
}

TEST(Ephemeris, SunOneTenthCentury)
{
  expect_vector(
    sun_position_km(0.1),
    Vector3<double>{26326989.244013745, -132784763.32792433, -57565719.052258246});
}

TEST(Ephemeris, MoonAtJ2000)
{
  const Vector3<double> moon {moon_position_km(0.0)};
  expect_vector(moon, Vector3<double>{-291746.79226783756, -266658.77882179327, -75833.17849715524});
  EXPECT_NEAR(moon.norm(), 402459.64528420015, 1e-6);
}

TEST(Ephemeris, MoonOneTenthCentury)
{
  expect_vector(
    moon_position_km(0.1),
    Vector3<double>{-81730.31101669706, 319769.62099401816, 143911.02008881565});
  EXPECT_THROW(sun_position_km(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}
