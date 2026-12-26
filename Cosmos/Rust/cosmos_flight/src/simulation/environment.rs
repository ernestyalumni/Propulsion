//! Planet, air and wind around a flight. Note, section 6.1.
//!
//! C++ twin: `Flight/Simulation/FlightEnvironment.h`.

use cosmos_atmosphere::flight_condition::{
  air_relative_velocity, flight_condition_at_altitude, FlightCondition,
};
use cosmos_atmosphere::planet::{east_north_up, geodetic_position, Planet};
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_atmosphere::wind::{
  local_to_inertial, turbulence_velocity, DrydenParameters, DrydenState,
  EarthTurbulence, HorizontalWind, OneMinusCosineGust, WindProfile,
};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, matrix_vector_product, scale, zero_vector, Vector3,
};

use super::dispersions::FlightDispersions;

/// A discrete gust whose position is an altitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AltitudeGust<T: RealField>
{
  pub gust: OneMinusCosineGust<T>,
  /// Where it comes from, rad, clockwise from north.
  pub direction: T,
}

/// Where the intensity and the scale of turbulence come from.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum TurbulenceModel<T: RealField>
{
  Earth(EarthTurbulence<T>),
  /// The same at every height. For Mars nothing is published, so the numbers
  /// are the caller's to justify.
  Uniform(DrydenParameters<T>),
}

/// Everything outside the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightEnvironment<T: RealField>
{
  /// On Mars `Planet::mars().with_level_flattening()`: the air lies on level
  /// surfaces.
  pub planet: Planet<T>,
  pub atmosphere: PlanetaryAtmosphere<T>,
  pub wind: Option<WindProfile<T>>,
  pub gust: Option<AltitudeGust<T>>,
  pub turbulence: Option<TurbulenceModel<T>>,
  /// Altitude of the ground, m, from which turbulence counts its height.
  pub ground_altitude: T,
}

impl<T: RealField> FlightEnvironment<T>
{
  /// Still air.
  pub fn calm(planet: Planet<T>, atmosphere: PlanetaryAtmosphere<T>) -> Self
  {
    Self
    {
      planet,
      atmosphere,
      wind: None,
      gust: None,
      turbulence: None,
      ground_altitude: T::zero(),
    }
  }

  /// Turbulence at an altitude in m, if there is any.
  pub fn turbulence_parameters(
    &self,
    altitude: T) -> Option<DrydenParameters<T>>
  {
    self.turbulence.as_ref().map(|model| match model
    {
      TurbulenceModel::Earth(model) =>
        model.parameters_at(altitude - self.ground_altitude),
      TurbulenceModel::Uniform(parameters) => *parameters,
    })
  }

  /// The air around a point at an inertial position in m that moves with an
  /// inertial velocity in m/s, with the factors on wind and density applied.
  pub fn condition_at(
    &self,
    dispersions: &FlightDispersions<T>,
    turbulence: Option<&DrydenState<T>>,
    position: &Vector3<T>,
    velocity: &Vector3<T>) -> FlightCondition<T>
  {
    let geodetic = geodetic_position(&self.planet, position);
    let altitude = geodetic.altitude;
    let mean_wind = match &self.wind
    {
      Some(profile) => profile.wind_at(altitude),
      None => HorizontalWind { speed: T::zero(), direction: T::zero() },
    };
    let mut local = mean_wind.velocity();
    if let Some(gust) = &self.gust
    {
      let blowing = HorizontalWind
      {
        speed: gust.gust.speed(altitude),
        direction: gust.direction,
      };
      local = add(&local, &blowing.velocity());
    }
    let mut wind = if self.wind.is_some() || self.gust.is_some()
    {
      local_to_inertial(&geodetic, &scale(&local, dispersions.wind))
    }
    else
    {
      zero_vector()
    };
    if let (Some(state), Some(parameters)) =
      (turbulence, self.turbulence_parameters(altitude))
    {
      let relative =
        air_relative_velocity(&self.planet, &wind, position, velocity);
      let relative_local =
        matrix_vector_product(&east_north_up(&geodetic), &relative);
      let gusts = turbulence_velocity(
        &mean_wind, &parameters, state, &relative_local);
      wind = add_scaled(
        &wind, T::one(), &local_to_inertial(&geodetic, &gusts));
    }
    let mut condition = flight_condition_at_altitude(
      &self.planet, &self.atmosphere, altitude, &wind, position, velocity);
    let air = &mut condition.atmosphere;
    air.density = air.density * dispersions.density;
    air.pressure = air.pressure * dispersions.density;
    air.mean_free_path = air.mean_free_path / dispersions.density;
    condition.dynamic_pressure =
      condition.dynamic_pressure * dispersions.density;
    condition
  }
}
