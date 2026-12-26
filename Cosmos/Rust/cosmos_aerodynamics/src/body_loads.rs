//! The load on every part of a vehicle in every regime: strips, ends, flaps and
//! grid fins. Note, sections 5 to 9.
//!
//! The caller gives each part the velocity of its own place relative to the
//! air, so rotation, bending and wind shear need no other input.
//! C++ twin: `Aerodynamics/BodyLoads.h`.

// `!(x > 0)` also refuses a value that is not a number, and a load passes one
// on instead of returning zero.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, scale, zero_vector, Vector3};

use crate::axial_force::{
  leading_face_pressure_coefficient, skin_friction_coefficient,
  windward_slope_pressure_coefficient, EngineExhaust};
use crate::blending::{
  smooth_step, NEWTONIAN_BLEND_END_MACH, NEWTONIAN_BLEND_START_MACH};
use crate::coefficients::AerodynamicCoefficients;
use crate::compressible_flow::{
  stagnation_pressure_coefficient, vacuum_pressure_coefficient};
use crate::environment::AerodynamicEnvironment;
use crate::flap::{plate_normal_force_coefficient, FlapLoad, FlapSurface};
use crate::free_molecular::{
  bridging_weights, BridgingWeights, MolecularStream};
use crate::grid_fin::GridFin;
use crate::newtonian::newtonian_strip_force;
use crate::slender_body::{
  crossflow_strip_force, leading_end_force, potential_strip_force, ward_factor};
use crate::strip::{AerodynamicLoad, AerodynamicStrip, EndFace, LocalFlow};
use crate::AerodynamicsError;

/// What the parts of one body share: its size, which sets Reynolds number,
/// Knudsen number and the effect of its ends, and the coefficients. Plain data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyAerodynamics<T>
{
  diameter: T,
  length: T,
  /// `eta_0` of eq. (16) at the fineness ratio of the body.
  low_speed_end_factor: T,
  coefficients: AerodynamicCoefficients<T>,
}

/// Numbers of the flow past one point of the axis.
struct StreamNumbers<T>
{
  density: T,
  gamma: T,
  /// u, m/s.
  axial_velocity: T,
  /// W, m/s.
  crossflow_speed: T,
  /// V, m/s.
  speed: T,
  mach: T,
  axial_mach: T,
  /// Pa: of V, of u and of W.
  dynamic_pressure: T,
  axial_dynamic_pressure: T,
  crossflow_dynamic_pressure: T,
  /// `w` of eq. (23).
  newtonian_share: T,
}

impl<T: RealField> StreamNumbers<T>
{
  fn new(velocity: &Vector3<T>, environment: &AerodynamicEnvironment<T>) -> Self
  {
    let air = &environment.atmosphere;
    let half_density = T::from_f64(0.5) * air.density;
    let [u, v, w] = *velocity;
    let crossflow_squared = v * v + w * w;
    let speed_squared = u * u + crossflow_squared;
    let speed = speed_squared.square_root();
    let mach = speed / air.speed_of_sound;
    Self {
      density: air.density,
      gamma: air.heat_capacity_ratio,
      axial_velocity: u,
      crossflow_speed: crossflow_squared.square_root(),
      speed,
      mach,
      axial_mach: u.absolute_value() / air.speed_of_sound,
      dynamic_pressure: half_density * speed_squared,
      axial_dynamic_pressure: half_density * u * u,
      crossflow_dynamic_pressure: half_density * crossflow_squared,
      newtonian_share: smooth_step(
        mach, T::from_f64(NEWTONIAN_BLEND_START_MACH),
        T::from_f64(NEWTONIAN_BLEND_END_MACH)),
    }
  }
}

impl<T: RealField> BodyAerodynamics<T>
{
  /// From the reference diameter and the length of the body, m, and the
  /// coefficients, `AerodynamicCoefficients::published()` unless better ones
  /// are known.
  pub fn new(
    diameter: T,
    length: T,
    coefficients: AerodynamicCoefficients<T>,
  ) -> Result<Self, AerodynamicsError>
  {
    let positive = |x: T| x > T::zero() && x.is_finite();
    if !(positive(diameter) && positive(length))
    {
      return Err(AerodynamicsError::NonPositiveLength);
    }
    Ok(Self {
      diameter,
      length,
      low_speed_end_factor: coefficients.low_speed_end_factor
        .value((length / diameter).natural_logarithm()),
      coefficients,
    })
  }

  /// m.
  pub fn diameter(&self) -> T { self.diameter }

  /// m.
  pub fn length(&self) -> T { self.length }

  pub fn coefficients(&self) -> &AerodynamicCoefficients<T>
  {
    &self.coefficients
  }

  /// The share of free-molecular flow, from the mean free path over the
  /// diameter.
  pub fn bridging(&self, environment: &AerodynamicEnvironment<T>)
    -> BridgingWeights<T>
  {
    bridging_weights(environment.atmosphere.mean_free_path / self.diameter)
  }

  /// The load on a strip about the point of the axis at its station, from the
  /// flow there. Eq. (29) over eqs. (10), (12), (15), (17) and (27).
  pub fn strip_load(
    &self,
    strip: &AerodynamicStrip<T>,
    flow: &LocalFlow<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> AerodynamicLoad<T>
  {
    let share = self.bridging(environment);
    let continuum = if share.axial < T::one() || share.normal < T::one()
    {
      strip.pressure_load(&self.continuum_strip_force(strip, flow, environment))
    }
    else
    {
      AerodynamicLoad::zero()
    };
    if share.axial == T::zero() && share.normal == T::zero()
    {
      return continuum;
    }
    let molecular =
      MolecularStream::new(&flow.velocity, environment).strip_load(strip);
    bridged(&continuum, &molecular, &share)
  }

  fn continuum_strip_force(
    &self,
    strip: &AerodynamicStrip<T>,
    flow: &LocalFlow<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> Vector3<T>
  {
    let stream = StreamNumbers::new(&flow.velocity, environment);
    if stream.speed == T::zero()
    {
      return zero_vector();
    }
    let one = T::one();
    let friction = [self.skin_friction(strip, &stream, environment),
      T::zero(), T::zero()];
    let share = stream.newtonian_share;
    let mut force = friction;
    // a share that is not a number has to show in the load
    if !(share >= one)
    {
      let part = self.slender_strip_force(strip, flow, &stream, environment);
      force = add_scaled(&force, one - share, &part);
    }
    if share > T::zero()
    {
      let part = newtonian_strip_force(
        strip, &flow.velocity, stream.density,
        stagnation_pressure_coefficient(stream.mach, stream.gamma));
      force = add_scaled(&force, share, &part);
    }
    force
  }

  /// Friction of the axial stream, last term of eq. (17), N along x.
  fn skin_friction(
    &self,
    strip: &AerodynamicStrip<T>,
    stream: &StreamNumbers<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> T
  {
    let u = stream.axial_velocity;
    let reynolds = stream.density * u.absolute_value() * self.length
      / environment.atmosphere.dynamic_viscosity;
    let coefficient = skin_friction_coefficient(
      stream.axial_mach, reynolds, environment.wall_temperature_ratio(),
      environment.atmosphere.temperature);
    // half rho u |u| on the wetted area 2 pi r L
    -stream.density * u * u.absolute_value() * coefficient
      * T::pi() * strip.radius * strip.length
  }

  /// Lateral force of eqs. (12) and (15), and pressures of eq. (17).
  fn slender_strip_force(
    &self,
    strip: &AerodynamicStrip<T>,
    flow: &LocalFlow<T>,
    stream: &StreamNumbers<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> Vector3<T>
  {
    let air = &environment.atmosphere;
    let potential = potential_strip_force(
      strip, flow, stream.density,
      ward_factor(stream.axial_velocity, stream.speed));
    let crossflow_mach = stream.crossflow_speed / air.speed_of_sound;
    let crossflow_reynolds = stream.density * stream.crossflow_speed
      * self.diameter / air.dynamic_viscosity;
    let section_drag = self.coefficients
      .end_factor(crossflow_mach, self.low_speed_end_factor)
      * self.coefficients.crossflow_drag(crossflow_mach, crossflow_reynolds);
    let separated = crossflow_strip_force(
      strip, &flow.velocity, stream.density, section_drag);
    let mut force = add(&potential, &separated);
    // r r' L, half the change of radius squared, m^2
    let frontal = strip.radius * strip.radius_slope * strip.length;
    let windward = stream.axial_velocity * strip.radius_slope < T::zero();
    let slope_pressure = if windward
    {
      windward_slope_pressure_coefficient(
        stream.axial_mach,
        strip.radius_slope.absolute_value()
          / strip.slant_squared().square_root(),
        stream.gamma)
    }
    else
    {
      self.lee_pressure_coefficient(stream)
    };
    force[0] = frontal * (T::from_f64(2.0) * T::pi() * slope_pressure
        * stream.axial_dynamic_pressure
      + self.coefficients.crossflow_axial_pressure.value(stream.mach)
        * stream.crossflow_dynamic_pressure);
    force
  }

  /// Pressure coefficient on a lee side or base, eq. (20), on the axial dynamic
  /// pressure. Never below a vacuum.
  fn lee_pressure_coefficient(&self, stream: &StreamNumbers<T>) -> T
  {
    -self.coefficients.base_suction.value(stream.axial_mach)
      .minimum(vacuum_pressure_coefficient(stream.axial_mach, stream.gamma))
  }

  /// The load on a flat end about its centre, from the velocity there in m/s:
  /// eqs. (14), (20), (21), (22), (23) and (25). `exhaust` is that of the
  /// engines on this end; their thrust is not part of the load.
  pub fn end_face_load(
    &self,
    face: &EndFace<T>,
    velocity: &Vector3<T>,
    exhaust: &EngineExhaust<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> AerodynamicLoad<T>
  {
    let share = self.bridging(environment);
    let mut continuum = AerodynamicLoad::zero();
    let stream = StreamNumbers::new(velocity, environment);
    if stream.speed != T::zero()
    {
      continuum.force = if face.outward() * stream.axial_velocity > T::zero()
      {
        self.leading_face_force(face, velocity, exhaust, &stream)
      }
      else
      {
        self.trailing_face_force(face, exhaust, &stream)
      };
    }
    if share.axial == T::zero() && share.normal == T::zero()
    {
      return continuum;
    }
    let normal = [face.outward(), T::zero(), T::zero()];
    let traction =
      MolecularStream::new(velocity, environment).traction(&normal);
    let molecular = AerodynamicLoad {
      force: scale(&traction, face.area()), moment: zero_vector() };
    bridged(&continuum, &molecular, &share)
  }

  fn leading_face_force(
    &self,
    face: &EndFace<T>,
    velocity: &Vector3<T>,
    exhaust: &EngineExhaust<T>,
    stream: &StreamNumbers<T>,
  ) -> Vector3<T>
  {
    let area = face.area();
    let slender_share = T::one() - stream.newtonian_share;
    let cosine = stream.axial_velocity.absolute_value() / stream.speed;
    let pressure = slender_share * stream.dynamic_pressure
        * leading_face_pressure_coefficient(stream.mach, cosine, stream.gamma)
      + stream.newtonian_share * stream.axial_dynamic_pressure
        * stagnation_pressure_coefficient(stream.mach, stream.gamma);
    let retained = self.coefficients.retained_face_share.value(
      exhaust.thrust_coefficient(stream.dynamic_pressure, area));
    let mut force = leading_end_force(
      area, velocity, stream.density,
      slender_share * ward_factor(stream.axial_velocity, stream.speed));
    force[0] = -face.outward() * retained * pressure * area;
    force
  }

  /// Eq. (22). ESTIMATE: that the effect of the engines grows with the thrust
  /// coefficient and is complete at 1.
  fn trailing_face_force(
    &self,
    face: &EndFace<T>,
    exhaust: &EngineExhaust<T>,
    stream: &StreamNumbers<T>,
  ) -> Vector3<T>
  {
    let area = face.area();
    let firing = exhaust.thrust_coefficient(stream.dynamic_pressure, area)
      .minimum(T::one());
    let ratio = self.coefficients.engine_on_base_ratio.value(stream.mach);
    let open = (area - exhaust.exit_area).maximum(T::zero());
    let effective_area = (T::one() - firing) * area + firing * ratio * open;
    let suction =
      -self.lee_pressure_coefficient(stream) * stream.axial_dynamic_pressure;
    [face.outward() * suction * effective_area, T::zero(), T::zero()]
  }

  /// The load on a flap at a deflection in rad, about its hinge position, from
  /// the velocity of its centroid relative to the air in m/s. Eqs. (29), (32),
  /// (33), (34) and (35).
  pub fn flap_load(
    &self,
    flap: &FlapSurface<T>,
    deflection: T,
    velocity: &Vector3<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> FlapLoad<T>
  {
    let share = self.bridging(environment);
    let one = T::one();
    let (chord, normal) = flap.axes(deflection);
    let mut load = AerodynamicLoad::zero();
    let speed = norm(velocity);
    if speed != T::zero() && !(share.normal >= one)
    {
      let air = &environment.atmosphere;
      let mach = speed / air.speed_of_sound;
      let normal_speed = dot(velocity, &normal);
      let coefficient = plate_normal_force_coefficient(
        mach, (normal_speed / speed).absolute_value().minimum(one),
        self.coefficients.plate_level.value(mach), air.heat_capacity_ratio);
      // the plate is pushed away from the side that leads
      let direction = if normal_speed < T::zero() { one } else { -one };
      let force = scale(&normal, (one - share.normal) * direction
        * T::from_f64(0.5) * air.density * speed * speed * flap.area
        * coefficient);
      load.force = force;
      load.moment =
        cross(&flap.center_of_pressure(deflection, velocity), &force);
    }
    if share.normal != T::zero() || share.axial != T::zero()
    {
      let traction =
        MolecularStream::new(velocity, environment).plate_traction(&normal);
      let along_normal = dot(&traction, &normal);
      // the part in the plane takes the weight of the axial force
      let mixed = add_scaled(
        &scale(&traction, share.axial),
        (share.normal - share.axial) * along_normal, &normal);
      let force = scale(&mixed, flap.area);
      let arm = scale(&chord, flap.centroid_distance);
      load = load.add(&AerodynamicLoad { force, moment: cross(&arm, &force) });
    }
    FlapLoad { load, hinge_moment: dot(&load.moment, &flap.hinge_axis) }
  }

  /// The force on a grid fin at a deflection in rad, N, at its position, from
  /// the velocity there relative to the air in m/s. Eq. (37). Without a
  /// free-molecular part.
  pub fn grid_fin_force(
    &self,
    fin: &GridFin<T>,
    deflection: T,
    velocity: &Vector3<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> Vector3<T>
  {
    let air = &environment.atmosphere;
    fin.force(
      deflection, velocity, air.density,
      self.coefficients.grid_fin_normal_slope,
      self.coefficients.grid_fin_axial
        .value(norm(velocity) / air.speed_of_sound))
  }
}

/// Eq. (29): x with the axial weight, the rest with the normal one.
fn bridged<T: RealField>(
  continuum: &AerodynamicLoad<T>,
  molecular: &AerodynamicLoad<T>,
  share: &BridgingWeights<T>,
) -> AerodynamicLoad<T>
{
  let mix = |a: T, b: T, weight: T| (T::one() - weight) * a + weight * b;
  let (a, b) = (&continuum.force, &molecular.force);
  let (p, q) = (&continuum.moment, &molecular.moment);
  AerodynamicLoad {
    force: [
      mix(a[0], b[0], share.axial),
      mix(a[1], b[1], share.normal),
      mix(a[2], b[2], share.normal),
    ],
    moment: [
      mix(p[0], q[0], share.normal),
      mix(p[1], q[1], share.normal),
      mix(p[2], q[2], share.normal),
    ],
  }
}
