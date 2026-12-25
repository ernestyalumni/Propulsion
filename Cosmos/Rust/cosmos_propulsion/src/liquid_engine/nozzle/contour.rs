//! The wall of a bell nozzle: a circular arc on each side of the throat and
//! Rao's parabola from the inflection point to the exit.
//!
//! Origin at the centre of the throat, x downstream, lengths in m, angles in
//! rad. The parabola is canted: it is fixed by its two end points and the wall
//! angles there, and it is a quadratic Bezier curve whose control point is
//! where the two tangents meet (section 5 of the note). The angles come from
//! charts (Sutton 9e Fig. 3-13, p. 77; Humble Fig. 5.25, p. 225) and are
//! inputs. The curve is a wall for any admissible pair; only a good pair makes
//! it a good nozzle.
//!
//! Slope and radius are continuous everywhere; the curvature jumps at the
//! throat and at the inflection point. Humble p. 224; Sutton pp. 76-78; NASA
//! SP-8120. C++ twin: `Propulsion/LiquidRocketEngine/Nozzle/Contour.h`.

use cosmos_numerical::field::RealField;

use super::divergence::contoured_divergence_factor;
use super::NozzleError;

/// Radius of the arc upstream of the throat over the throat radius, Humble
/// p. 224 after Rao.
pub const RAO_UPSTREAM_ARC_RATIO: f64 = 1.5;

/// Radius of the arc downstream of the throat over the throat radius, Humble
/// p. 224 after Rao. Sutton (p. 77) and NASA SP-8120 (p. 11) use 0.4.
pub const RAO_DOWNSTREAM_ARC_RATIO: f64 = 0.382;

/// Half-angle of the cone whose length is "100 %" (Sutton p. 75, Humble
/// p. 224).
pub const REFERENCE_CONE_HALF_ANGLE_DEGREES: f64 = 15.0;

/// Panels of the five-point Gauss-Legendre rule for arc length and surface. The
/// relative error is below 1e-13 for the bells of Sutton Table 3-3 and below
/// 2e-8 for the most sharply bent wall of the family in section 5.4 of the
/// note.
pub const QUADRATURE_PANELS: usize = 32;

/// Length of the 15-degree cone from the throat radius to the exit radius, m.
/// No throat arc, as in Humble Eq. 5.41 and Sutton Table 3-3.
pub fn reference_cone_length<T: RealField>(
  throat_radius: T,
  expansion_ratio: T,
) -> T
{
  let degrees = T::from_f64(REFERENCE_CONE_HALF_ANGLE_DEGREES);
  let half_angle = degrees * T::pi() / T::from_f64(180.0);
  throat_radius * (expansion_ratio.square_root() - T::one())
    / half_angle.tangent()
}

/// Radius and slope of the wall at one axial position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallPoint<T: RealField>
{
  /// Distance from the axis, m.
  pub radius: T,
  /// dy/dx, the tangent of the wall angle.
  pub slope: T,
}

/// A circular arc that touches the throat plane and turns the wall through an
/// angle; a surface of revolution about the nozzle axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThroatArc<T: RealField>
{
  throat_radius: T,
  radius: T,
  angle: T,
}

impl<T: RealField> ThroatArc<T>
{
  /// Throat radius and arc radius in m, turning angle in [0, pi/2] rad.
  pub fn new(throat_radius: T, radius: T, angle: T) -> Result<Self, NozzleError>
  {
    if !(throat_radius > T::zero() && throat_radius.is_finite())
    {
      return Err(NozzleError::NonPositiveThroatRadius);
    }
    if !(radius > T::zero() && radius.is_finite())
    {
      return Err(NozzleError::NonPositiveArcRadius);
    }
    if !(angle >= T::zero() && angle <= T::pi() / T::from_f64(2.0))
    {
      return Err(NozzleError::InvalidWallAngle);
    }
    Ok(Self { throat_radius, radius, angle })
  }

  /// Of the arc itself, m.
  pub fn radius(&self) -> T
  {
    self.radius
  }

  /// Through which the arc turns the wall, rad.
  pub fn angle(&self) -> T
  {
    self.angle
  }

  /// Distance along the axis from the throat to the end of the arc, m.
  pub fn axial_extent(&self) -> T
  {
    self.radius * self.angle.sine()
  }

  /// Distance of the end of the arc from the axis, m.
  pub fn end_radius(&self) -> T
  {
    self.throat_radius + self.radius * (T::one() - self.angle.cosine())
  }

  /// Length along the wall, m.
  pub fn length(&self) -> T
  {
    self.radius * self.angle
  }

  /// Area of the surface of revolution, m^2.
  pub fn surface_area(&self) -> T
  {
    let centre = self.throat_radius + self.radius;
    T::from_f64(2.0)
      * T::pi()
      * self.radius
      * (centre * self.angle - self.radius * self.angle.sine())
  }

  /// Volume between the throat plane and the end of the arc, m^3.
  pub fn volume(&self) -> T
  {
    let radius = self.radius;
    let centre = self.throat_radius + radius;
    let sine = self.angle.sine();
    let cosine = self.angle.cosine();
    T::pi()
      * radius
      * (centre * centre * sine - centre * radius * (self.angle + sine * cosine)
        + radius * radius * (sine - sine * sine * sine / T::from_f64(3.0)))
  }

  /// The wall at a distance from the throat plane in [0, axial extent].
  fn wall_point(&self, distance: T) -> WallPoint<T>
  {
    let height =
      (self.radius * self.radius - distance * distance).square_root();
    WallPoint {
      radius: self.throat_radius + self.radius - height,
      slope: distance / height,
    }
  }
}

/// What fixes a bell. Radii in m, angles in rad.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellContourParameters<T: RealField>
{
  pub throat_radius: T,
  /// Exit over throat area, above 1.
  pub expansion_ratio: T,
  /// Throat-to-exit length over that of the 15-degree cone, the percent bell.
  pub length_fraction: T,
  /// Wall angle where the arc hands over to the parabola.
  pub inflection_angle: T,
  /// Wall angle at the exit, in [0, inflection angle).
  pub exit_angle: T,
  /// Wall angle where the convergent cone meets the upstream arc.
  pub convergence_angle: T,
  /// Arc radii over the throat radius; Rao's are 1.5 and 0.382.
  pub upstream_arc_ratio: T,
  pub downstream_arc_ratio: T,
}

/// A bell contour. Lengths, area and volume are those of the divergent part,
/// from the throat plane to the exit plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellContour<T: RealField>
{
  throat_radius: T,
  upstream_arc: ThroatArc<T>,
  downstream_arc: ThroatArc<T>,
  inflection_point: [T; 2],
  control_point: [T; 2],
  exit_point: [T; 2],
  exit_angle: T,
}

impl<T: RealField> BellContour<T>
{
  pub fn new(parameters: BellContourParameters<T>) -> Result<Self, NozzleError>
  {
    let zero = T::zero();
    let throat_radius = parameters.throat_radius;
    let expansion_ratio = parameters.expansion_ratio;
    let length_fraction = parameters.length_fraction;
    if !(expansion_ratio > T::one() && expansion_ratio.is_finite())
    {
      return Err(NozzleError::InvalidExpansionRatio);
    }
    if !(length_fraction > zero && length_fraction.is_finite())
    {
      return Err(NozzleError::NonPositiveLengthFraction);
    }
    if !(parameters.exit_angle >= zero
      && parameters.exit_angle < parameters.inflection_angle
      && parameters.inflection_angle < T::pi() / T::from_f64(2.0))
    {
      return Err(NozzleError::InvalidWallAngle);
    }
    let upstream_arc = ThroatArc::new(
      throat_radius,
      parameters.upstream_arc_ratio * throat_radius,
      parameters.convergence_angle,
    )?;
    let downstream_arc = ThroatArc::new(
      throat_radius,
      parameters.downstream_arc_ratio * throat_radius,
      parameters.inflection_angle,
    )?;
    let inflection_point =
      [downstream_arc.axial_extent(), downstream_arc.end_radius()];
    let exit_point = [
      length_fraction * reference_cone_length(throat_radius, expansion_ratio),
      expansion_ratio.square_root() * throat_radius,
    ];
    let inflection_slope = parameters.inflection_angle.tangent();
    let exit_slope = parameters.exit_angle.tangent();
    let run = exit_point[0] - inflection_point[0];
    let rise = exit_point[1] - inflection_point[1];
    if !(run > zero && rise > exit_slope * run && rise < inflection_slope * run)
    {
      return Err(NozzleError::MeanSlopeOutsideWallAngles);
    }
    let advance = (rise - exit_slope * run) / (inflection_slope - exit_slope);
    Ok(Self {
      throat_radius,
      upstream_arc,
      downstream_arc,
      inflection_point,
      control_point: [
        inflection_point[0] + advance,
        inflection_point[1] + inflection_slope * advance,
      ],
      exit_point,
      exit_angle: parameters.exit_angle,
    })
  }

  pub fn throat_radius(&self) -> T
  {
    self.throat_radius
  }

  pub fn exit_radius(&self) -> T
  {
    self.exit_point[1]
  }

  /// Axial distance from the throat plane to the exit plane, m.
  pub fn length(&self) -> T
  {
    self.exit_point[0]
  }

  pub fn upstream_arc(&self) -> &ThroatArc<T>
  {
    &self.upstream_arc
  }

  pub fn downstream_arc(&self) -> &ThroatArc<T>
  {
    &self.downstream_arc
  }

  /// (x, y) where the arc hands over to the parabola, m.
  pub fn inflection_point(&self) -> [T; 2]
  {
    self.inflection_point
  }

  /// (x, y) where the tangents at the inflection point and the exit meet, m.
  pub fn control_point(&self) -> [T; 2]
  {
    self.control_point
  }

  /// (x, y) of the exit lip, m.
  pub fn exit_point(&self) -> [T; 2]
  {
    self.exit_point
  }

  /// A = Q - N and B = N - 2 Q + E of P(t) = N + 2 A t + B t^2, Eq. (5.3).
  fn coefficients(&self) -> ([T; 2], [T; 2])
  {
    let two = T::from_f64(2.0);
    let start = self.inflection_point;
    let control = self.control_point;
    let end = self.exit_point;
    (
      [control[0] - start[0], control[1] - start[1]],
      [
        start[0] - two * control[0] + end[0],
        start[1] - two * control[1] + end[1],
      ],
    )
  }

  /// Radius and slope at an axial position between the end of the upstream arc
  /// (negative) and the exit; `None` where there is no wall.
  pub fn wall_point(&self, axial_position: T) -> Option<WallPoint<T>>
  {
    let zero = T::zero();
    if axial_position <= zero
    {
      let distance = -axial_position;
      if !(distance <= self.upstream_arc.axial_extent())
      {
        return None;
      }
      let point = self.upstream_arc.wall_point(distance);
      return Some(WallPoint { radius: point.radius, slope: -point.slope });
    }
    if axial_position <= self.inflection_point[0]
    {
      return Some(self.downstream_arc.wall_point(axial_position));
    }
    if !(axial_position <= self.exit_point[0])
    {
      return None;
    }
    let (a, b) = self.coefficients();
    let run = axial_position - self.inflection_point[0];
    let parameter = run / (a[0] + (a[0] * a[0] + b[0] * run).square_root());
    let two = T::from_f64(2.0);
    Some(WallPoint {
      radius: self.inflection_point[1]
        + parameter * (two * a[1] + b[1] * parameter),
      slope: (a[1] + b[1] * parameter) / (a[0] + b[0] * parameter),
    })
  }

  /// Length along the wall from throat to exit, m.
  pub fn wall_length(&self) -> T
  {
    let (a, b) = self.coefficients();
    self.downstream_arc.length()
      + integrate_unit_interval(|t| speed(&a, &b, t))
  }

  /// Area of the divergent wall, m^2.
  pub fn surface_area(&self) -> T
  {
    let two = T::from_f64(2.0);
    let (a, b) = self.coefficients();
    let start = self.inflection_point[1];
    let ring = |t: T| {
      let radius = start + t * (two * a[1] + b[1] * t);
      radius * speed(&a, &b, t)
    };
    self.downstream_arc.surface_area()
      + two * T::pi() * integrate_unit_interval(ring)
  }

  /// Volume between the throat plane and the exit plane, m^3, Eq. (5.6).
  pub fn volume(&self) -> T
  {
    let number = T::from_f64;
    let ([a_x, a], [b_x, b]) = self.coefficients();
    let start = self.inflection_point[1];
    let square = number(4.0) * a * a + number(2.0) * start * b;
    let even = start * start
      + number(2.0) * start * a
      + square / number(3.0)
      + a * b
      + b * b / number(5.0);
    let odd = start * start / number(2.0)
      + number(4.0) * start * a / number(3.0)
      + square / number(4.0)
      + number(4.0) * a * b / number(5.0)
      + b * b / number(6.0);
    self.downstream_arc.volume()
      + number(2.0) * T::pi() * (a_x * even + b_x * odd)
  }

  /// Half-angle of the cone from the throat lip to the exit lip, rad.
  pub fn inscribed_cone_half_angle(&self) -> T
  {
    let [length, exit_radius] = self.exit_point;
    ((exit_radius - self.throat_radius) / length).arctangent()
  }

  /// The axial share of the exit momentum, Eq. (3.5); good for bells of about
  /// 80 % length.
  pub fn divergence_factor(&self) -> T
  {
    contoured_divergence_factor(
      self.inscribed_cone_half_angle(),
      self.exit_angle,
    )
  }
}

/// |P'(t)| = 2 |A + B t|.
fn speed<T: RealField>(a: &[T; 2], b: &[T; 2], t: T) -> T
{
  let x = a[0] + b[0] * t;
  let y = a[1] + b[1] * t;
  T::from_f64(2.0) * (x * x + y * y).square_root()
}

/// Five-point Gauss-Legendre on equal panels of [0, 1]. Nodes and weights are
/// the closed forms of the roots of P_5 = (63 x^5 - 70 x^3 + 15 x) / 8.
fn integrate_unit_interval<T: RealField>(integrand: impl Fn(T) -> T) -> T
{
  let number = T::from_f64;
  let spread = number(2.0) * (number(10.0) / number(7.0)).square_root();
  let inner = (number(5.0) - spread).square_root() / number(3.0);
  let outer = (number(5.0) + spread).square_root() / number(3.0);
  let shift = number(13.0) * number(70.0).square_root();
  let inner_weight = (number(322.0) + shift) / number(900.0);
  let outer_weight = (number(322.0) - shift) / number(900.0);
  let centre_weight = number(128.0) / number(225.0);
  let half_width = number(0.5) / number(QUADRATURE_PANELS as f64);
  let mut sum = T::zero();
  for panel in 0..QUADRATURE_PANELS
  {
    let centre = number((2 * panel + 1) as f64) * half_width;
    let pair = |node: T| {
      integrand(centre - half_width * node)
        + integrand(centre + half_width * node)
    };
    sum = sum
      + centre_weight * integrand(centre)
      + inner_weight * pair(inner)
      + outer_weight * pair(outer);
  }
  half_width * sum
}

#[cfg(test)]
mod tests
{
  use super::*;

  const PI: f64 = core::f64::consts::PI;
  const INCH: f64 = 0.0254;

  fn parameters(
    expansion_ratio: f64,
    length_fraction: f64,
    inflection_degrees: f64,
    exit_degrees: f64,
    downstream_arc_ratio: f64,
  ) -> BellContourParameters<f64>
  {
    BellContourParameters {
      throat_radius: 1.0,
      expansion_ratio,
      length_fraction,
      inflection_angle: inflection_degrees.to_radians(),
      exit_angle: exit_degrees.to_radians(),
      convergence_angle: 45.0_f64.to_radians(),
      upstream_arc_ratio: RAO_UPSTREAM_ARC_RATIO,
      downstream_arc_ratio,
    }
  }

  fn typical() -> BellContour<f64>
  {
    let arc = RAO_DOWNSTREAM_ARC_RATIO;
    BellContour::new(parameters(25.0, 0.8, 30.0, 8.0, arc)).unwrap()
  }

  fn assert_relative(computed: f64, expected: f64, tolerance: f64)
  {
    assert!(
      (computed / expected - 1.0).abs() < tolerance,
      "{computed:e} against {expected:e}"
    );
  }

  /// The six pairs of angles of Sutton Table 3-3 (p. 78) with their lengths.
  /// Its 9.96 for the 60 % bell at 25 is a misprint for 8.96 = 0.6 x 14.93.
  fn table_3_3() -> [(BellContourParameters<f64>, f64); 6]
  {
    [
      (parameters(10.0, 0.8, 25.0, 10.0, 0.4), 6.45),
      (parameters(25.0, 0.8, 30.0, 8.0, 0.4), 11.94),
      (parameters(50.0, 0.8, 32.0, 7.5, 0.4), 18.12),
      (parameters(10.0, 0.6, 32.5, 14.0, 0.4), 4.84),
      (parameters(25.0, 0.6, 36.0, 17.0, 0.4), 8.96),
      (parameters(50.0, 0.6, 39.0, 18.0, 0.4), 13.59),
    ]
  }

  /// Closed forms of the length and the surface of the parabola, Eq. (5.7).
  fn closed_forms(contour: &BellContour<f64>) -> (f64, f64)
  {
    let (a, b) = contour.coefficients();
    let start = contour.inflection_point()[1];
    let square = b[0] * b[0] + b[1] * b[1];
    let along = (a[0] * b[0] + a[1] * b[1]) / square;
    let across = (a[0] * b[1] - a[1] * b[0]) / square;
    // y = c0 + c1 u + c2 u^2 with u = t + along
    let c2 = b[1];
    let c1 = 2.0 * a[1] - 2.0 * b[1] * along;
    let c0 = start - 2.0 * a[1] * along + b[1] * along * along;
    let k_squared = across * across;
    let primitive = |u: f64| {
      let rho = (u * u + k_squared).sqrt();
      let zeroth = 0.5 * (u * rho + k_squared * (u + rho).ln());
      let first = rho * rho * rho / 3.0;
      let second = 0.25 * (u * rho * rho * rho - k_squared * zeroth);
      (zeroth, c0 * zeroth + c1 * first + c2 * second)
    };
    let (upper, lower) = (primitive(1.0 + along), primitive(along));
    let scale = 2.0 * square.sqrt();
    (scale * (upper.0 - lower.0), 2.0 * PI * scale * (upper.1 - lower.1))
  }

  /// References: SciPy 1.18.1; the parabola from its implicit equation through
  /// the same points and tangents, `quad` on y(x). Columns: parameters, control
  /// point, length, wall length, area, volume, radius and slope half way from
  /// the inflection point to the exit.
  #[test]
  fn contours_match_an_independent_integration_in_cartesian_form()
  {
    for (input, control, length, wall, area, volume, middle) in [
      (
        parameters(25.0, 0.8, 30.0, 8.0, RAO_DOWNSTREAM_ARC_RATIO),
        [5.45015217994007, 4.087551222551951],
        11.942562584220408,
        12.674758091826423,
        268.1186058130643,
        487.6991094708045,
        [3.658434005977296, 0.3247840733373442],
      ),
      (
        parameters(10.0, 0.8, 25.0, 10.0, 0.4),
        [3.6736927574624842, 2.6717198989283135],
        6.4557840702556355,
        6.829099853976557,
        94.54501438904198,
        108.17587793965897,
        [2.3240083581373483, 0.3461229681483265],
      ),
      (
        parameters(50.0, 0.6, 39.0, 18.0, 0.4),
        [3.6477095884515327, 3.8391531561031145],
        13.594520118046779,
        14.958442878399492,
        409.2328807495133,
        961.9517535437516,
        [4.6607529727567165, 0.40996876336281224],
      ),
    ]
    {
      let contour = BellContour::new(input).unwrap();
      let tolerance = 1.0e-12;
      assert_relative(contour.control_point()[0], control[0], tolerance);
      assert_relative(contour.control_point()[1], control[1], tolerance);
      assert_relative(contour.length(), length, tolerance);
      assert_relative(contour.wall_length(), wall, tolerance);
      assert_relative(contour.surface_area(), area, tolerance);
      assert_relative(contour.volume(), volume, tolerance);
      let half_way = 0.5 * (contour.inflection_point()[0] + contour.length());
      let point = contour.wall_point(half_way).unwrap();
      assert_relative(point.radius, middle[0], tolerance);
      assert_relative(point.slope, middle[1], tolerance);
    }
  }

  #[test]
  fn wall_and_tangent_are_continuous_and_have_the_given_angles()
  {
    for (input, _) in table_3_3()
    {
      let contour = BellContour::new(input).unwrap();
      let at = |x: f64| contour.wall_point(x).unwrap();
      let throat = at(0.0);
      assert_eq!((throat.radius, throat.slope), (1.0, 0.0));
      // 1.5 is the radius of the arc upstream, and the curvature jumps
      let step = 1.0e-6;
      for (side, arc) in [(-step, 1.5), (step, input.downstream_arc_ratio)]
      {
        let near = at(side);
        assert!((near.radius - 1.0 - 0.5 * step * step / arc).abs() < 1.0e-15);
        assert_relative(near.slope / side, 1.0 / arc, 1.0e-10);
      }
      let [x, y] = contour.inflection_point();
      let slope = input.inflection_angle.tan();
      for side in [x * (1.0 - 1.0e-12), x * (1.0 + 1.0e-12)]
      {
        let near = at(side);
        assert!((near.radius - y).abs() < 1.0e-12);
        assert!((near.slope - slope).abs() < 1.0e-11);
      }
      let lip = at(contour.length());
      assert_relative(lip.radius, contour.exit_radius(), 1.0e-14);
      assert_relative(lip.radius.powi(2), input.expansion_ratio, 1.0e-12);
      assert!((lip.slope - input.exit_angle.tan()).abs() < 1.0e-13);
      let entry = at(-contour.upstream_arc().axial_extent());
      assert!((entry.slope + input.convergence_angle.tan()).abs() < 1.0e-13);
    }
  }

  /// The slope is the derivative of the radius, the radius grows, and beyond
  /// the inflection point the wall only turns back.
  #[test]
  fn slope_is_the_derivative_and_the_bell_only_turns_back()
  {
    for (input, _) in table_3_3()
    {
      let contour = BellContour::new(input).unwrap();
      let at = |x: f64| contour.wall_point(x).unwrap();
      let start = contour.inflection_point()[0];
      let step = 1.0e-5;
      let samples = 400;
      let mut previous = at(start);
      for index in 1..samples
      {
        let x = contour.length() * index as f64 / samples as f64;
        let point = at(x);
        let quotient = (at(x + step).radius - at(x - step).radius)
          / (2.0 * step);
        assert!((quotient - point.slope).abs() < 2.0e-5);
        if x > start
        {
          assert!(point.radius > previous.radius);
          assert!(point.slope < previous.slope);
          previous = point;
        }
      }
    }
  }

  #[test]
  fn there_is_no_wall_outside_the_contour()
  {
    let contour = typical();
    let entry = contour.upstream_arc().axial_extent();
    assert!((entry - 1.5 * 0.5_f64.sqrt()).abs() < 1.0e-15);
    for outside in
      [-1.001 * entry, 1.001 * contour.length(), f64::NAN, f64::INFINITY]
    {
      assert!(contour.wall_point(outside).is_none());
    }
  }

  /// Quadrature against Eq. (5.7): the bells of Table 3-3 to round-off, then
  /// every bell of a wide family that exists. The worst of those bend sharply
  /// next to an end, where the integrand has a branch point close to the axis.
  #[test]
  fn quadrature_matches_the_closed_forms_of_a_parabola()
  {
    let error = |input: BellContourParameters<f64>| {
      let contour = BellContour::new(input).ok()?;
      let (length, surface) = closed_forms(&contour);
      let arc = contour.downstream_arc();
      let computed_length = contour.wall_length() - arc.length();
      let computed_surface = contour.surface_area() - arc.surface_area();
      let in_length = (computed_length / length - 1.0).abs();
      Some(in_length.max((computed_surface / surface - 1.0).abs()))
    };
    for (input, _) in table_3_3()
    {
      assert!(error(input).unwrap() < 1.0e-13);
    }
    let mut bells = 0;
    for expansion_ratio in [1.5, 3.0, 10.0, 34.34, 80.0, 400.0]
    {
      for length_fraction in [0.6, 0.7, 0.8, 0.9, 1.0]
      {
        for inflection_degrees in [15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0]
        {
          for exit_degrees in [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 20.0]
          {
            let input = parameters(
              expansion_ratio,
              length_fraction,
              inflection_degrees,
              exit_degrees,
              RAO_DOWNSTREAM_ARC_RATIO,
            );
            if let Some(error) = error(input)
            {
              bells += 1;
              assert!(error < 2.0e-8, "{error:e} {input:?}");
            }
          }
        }
      }
    }
    assert!(bells > 1000, "{bells}");
  }

  /// pi y^2 and 2 pi y ds summed over the axis with `wall_point` alone.
  #[test]
  fn volume_and_area_are_those_of_the_wall()
  {
    let contour = typical();
    let slices = 200_000;
    let width = contour.length() / slices as f64;
    let (mut volume, mut area, mut length) = (0.0, 0.0, 0.0);
    for index in 0..slices
    {
      let point = contour.wall_point((index as f64 + 0.5) * width).unwrap();
      let element = (1.0 + point.slope * point.slope).sqrt() * width;
      volume += PI * point.radius * point.radius * width;
      area += 2.0 * PI * point.radius * element;
      length += element;
    }
    assert_relative(contour.volume(), volume, 1.0e-8);
    assert_relative(contour.surface_area(), area, 1.0e-8);
    assert_relative(contour.wall_length(), length, 1.0e-8);
  }

  #[test]
  fn throat_arc_has_the_measures_of_a_turned_circle()
  {
    let arc = ThroatArc::new(0.7_f64, 0.3, 0.6).unwrap();
    let steps = 200_000;
    let width = 0.6 / steps as f64;
    let (mut area, mut volume) = (0.0, 0.0);
    for index in 0..steps
    {
      let angle = (index as f64 + 0.5) * width;
      let radius = 0.7 + 0.3 * (1.0 - angle.cos());
      area += 2.0 * PI * radius * 0.3 * width;
      volume += PI * radius * radius * 0.3 * angle.cos() * width;
    }
    assert_relative(arc.surface_area(), area, 1.0e-9);
    assert_relative(arc.volume(), volume, 1.0e-9);
    assert_eq!(arc.length(), 0.3 * 0.6);
    // a quarter turn is part of a torus: Pappus with the centroid 2 R / pi
    let quarter = ThroatArc::new(0.7_f64, 0.3, 0.5 * PI).unwrap();
    let pappus = 2.0 * PI * (1.0 - 2.0 * 0.3 / PI) * quarter.length();
    assert_relative(quarter.surface_area(), pappus, 1.0e-14);
  }

  #[test]
  fn measures_scale_with_the_throat_radius()
  {
    let unit = typical();
    let mut input = parameters(25.0, 0.8, 30.0, 8.0, RAO_DOWNSTREAM_ARC_RATIO);
    // from a thruster on a chip to a booster engine
    for factor in [3.7e-5_f64, 0.037, 1.7]
    {
      input.throat_radius = factor;
      let scaled = BellContour::new(input).unwrap();
      let (arc, unit_arc) = (scaled.upstream_arc(), unit.upstream_arc());
      for (small, large, power) in [
        (scaled.length(), unit.length(), 1),
        (scaled.wall_length(), unit.wall_length(), 1),
        (scaled.surface_area(), unit.surface_area(), 2),
        (scaled.volume(), unit.volume(), 3),
        (scaled.divergence_factor(), unit.divergence_factor(), 0),
        (arc.radius(), unit_arc.radius(), 1),
        (arc.end_radius(), unit_arc.end_radius(), 1),
        (arc.surface_area(), unit_arc.surface_area(), 2),
        (arc.volume(), unit_arc.volume(), 3),
      ]
      {
        assert_relative(small, factor.powi(power) * large, 1.0e-13);
      }
    }
  }

  /// As the two angles close on the chord the parabola becomes a cone.
  #[test]
  fn a_bell_with_equal_angles_is_a_cone()
  {
    let spread = 1.0e-7;
    let mut chord = 15.0_f64.to_radians();
    for _ in 0..50
    {
      let arc = ThroatArc::new(1.0, 0.382, chord + spread).unwrap();
      let run = reference_cone_length(1.0, 25.0) - arc.axial_extent();
      chord = ((5.0 - arc.end_radius()) / run).atan();
    }
    let mut input = parameters(25.0, 1.0, 0.0, 0.0, 0.382);
    input.inflection_angle = chord + spread;
    input.exit_angle = chord - spread;
    let contour = BellContour::new(input).unwrap();
    let arc = contour.downstream_arc();
    let start = arc.end_radius();
    let height = contour.length() - arc.axial_extent();
    let slant = height.hypot(5.0 - start);
    let area = PI * (start + 5.0) * slant;
    let volume = PI * height / 3.0 * (start * start + 5.0 * start + 25.0);
    assert_relative(contour.wall_length() - arc.length(), slant, 2.0e-6);
    assert_relative(contour.surface_area() - arc.surface_area(), area, 2.0e-6);
    assert_relative(contour.volume() - arc.volume(), volume, 2.0e-6);
  }

  /// An axis-parallel parabola has dx/dy linear in y, so its length is fixed by
  /// the radii and the two angles. Sutton section 8.9 gives 34 and 7 degrees at
  /// eps 100 for y^2 = 2 a x and 80 % length; the length would be 129 %.
  #[test]
  fn an_axis_parallel_parabola_needs_one_length()
  {
    let mut input = parameters(100.0, 0.8, 34.0, 7.0, 0.4);
    let arc = ThroatArc::new(1.0, 0.4, input.inflection_angle).unwrap();
    let cotangent_at_start = 1.0 / input.inflection_angle.tan();
    let cotangent_at_exit = 1.0 / input.exit_angle.tan();
    let length = arc.axial_extent()
      + (10.0 - arc.end_radius()) * (cotangent_at_start + cotangent_at_exit)
        / 2.0;
    let fraction = length / reference_cone_length(1.0, 100.0);
    assert!((fraction - 1.29).abs() < 5.0e-3);
    let canted = BellContour::new(input).unwrap();
    assert!(canted.coefficients().1[1].abs() > 1.0);
    input.length_fraction = fraction;
    let contour = BellContour::new(input).unwrap();
    assert!(contour.coefficients().1[1].abs() < 1.0e-13);
    let [x, y] = contour.inflection_point();
    for index in 1..10
    {
      let station = x + 0.1 * index as f64 * (length - x);
      let point = contour.wall_point(station).unwrap();
      let share = (point.radius - y) / (10.0 - y);
      let expected =
        (1.0 - share) * cotangent_at_start + share * cotangent_at_exit;
      assert!((1.0 / point.slope - expected).abs() < 1.0e-12);
    }
  }

  /// Sutton Table 3-3 (p. 78) and section 8.9; Humble pp. 286-287.
  #[test]
  fn lengths_of_the_books()
  {
    for (expansion_ratio, printed) in
      [(10.0, 8.07), (25.0, 14.93), (50.0, 22.66)]
    {
      let cone = reference_cone_length(1.0_f64, expansion_ratio);
      assert!((cone - printed).abs() < 5.0e-3);
    }
    for (input, printed) in table_3_3()
    {
      let contour = BellContour::new(input).unwrap();
      assert!((contour.length() - printed).abs() < 1.0e-2);
    }
    // throat diameter 8.326 cm, eps 100: 139.8 cm for the cone, 111.8 at 80 %
    let cone = reference_cone_length(4.163_f64, 100.0);
    assert!((cone - 139.8).abs() < 0.05);
    assert!((0.8 * cone - 111.8).abs() < 0.1);
    // throat area 0.02684 m^2, eps 100: 3.1047 m, and 2.0957 m at 0.675
    let cone = reference_cone_length((0.02684_f64 / PI).sqrt(), 100.0);
    assert!((cone - 3.1047).abs() < 2.0e-4);
    assert!((0.675 * cone - 2.0957).abs() < 2.0e-4);
  }

  /// The 2019 Raptor booster nozzle: throat radius 4.362 in, downstream arc
  /// 1.309 in, tangency 32.0 degrees, lip 6.0 degrees, exit diameter 51.226 in,
  /// length 60.06 in (FAA-hosted report 2019-001b, Table 1). References for the
  /// measures: SciPy 1.18.1, as above.
  #[test]
  fn published_raptor_dimensions_make_a_bell()
  {
    let throat_radius = 4.362 * INCH;
    let exit_radius = 0.5 * 51.226 * INCH;
    let expansion_ratio = (exit_radius / throat_radius).powi(2);
    assert!((expansion_ratio - 34.34).abs() < 0.15);
    let cone = reference_cone_length(throat_radius, expansion_ratio);
    let fraction = 60.06 * INCH / cone;
    assert!((fraction - 0.757).abs() < 1.0e-3);
    let mut input =
      parameters(expansion_ratio, fraction, 32.0, 6.0, 1.309 / 4.362);
    input.throat_radius = throat_radius;
    let contour = BellContour::new(input).unwrap();
    assert_relative(contour.exit_radius(), exit_radius, 1.0e-11);
    assert_relative(contour.wall_length(), 1.6325463795461592, 1.0e-11);
    assert_relative(contour.surface_area(), 4.485360184292899, 1.0e-11);
    assert_relative(contour.volume(), 1.0688383517482287, 1.0e-11);
    assert!((contour.divergence_factor() - 0.98769).abs() < 1.0e-5);
  }

  #[test]
  fn construction_rejects_walls_that_cannot_be_drawn()
  {
    use NozzleError::*;
    let good = parameters(25.0, 0.8, 30.0, 8.0, 0.382);
    assert!(BellContour::new(good).is_ok());
    // a throat fed straight from a cylinder has no arc upstream
    let straight = BellContourParameters { convergence_angle: 0.0, ..good };
    let straight = BellContour::new(straight).unwrap();
    assert_eq!(straight.upstream_arc().axial_extent(), 0.0);
    assert!(straight.wall_point(-1.0e-9).is_none());
    let check = |change: fn(&mut BellContourParameters<f64>), expected| {
      let mut input = good;
      change(&mut input);
      assert_eq!(BellContour::new(input), Err(expected));
    };
    const NAN: f64 = f64::NAN;
    check(|p| p.throat_radius = 0.0, NonPositiveThroatRadius);
    check(|p| p.throat_radius = NAN, NonPositiveThroatRadius);
    check(|p| p.expansion_ratio = 1.0, InvalidExpansionRatio);
    check(|p| p.expansion_ratio = f64::INFINITY, InvalidExpansionRatio);
    check(|p| p.length_fraction = 0.0, NonPositiveLengthFraction);
    check(|p| p.length_fraction = NAN, NonPositiveLengthFraction);
    check(|p| p.exit_angle = -0.01, InvalidWallAngle);
    check(|p| p.exit_angle = p.inflection_angle, InvalidWallAngle);
    check(|p| p.inflection_angle = 0.5 * PI, InvalidWallAngle);
    // degrees where radians belong
    check(|p| p.inflection_angle = 30.0, InvalidWallAngle);
    check(|p| p.convergence_angle = 1.6, InvalidWallAngle);
    check(|p| p.upstream_arc_ratio = 0.0, NonPositiveArcRadius);
    check(|p| p.downstream_arc_ratio = NAN, NonPositiveArcRadius);
    // too short to reach the exit radius at 30 degrees, too long to arrive at 8
    check(|p| p.length_fraction = 0.4, MeanSlopeOutsideWallAngles);
    check(|p| p.length_fraction = 2.0, MeanSlopeOutsideWallAngles);
    check(|p| p.length_fraction = 1.0e-3, MeanSlopeOutsideWallAngles);
  }

  #[test]
  fn single_precision_contour_agrees()
  {
    let input = BellContourParameters {
      throat_radius: 1.0_f32,
      expansion_ratio: 25.0,
      length_fraction: 0.8,
      inflection_angle: 30.0_f32.to_radians(),
      exit_angle: 8.0_f32.to_radians(),
      convergence_angle: 0.7,
      upstream_arc_ratio: 1.5,
      downstream_arc_ratio: 0.382,
    };
    let single = BellContour::new(input).unwrap();
    let double = typical();
    let area = single.surface_area() as f64;
    assert_relative(area, double.surface_area(), 1.0e-5);
    assert_relative(single.volume() as f64, double.volume(), 1.0e-5);
  }
}
