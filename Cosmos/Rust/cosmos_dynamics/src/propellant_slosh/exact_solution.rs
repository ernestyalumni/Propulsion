//! Test oracle: the exact linear force and moment of the liquid in an upright
//! cylinder, from expansions in the depth coordinate x (note, section 15).
//!
//! The module under test expands in the radius, with the roots of J1' = 0.
//! Here no such root appears, so the two share only the statement of the
//! boundary-value problem. Bessel functions come from their integrals. Compiled
//! for tests only.

use std::f64::consts::PI;

/// `(1/pi) * integral of f over [0, pi]` by the trapezoidal rule, which
/// converges geometrically for the even periodic integrands used here.
fn mean_over_half_period(points: usize, f: impl Fn(f64) -> f64) -> f64
{
  let mut sum = 0.5 * (f(0.0) + f(PI));
  for i in 1..points
  {
    sum += f(PI * i as f64 / points as f64);
  }
  sum / points as f64
}

/// More points than the integrand has oscillations, plus a margin.
fn points_for(x: f64) -> usize
{
  60 + x.abs().ceil() as usize
}

/// Bessel's integral for J_n(x).
pub fn bessel_j(order: i32, x: f64) -> f64
{
  mean_over_half_period(points_for(x), |t| (order as f64 * t - x * t.sin()).cos())
}

/// J1'(x), Bessel's integral differentiated under the integral sign.
pub fn bessel_j1_derivative(x: f64) -> f64
{
  mean_over_half_period(points_for(x), |t| t.sin() * (t - x * t.sin()).sin())
}

/// `exp(-x) I_n(x)`, which does not overflow.
fn scaled_bessel_i(order: i32, x: f64) -> f64
{
  mean_over_half_period(points_for(x), |t| {
    (x * (t.cos() - 1.0)).exp() * (order as f64 * t).cos()
  })
}

/// `(I1(x) / I1'(x), I2(x) / I1'(x))`; the scaling cancels.
fn modified_ratios(x: f64) -> (f64, f64)
{
  let first = scaled_bessel_i(1, x);
  let derivative = scaled_bessel_i(0, x) - first / x;
  (first / derivative, scaled_bessel_i(2, x) / derivative)
}

/// The n-th positive zero of J1', by Newton's method from McMahon's start.
/// `J1'' = -J1'/x - (1 - 1/x^2) J1` is Bessel's equation.
pub fn root_of_j1_derivative(n: usize) -> f64
{
  let b = (n as f64 - 0.25) * PI;
  let mut x = b - 7.0 / (8.0 * b);
  for _ in 0..6
  {
    let derivative = bessel_j1_derivative(x);
    let second = -derivative / x - (1.0 - 1.0 / (x * x)) * bessel_j(1, x);
    x = x - derivative / second;
  }
  x
}

/// Amplitudes at time zero for a motion that varies as `cos(omega t)`.
#[derive(Clone, Copy, Debug)]
pub struct Load
{
  /// Along body y, on the tank, N.
  pub force: f64,
  /// About z at the centre of the tank bottom, on the tank, N m.
  pub moment: f64,
}

/// Terms of the expansion in the depth. They fall as the fifth power of their
/// wave number.
const TERMS: usize = 240;

/// An upright cylinder with a flat bottom.
#[derive(Clone, Copy, Debug)]
pub struct ExactCylinder
{
  pub radius: f64,
  pub depth: f64,
  pub density: f64,
  pub axial_acceleration: f64,
}

/// One function of the expansion in x, with what the force and the moment need.
struct DepthFunction
{
  /// Integral of Z over the depth.
  zeroth: f64,
  /// Integral of x Z.
  first: f64,
  /// Integral of Z^2.
  norm: f64,
  /// Radial function at the wall for a unit radial derivative there.
  wall: f64,
  /// Integral of r^2 G(r) over the radius.
  bottom: f64,
}

impl ExactCylinder
{
  /// `a k tanh(k h) = omega^2` and the roots of `a k tan(k h) = -omega^2`.
  fn depth_functions(&self, frequency_squared: f64) -> Vec<DepthFunction>
  {
    let (radius, h, a) = (self.radius, self.depth, self.axial_acceleration);
    let mut functions = Vec::new();

    let surface = |k: f64| a * k * (k * h).tanh() - frequency_squared;
    let mut upper = 1.0 / h;
    while surface(upper) < 0.0
    {
      upper = 2.0 * upper;
    }
    let k = bisect(surface, 0.0, upper);
    let (s, c) = ((k * h).sinh(), (k * h).cosh());
    let derivative = bessel_j(0, k * radius) - bessel_j(1, k * radius) / (k * radius);
    functions.push(DepthFunction {
      zeroth: s / k,
      first: h * s / k - (c - 1.0) / (k * k),
      norm: 0.5 * h + (2.0 * k * h).sinh() / (4.0 * k),
      wall: bessel_j(1, k * radius) / (k * derivative),
      bottom: radius * radius * bessel_j(2, k * radius) / (k * k * derivative),
    });

    for j in 1..=TERMS
    {
      let evanescent = |k: f64| a * k * (k * h).sin() + frequency_squared * (k * h).cos();
      let k = bisect(evanescent, (j as f64 - 0.5) * PI / h, j as f64 * PI / h);
      let (s, c) = (k * h).sin_cos();
      let (first_ratio, second_ratio) = modified_ratios(k * radius);
      functions.push(DepthFunction {
        zeroth: s / k,
        first: h * s / k + (c - 1.0) / (k * k),
        norm: 0.5 * h + (2.0 * k * h).sin() / (4.0 * k),
        wall: first_ratio / k,
        bottom: radius * radius * second_ratio / (k * k),
      });
    }
    functions
  }

  /// The tank moves by `y_b = cos(omega t)` in metres, without rotation.
  pub fn unit_lateral_displacement(&self, frequency_squared: f64) -> Load
  {
    let (mut force, mut wall_moment, mut bottom_moment) = (0.0, 0.0, 0.0);
    for f in self.depth_functions(frequency_squared)
    {
      let coefficient = f.zeroth / f.norm;
      force += coefficient * f.wall * f.zeroth;
      wall_moment += coefficient * f.wall * f.first;
      bottom_moment += coefficient * f.bottom;
    }
    let scale = PI * self.density * frequency_squared;
    Load {
      force: scale * self.radius * force,
      moment: scale * (self.radius * wall_moment + bottom_moment),
    }
  }

  /// The tank turns by `psi = cos(omega t)` in radians about z through the
  /// centre of its bottom.
  pub fn unit_rotation(&self, frequency_squared: f64) -> Load
  {
    let (radius, h, a) = (self.radius, self.depth, self.axial_acceleration);
    let offset = h - a / frequency_squared;
    let mut force = offset * radius * h - radius * h * h / 2.0;
    let mut wall_moment = offset * radius * h * h / 2.0 - radius * h.powi(3) / 3.0;
    let mut bottom_moment = offset * radius.powi(4) / 4.0;
    for f in self.depth_functions(frequency_squared)
    {
      let coefficient = (2.0 * f.first - offset * f.zeroth) / f.norm;
      force += coefficient * f.wall * f.zeroth;
      wall_moment += coefficient * f.wall * f.first;
      bottom_moment += coefficient * f.bottom;
    }
    let scale = PI * self.density;
    Load {
      force: scale * radius * (frequency_squared * force + a * radius * h),
      moment: scale
        * (radius * (frequency_squared * wall_moment + 0.5 * a * radius * h * h)
          + frequency_squared * bottom_moment
          + 0.25 * a * radius.powi(4)),
    }
  }

  /// The mass the tank feels when it shakes so fast that the surface stays at
  /// zero pressure, eq. (42). The tail of the sum is its integral.
  pub fn mass_at_infinite_frequency(&self) -> f64
  {
    let (radius, h) = (self.radius, self.depth);
    let terms = 400;
    let mut sum = 0.0;
    for j in 1..=terms
    {
      let k = (j as f64 - 0.5) * PI / h;
      sum += modified_ratios(k * radius).0 / (k * k * k);
    }
    let last = terms as f64 * PI / h;
    sum += h / PI * (0.5 / (last * last) + 1.0 / (6.0 * radius * last.powi(3)));
    2.0 * PI * self.density * radius / h * sum
  }

  /// Transverse inertia of the liquid about the centre of the bottom when a lid
  /// closes the surface, from `Omega = (-x r + Psi) cos(theta)` with
  /// `Psi = h r + sum c_j G_j(r) cos(j pi x / h)`.
  pub fn contained_inertia_about_bottom(&self) -> f64
  {
    let (radius, h) = (self.radius, self.depth);
    let mut sum = radius * radius * h.powi(3) / 6.0 + h * radius.powi(4) / 4.0;
    for j in (1..=801).step_by(2)
    {
      let k = j as f64 * PI / h;
      let coefficient = -8.0 * h / (j as f64 * PI).powi(2);
      let (first_ratio, second_ratio) = modified_ratios(k * radius);
      sum += -2.0 * radius * coefficient * first_ratio / (k * k * k)
        + 2.0 * coefficient * radius * radius * second_ratio / (k * k);
    }
    PI * self.density * sum
  }
}

/// Bisection to the last bit; `f` changes sign on `[lower, upper]`.
pub fn bisect(f: impl Fn(f64) -> f64, mut lower: f64, mut upper: f64) -> f64
{
  let sign = f(upper) > 0.0;
  for _ in 0..200
  {
    let middle = 0.5 * (lower + upper);
    if middle <= lower || middle >= upper
    {
      break;
    }
    if (f(middle) > 0.0) == sign
    {
      upper = middle;
    }
    else
    {
      lower = middle;
    }
  }
  0.5 * (lower + upper)
}
