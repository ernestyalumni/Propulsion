//! The tank, a barrel between two ellipsoidal domes, and where a volume of
//! liquid stands in it. The geometry is exact: note, section 11.1.
//!
//! C++ twin: `Dynamics/PropellantSlosh/Tank.h`.

use cosmos_numerical::field::RealField;

use super::PropellantSloshError;

/// An axisymmetric tank: lower dome, barrel, upper dome.
///
/// A dome is half an ellipsoid of revolution on the radius of the barrel. A
/// height equal to the radius is a hemisphere and zero is a flat plate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankGeometry<T: RealField>
{
  /// Inner radius of the barrel, m.
  pub radius: T,
  /// Signed height of the lower dome, m. Positive bulges out of the tank;
  /// negative is a common bulkhead that bulges up into it.
  pub lower_dome_height: T,
  /// Length of the barrel, m.
  pub barrel_length: T,
  /// Height of the upper dome, m.
  pub upper_dome_height: T,
}

/// Where the free surface is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceLocation
{
  /// No liquid, to round-off.
  Empty,
  /// Beside an inverted lower dome, below its apex: the surface is a ring.
  Annulus,
  LowerDome,
  Barrel,
  UpperDome,
  /// No void, to round-off.
  Full,
}

/// The undisturbed free surface and the liquid below it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeSurface<T: RealField>
{
  pub location: SurfaceLocation,
  /// Height above the lowest point of the tank, m.
  pub station: T,
  /// Outer radius of the surface, m; zero if the tank is empty or full.
  pub radius: T,
  /// Station of the centre of gravity of the liquid, m.
  pub centroid_station: T,
}

/// Depth over height, measured from the apex, of a dome that holds
/// `volume_fraction * pi R^2 b`, for a fraction from 0 to 2/3. Eq. (44): every
/// term is positive, so an almost empty dome keeps its digits.
fn dome_depth_fraction<T: RealField>(volume_fraction: T) -> T
{
  let two = T::from_f64(2.0);
  let three = T::from_f64(3.0);
  let angle = two / three * ((three * volume_fraction).square_root() / two).arcsine();
  let half_sine = (angle / two).sine();
  two * half_sine * half_sine + three.square_root() * angle.sine()
}

/// Volume over `pi R^2 b` of liquid of relative depth `eta` in a dome,
/// eq. (43).
fn dome_volume_fraction<T: RealField>(eta: T) -> T
{
  let three = T::from_f64(3.0);
  eta * eta * (three - eta) / three
}

/// Distance of its centre of gravity from the apex, over b, eq. (43).
fn dome_centroid_fraction<T: RealField>(eta: T) -> T
{
  let three = T::from_f64(3.0);
  eta * (T::from_f64(8.0) - three * eta) / (T::from_f64(4.0) * (three - eta))
}

/// Radius of its surface over R, eq. (43).
fn dome_radius_fraction<T: RealField>(eta: T) -> T
{
  (eta * (T::from_f64(2.0) - eta)).square_root()
}

impl<T: RealField> TankGeometry<T>
{
  /// All lengths in metres; see the fields for the sign of
  /// `lower_dome_height`.
  pub fn new(
    radius: T,
    lower_dome_height: T,
    barrel_length: T,
    upper_dome_height: T,
  ) -> Result<Self, PropellantSloshError>
  {
    let zero = T::zero();
    if !(radius > zero) || !radius.is_finite()
    {
      return Err(PropellantSloshError::NonPositiveRadius);
    }
    if !(barrel_length >= zero) || !barrel_length.is_finite()
      || !(upper_dome_height >= zero) || !upper_dome_height.is_finite()
      || !lower_dome_height.is_finite()
    {
      return Err(PropellantSloshError::NegativeLength);
    }
    if !(barrel_length + lower_dome_height >= zero)
    {
      return Err(PropellantSloshError::InvertedDomeAboveBarrel);
    }
    let tank = Self { radius, lower_dome_height, barrel_length, upper_dome_height };
    if !(tank.capacity() > zero)
    {
      return Err(PropellantSloshError::NoVolume);
    }
    Ok(tank)
  }

  /// An upright cylinder with flat ends, for which the slosh model is exact.
  pub fn upright_cylinder(radius: T, length: T) -> Result<Self, PropellantSloshError>
  {
    Self::new(radius, T::zero(), length, T::zero())
  }

  /// Cross-section of the barrel, m^2.
  fn cross_section(&self) -> T
  {
    T::pi() * self.radius * self.radius
  }

  /// Station of the lower rim of the barrel, m.
  pub fn barrel_base_station(&self) -> T
  {
    self.lower_dome_height.maximum(T::zero())
  }

  /// Station of the upper rim of the barrel, m.
  pub fn barrel_top_station(&self) -> T
  {
    self.barrel_base_station() + self.barrel_length
  }

  /// From the lowest point of the tank to the highest, m.
  pub fn height(&self) -> T
  {
    self.barrel_top_station() + self.upper_dome_height
  }

  /// Volume of the tank, m^3.
  pub fn capacity(&self) -> T
  {
    let two_thirds = T::from_f64(2.0) / T::from_f64(3.0);
    self.cross_section()
      * (two_thirds * self.lower_dome_height + self.barrel_length
        + two_thirds * self.upper_dome_height)
  }

  /// Volume below a level in metres above the lowest point, m^3. A level
  /// outside the tank counts as the nearest end.
  pub fn volume_below(&self, level: T) -> T
  {
    let (zero, three) = (T::zero(), T::from_f64(3.0));
    let area = self.cross_section();
    let dome = self.lower_dome_height;
    if level <= zero
    {
      return zero;
    }
    if level >= self.height()
    {
      return self.capacity();
    }
    if level < dome
    {
      return area * dome * dome_volume_fraction(level / dome);
    }
    if level < -dome
    {
      return area * level * level * level / (three * dome * dome);
    }
    if level > self.barrel_top_station()
    {
      let eta = (self.height() - level) / self.upper_dome_height;
      return self.capacity() - area * self.upper_dome_height * dome_volume_fraction(eta);
    }
    area * (level - self.level_over_mean_depth())
  }

  /// Level minus volume over cross-section, for a level in the barrel, m.
  fn level_over_mean_depth(&self) -> T
  {
    let (zero, three) = (T::zero(), T::from_f64(3.0));
    let dome = self.lower_dome_height;
    if dome < zero { -T::from_f64(2.0) * dome / three } else { dome / three }
  }

  /// First moment of the liquid volume about the lowest point, over
  /// `pi R^2`, for a level in the barrel, m^2.
  fn first_moment_up_to(&self, level: T) -> T
  {
    let two = T::from_f64(2.0);
    let dome = self.lower_dome_height;
    if dome < T::zero()
    {
      return level * level / two - dome * dome / T::from_f64(4.0);
    }
    T::from_f64(5.0) / T::from_f64(12.0) * dome * dome + (level - dome) * (level + dome) / two
  }

  /// First moment of the whole tank about the lowest point, over `pi R^2`,
  /// m^2.
  fn first_moment_of_capacity(&self) -> T
  {
    let dome = self.upper_dome_height;
    let top = self.barrel_top_station();
    self.first_moment_up_to(top)
      + T::from_f64(2.0) / T::from_f64(3.0) * dome * (top + T::from_f64(3.0 / 8.0) * dome)
  }

  /// The surface of `volume` cubic metres of liquid settled toward the
  /// lowest point. A volume above the capacity counts as a full tank, and one
  /// below zero as an empty tank.
  pub fn free_surface(&self, volume: T) -> FreeSurface<T>
  {
    let zero = T::zero();
    let three = T::from_f64(3.0);
    let two_thirds = T::from_f64(2.0) / three;
    let area = self.cross_section();
    let capacity = self.capacity();
    let negligible = T::machine_epsilon() * capacity;
    let (lower, upper) = (self.lower_dome_height, self.upper_dome_height);
    if volume <= negligible
    {
      return FreeSurface {
        location: SurfaceLocation::Empty,
        station: zero,
        radius: zero,
        centroid_station: zero,
      };
    }
    let void = capacity - volume;
    if void <= negligible
    {
      return FreeSurface {
        location: SurfaceLocation::Full,
        station: self.height(),
        radius: zero,
        centroid_station: self.first_moment_of_capacity() * area / capacity,
      };
    }
    if lower > zero && volume <= two_thirds * area * lower
    {
      let eta = dome_depth_fraction(volume / (area * lower));
      return FreeSurface {
        location: SurfaceLocation::LowerDome,
        station: lower * eta,
        radius: self.radius * dome_radius_fraction(eta),
        centroid_station: lower * dome_centroid_fraction(eta),
      };
    }
    if lower < zero && volume < -lower * area / three
    {
      let station = (three * volume * lower * lower / area).power(T::one() / three);
      return FreeSurface {
        location: SurfaceLocation::Annulus,
        station,
        radius: self.radius,
        centroid_station: T::from_f64(0.75) * station,
      };
    }
    if upper > zero && void < two_thirds * area * upper
    {
      let eta = dome_depth_fraction(void / (area * upper));
      let void_centroid = self.height() - upper * dome_centroid_fraction(eta);
      return FreeSurface {
        location: SurfaceLocation::UpperDome,
        station: self.height() - upper * eta,
        radius: self.radius * dome_radius_fraction(eta),
        centroid_station:
          (self.first_moment_of_capacity() * area - void * void_centroid) / volume,
      };
    }
    let station = volume / area + self.level_over_mean_depth();
    FreeSurface {
      location: SurfaceLocation::Barrel,
      station,
      radius: self.radius,
      centroid_station: self.first_moment_up_to(station) * area / volume,
    }
  }
}
