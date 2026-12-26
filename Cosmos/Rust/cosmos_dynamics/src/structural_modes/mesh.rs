//! Elements between the stations and quadrature on them (note, sections 9.1 to
//! 9.4).

use cosmos_numerical::field::RealField;
use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

use super::vehicle_beam::{SectionProperties, VehicleBeam};
use super::StructuralModesError;

/// Largest number of elements. The dense eigensolver costs the cube of it.
pub const MAXIMUM_ELEMENT_COUNT: usize = 500;

/// Exact to degree 7, that of a linear mass times two cubic shapes.
const QUADRATURE_POINTS: usize = 4;

/// Largest `epsilon (beam / shortest element)^3` in bending. The first
/// frequency of a free beam then keeps four digits.
const LARGEST_ROUND_OFF: f64 = 1.0e-3;

/// One element, with the properties linear between its two ends.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Element<T: RealField>
{
  /// Station of the aft node, m.
  pub aft: T,
  /// m.
  pub length: T,
  aft_section: SectionProperties<T>,
  fore_section: SectionProperties<T>,
}

impl<T: RealField> Element<T>
{
  /// Properties at `xi` in `[0, 1]`.
  pub fn section(&self, xi: T) -> SectionProperties<T>
  {
    SectionProperties::blend(&self.aft_section, &self.fore_section, xi)
  }

  /// `xi` of a station, held to `[0, 1]`.
  pub fn local(&self, station: T) -> T
  {
    ((station - self.aft) / self.length).maximum(T::zero()).minimum(T::one())
  }
}

/// A point of the quadrature.
pub(super) struct QuadraturePoint<T: RealField>
{
  pub element: usize,
  /// Position in the element, 0 at its aft node and 1 at its fore node.
  pub xi: T,
  /// m.
  pub station: T,
  /// m.
  pub weight: T,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mesh<T: RealField>
{
  pub elements: Vec<Element<T>>,
  aft_station: T,
  fore_station: T,
  rule: GaussLegendreRule<T>,
}

impl<T: RealField> Mesh<T>
{
  /// Nodes at the distinct stations of `beam`, at `inner_nodes`, and between
  /// them as few more as keep every element within `maximum_element_length`.
  /// An inner node closer than `sqrt(epsilon)` lengths of the beam to a node
  /// that is there already is that node.
  pub fn new(
    beam: &VehicleBeam<T>,
    maximum_element_length: T,
    inner_nodes: Vec<T>) -> Result<Self, StructuralModesError>
  {
    if !(maximum_element_length > T::zero())
      || !maximum_element_length.is_finite()
    {
      return Err(StructuralModesError::NonPositiveElementLength);
    }
    let inner_nodes = ascending(inner_nodes);
    let same_node = T::machine_epsilon().square_root() * beam.length();
    let mut elements = Vec::new();
    for pair in beam.stations().windows(2)
    {
      let (aft, fore) = (&pair[0], &pair[1]);
      let interval = fore.station - aft.station;
      if !(interval > T::zero())
      {
        continue;
      }
      let mut cuts = vec![aft.station];
      for &node in &inner_nodes
      {
        if node - cuts[cuts.len() - 1] > same_node
          && fore.station - node > same_node
        {
          cuts.push(node);
        }
      }
      cuts.push(fore.station);
      let section_at = |station: T| {
        SectionProperties::blend(
          &aft.section, &fore.section, (station - aft.station) / interval)
      };
      for ends in cuts.windows(2)
      {
        let count =
          element_count(ends[1] - ends[0], maximum_element_length)?;
        let node = |k: usize| {
          let fraction = T::from_f64(k as f64) / T::from_f64(count as f64);
          if k == count { ends[1] }
          else { ends[0] + (ends[1] - ends[0]) * fraction }
        };
        for k in 0..count
        {
          let (start, end) = (node(k), node(k + 1));
          elements.push(Element
          {
            aft: start,
            length: end - start,
            aft_section: section_at(start),
            fore_section: section_at(end),
          });
        }
        if elements.len() > MAXIMUM_ELEMENT_COUNT
        {
          return Err(StructuralModesError::TooManyElements);
        }
      }
    }
    Ok(Self
    {
      elements,
      aft_station: beam.aft_station(),
      fore_station: beam.fore_station(),
      rule: GaussLegendreRule::new(QUADRATURE_POINTS)
        .expect("Newton's method finds the zeros of P_4"),
    })
  }

  /// Whether `beam` ends where the beam of this mesh does.
  pub fn has_ends_of(&self, beam: &VehicleBeam<T>) -> bool
  {
    self.aft_station == beam.aft_station()
      && self.fore_station == beam.fore_station()
  }

  /// Refuses a mesh on which rounding of the bending stiffness would reach the
  /// first frequency: note, section 9.3.
  pub fn check_round_off_in_bending(&self) -> Result<(), StructuralModesError>
  {
    let length = self.fore_station - self.aft_station;
    let shortest = self.elements.iter()
      .fold(length, |least, element| least.minimum(element.length));
    let ratio = length / shortest;
    let round_off = T::machine_epsilon() * ratio * ratio * ratio;
    if round_off <= T::from_f64(LARGEST_ROUND_OFF)
    {
      Ok(())
    }
    else
    {
      Err(StructuralModesError::ElementTooShort)
    }
  }

  /// The element that holds `station` (m) and the position in it. A node
  /// belongs to the element ahead of it, the last one to the last element.
  pub fn locate(&self, station: T) -> Result<(usize, T), StructuralModesError>
  {
    if !(station >= self.aft_station && station <= self.fore_station)
    {
      return Err(StructuralModesError::StationOutsideBeam);
    }
    let behind = self.elements
      .partition_point(|element| element.aft <= station);
    let index = behind.max(1) - 1;
    Ok((index, self.elements[index].local(station)))
  }

  /// Index of the node nearest to `station`; node `k` is the aft end of element
  /// `k`.
  pub fn nearest_node(&self, station: T) -> usize
  {
    let distance = |k: usize| {
      let node = if k == self.elements.len() { self.fore_station }
        else { self.elements[k].aft };
      (node - station).absolute_value()
    };
    (0..=self.elements.len()).fold(0, |nearest, k| {
      if distance(k) < distance(nearest) { k } else { nearest }
    })
  }

  /// Visits the quadrature points of `[lower, upper]` (m). The interval is cut
  /// at the nodes and at `breaks`, which ascend, so that a polynomial of degree
  /// 7 between the cuts is integrated exactly.
  pub fn visit<F: FnMut(&QuadraturePoint<T>)>(
    &self,
    lower: T,
    upper: T,
    breaks: &[T],
    mut visit: F)
  {
    let half = T::from_f64(0.5);
    for (index, element) in self.elements.iter().enumerate()
    {
      let mut start = element.aft.maximum(lower);
      let end = (element.aft + element.length).minimum(upper);
      if !(end > start)
      {
        continue;
      }
      let cuts = breaks.iter().copied()
        .filter(|&cut| cut > element.aft.maximum(lower) && cut < end)
        .chain(core::iter::once(end));
      for cut in cuts
      {
        let half_length = half * (cut - start);
        let middle = start + half_length;
        for (&node, &weight) in
          self.rule.nodes().iter().zip(self.rule.weights())
        {
          let station = middle + half_length * node;
          visit(&QuadraturePoint
          {
            element: index,
            xi: element.local(station),
            station,
            weight: half_length * weight,
          });
        }
        start = cut;
      }
    }
  }
}

/// Elements that keep `length` within `maximum` each. The limit may be passed
/// by one part in `1 / sqrt(epsilon)`, or a difference of two stations that is
/// three limits long would ask for four elements by its rounding.
fn element_count<T: RealField>(
  length: T,
  maximum: T) -> Result<usize, StructuralModesError>
{
  let slack = T::one() - T::machine_epsilon().square_root();
  let count = -((-(length / maximum * slack)).floor());
  if !(count <= T::from_f64(MAXIMUM_ELEMENT_COUNT as f64))
  {
    return Err(StructuralModesError::TooManyElements);
  }
  Ok((count.to_f64() as usize).max(1))
}

/// Ascending copy of finite stations.
pub(super) fn ascending<T: RealField>(mut stations: Vec<T>) -> Vec<T>
{
  stations.sort_by(|a, b| {
    a.partial_cmp(b).expect("the beam has checked its stations")
  });
  stations
}
