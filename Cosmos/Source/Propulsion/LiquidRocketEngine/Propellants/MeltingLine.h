//------------------------------------------------------------------------------
/// \file MeltingLine.h
/// \brief The pressure at which a liquid freezes, as a sum of powers of the
///   temperature.
///
///   p_m(T) = P_0 + sum_k A_k (T / T_r)^{c_k}
///
/// on segments that start at given temperatures.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, section
/// 8. Rust twin: cosmos_propulsion::liquid_engine::propellants::melting_line.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_MELTING_LINE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_MELTING_LINE_H

#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

template <std::floating_point Field = double>
struct MeltingSegment
{
  /// K. The segment holds from here to the start of the next one.
  Field lowest_temperature;
  /// Pa
  Field offset;
  /// K
  Field reference_temperature;
  /// Pairs of a factor in Pa and an exponent.
  std::vector<std::pair<Field, Field>> terms;
};

template <std::floating_point Field = double>
class MeltingLine
{
  public:

    /// \param segments In ascending order of their lowest temperatures.
    /// \throws PropellantError<Field>::InvalidConstant.
    explicit MeltingLine(std::vector<MeltingSegment<Field>> segments):
      segments_{std::move(segments)}
    {
      using Invalid = typename PropellantError<Field>::InvalidConstant;
      const Field zero {static_cast<Field>(0)};
      if (segments_.empty())
      {
        throw Invalid {"number of melting segments", zero};
      }
      Field previous {zero};
      bool first {true};
      for (const MeltingSegment<Field>& segment : segments_)
      {
        const Field start {segment.lowest_temperature};
        if (!std::isfinite(start) || (!first && !(start > previous)))
        {
          throw Invalid {"lowest temperature of a melting segment", start};
        }
        if (!std::isfinite(segment.offset))
        {
          throw Invalid {"offset of the melting pressure", segment.offset};
        }
        if (!(segment.reference_temperature > zero) ||
          !std::isfinite(segment.reference_temperature))
        {
          throw Invalid {
            "reference temperature of the melting line",
            segment.reference_temperature};
        }
        for (const auto& [factor, exponent] : segment.terms)
        {
          if (!std::isfinite(factor))
          {
            throw Invalid {"factor of the melting pressure", factor};
          }
          if (!std::isfinite(exponent))
          {
            throw Invalid {"exponent of the melting pressure", exponent};
          }
        }
        previous = start;
        first = false;
      }
    }

    /// Pa. The last segment that starts at or below the temperature; the first
    /// one if none does.
    Field pressure(const Field temperature) const
    {
      std::size_t chosen {0};
      for (std::size_t i {1}; i < segments_.size(); ++i)
      {
        if (segments_[i].lowest_temperature <= temperature)
        {
          chosen = i;
        }
      }
      const MeltingSegment<Field>& segment {segments_[chosen]};
      const Field reduced {temperature / segment.reference_temperature};
      Field sum {segment.offset};
      for (const auto& [factor, exponent] : segment.terms)
      {
        sum += factor * std::pow(reduced, exponent);
      }
      return sum;
    }

  private:

    std::vector<MeltingSegment<Field>> segments_;
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_MELTING_LINE_H
