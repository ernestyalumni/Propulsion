//! Viscosity and thermal conductivity of the pure gases a flame is made of.
//!
//! The coefficients are those of `data/trans.inp` in NASA's CEA repository
//! (github.com/nasa/cea, commit 7640d8fc, Apache License 2.0), the two
//! intervals below 5000 K. The comment on each record is NASA's own source
//! note for it. The file has nothing for O3, HO2, H2O2, CH3, HCO, HCHO, COOH
//! and HCOOH. Note, section 2.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/GasTransportData.h`.

use crate::liquid_engine::thermochemistry::species::SPECIES_COUNT;

/// ln x = A ln T + B / T + C / T^2 + D with T in K.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PropertyFit
{
  /// Where the two intervals meet, K.
  pub boundary: f64,
  /// A, B, C, D below the boundary. H, O, OH and N have one interval, from
  /// 1000 K, and repeat it here.
  pub low: [f64; 4],
  /// A, B, C, D from the boundary to 5000 K.
  pub high: [f64; 4],
}

/// Both properties of one gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransportFit
{
  /// Of the viscosity in micropoise, 1e-7 Pa s.
  pub viscosity: PropertyFit,
  /// Of the conductivity in microwatt/(cm K), 1e-4 W/(m K).
  pub conductivity: PropertyFit,
}

/// In the order of `Species`; `None` where NASA lists no data.
pub const TRANSPORT_FITS: [Option<TransportFit>; SPECIES_COUNT] = [
  // H2. ASSAEL ET AL (1986) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.74553182, 43.555109, -3257.934, 0.13556243],
      high: [0.96730605, 679.31897, -210251.79, -1.8251697],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [1.0059461, 279.51262, -29792.018, 1.1996252],
      high: [1.058245, 248.75372, 11736.907, 0.82758695],
    },
  }),
  // H. VANDERSLICE ET AL (1962)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.74226149, -401.32865, 185541.65, 0.046741844],
      high: [0.74226149, -401.32865, 185541.65, 0.046741844],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.74166119, -404.87203, 187756.42, 3.4843121],
      high: [0.74166119, -404.87203, 187756.42, 3.4843121],
    },
  }),
  // O2. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.6091618, -52.244847, -599.74009, 2.0410801],
      high: [0.72216486, 175.50839, -57974.816, 1.0901044],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.77229167, 6.846321, -5893.3377, 1.2210365],
      high: [0.90917351, 291.24182, -79650.171, 0.064851631],
    },
  }),
  // O. LEVIN ET AL (1990)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.77269241, 83.842977, -58502.098, 0.85100827],
      high: [0.77269241, 83.842977, -58502.098, 0.85100827],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.77271664, 83.9891, -58580.966, 1.51799],
      high: [0.77271664, 83.9891, -58580.966, 1.51799],
    },
  }),
  // O3: no data.
  None,
  // OH. SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.59711536, -461.00678, 37606.286, 2.4041761],
      high: [0.59711536, -461.00678, 37606.286, 2.4041761],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.68627561, -740.33274, 27559.033, 2.8308741],
      high: [0.68627561, -740.33274, 27559.033, 2.8308741],
    },
  }),
  // H2O. SENGERS & WATSON (1986) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1073.2,
      low: [0.50019557, -697.12796, 88163.892, 3.0836508],
      high: [0.58988538, -537.69814, 54263.513, 2.3386375],
    },
    conductivity: PropertyFit
    {
      boundary: 1073.2,
      low: [1.0966389, -555.13429, 106234.08, -0.2466455],
      high: [0.39367933, -2252.4226, 612174.58, 5.8011317],
    },
  }),
  // HO2: no data.
  None,
  // H2O2: no data.
  None,
  // CO. SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.62526577, -31.779652, -1640.7983, 1.7454992],
      high: [0.87395209, 561.52222, -173948.09, -0.39335958],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.85439436, 105.73224, -12347.848, 0.47793128],
      high: [0.88407146, 133.57293, -11429.64, 0.24417019],
    },
  }),
  // CO2. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.51137258, -229.51321, 13710.678, 2.7075538],
      high: [0.63978285, -42.637076, -15522.605, 1.6628843],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.48056568, -507.8672, 35088.811, 3.6747794],
      high: [0.69857277, -118.30477, -50688.859, 1.8650551],
    },
  }),
  // CH4. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.57643622, -93.704079, 869.92395, 1.7333347],
      high: [0.66400044, 10.860843, -7630.7841, 1.0323984],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [1.0238177, -310.92375, 32944.309, 0.67787437],
      high: [0.77485028, -400.89627, -46551.082, 2.5671481],
    },
  }),
  // CH3: no data.
  None,
  // C2H2. SVEHLA (1962,1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.56299896, -153.04865, 4601.9734, 1.8854528],
      high: [0.64038318, -7.2360229, -29612.277, 1.2393032],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.84030505, -100.5161, -26171.483, 1.1926036],
      high: [0.62672572, -581.47342, 107517.24, 3.015226],
    },
  }),
  // C2H4. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.59136053, -140.88938, 3001.28, 1.7018932],
      high: [0.66000894, 39.114999, -52676.489, 1.1033601],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.2473665, -1058.9987, 89911.568, 6.4456092],
      high: [0.51616035, -924.86351, 157238.87, 4.3873845],
    },
  }),
  // C2H6. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.59089348, -139.94405, 2986.8374, 1.5988866],
      high: [0.66061323, 41.06222, -52656.212, 0.9919164],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.7086749, -630.16563, 50951.026, 2.9508724],
      high: [0.57947247, -649.90228, -3780.6714, 3.9178395],
    },
  }),
  // HCO: no data.
  None,
  // HCHO: no data.
  None,
  // COOH: no data.
  None,
  // HCOOH: no data.
  None,
  // N2. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.62526577, -31.779652, -1640.7983, 1.7454992],
      high: [0.87395209, 561.52222, -173948.09, -0.39335958],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.85439436, 105.73224, -12347.848, 0.47793128],
      high: [0.88407146, 133.57293, -11429.64, 0.24417019],
    },
  }),
  // N. LEVIN ET AL (1990)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.83724737, 439.9715, -174507.53, 0.10365689],
      high: [0.83724737, 439.9715, -174507.53, 0.10365689],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.83771661, 442.4327, -175784.46, 0.89942915],
      high: [0.83771661, 442.4327, -175784.46, 0.89942915],
    },
  }),
  // NO. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.60262029, -62.017783, -139.54524, 2.0268332],
      high: [0.7800905, 304.86891, -94847.722, 0.52873381],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.95028758, 76.667058, -9989.4764, -0.0062776717],
      high: [0.86215238, 445.68223, -238564.66, 0.46209876],
    },
  }),
  // NO2. SVEHLA (1966)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.573791, -126.36034, 2156.6823, 2.2287492],
      high: [0.64239645, 0.60012144, -27020.876, 1.6570566],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.48574998, -507.0211, 46605.82, 3.6444556],
      high: [0.97660465, 727.60751, -325279.89, -0.60899123],
    },
  }),
  // NH3. ZELEZNIK & SVEHLA (1970) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.56652403, -367.18083, 31663.844, 2.2647443],
      high: [0.59761003, -280.27339, 3753.2457, 1.9910129],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [1.7498387, 291.95254, -33033.738, -5.0944985],
      high: [0.64477673, -912.94723, 16890.182, 3.6939751],
    },
  }),
  // HCN. ZELEZNIK & SVEHLA (1970) SVEHLA (1994)
  Some(TransportFit
  {
    viscosity: PropertyFit
    {
      boundary: 1000.0,
      low: [0.94863717, -148.9149, 15258.721, -0.72592817],
      high: [0.57370725, -852.39973, 179536.41, 2.4032031],
    },
    conductivity: PropertyFit
    {
      boundary: 1000.0,
      low: [1.1749061, -191.00307, 15714.065, -1.3488014],
      high: [0.50543688, -1389.1056, 280031.44, 4.209513],
    },
  }),
];
