# Thermodynamics and AE121 nozzle integration

December 6, 2026. Sources are Ernest Yeung’s 2015 `LaTeXandpdfs/thermo.tex` and Part 4 of `LaTeXandpdfs/Propulsion.tex`, lines 1637–1803 in this checkout. The corresponding original PDFs identify the derivative discussion as §6.4.1 and the thrust result as Eq. (37).

## Placement

- The equilibrium thermodynamics topic integrates heating, the kinetic and equilibrium derivations of pressure, the first law, heat capacities, the diesel compression problem, Gibbs free energy, and the thermodynamic potentials. It retains the heat-one-form evaluation on a tangent and the constant-entropy and constant-temperature changes of coordinates.
- The statistical gas topic includes the Gibbs distribution, chemical potential, barometric example, classical gas partition functions with internal degrees of freedom, and mixing. The phase and chemical-equilibrium topic includes reaction constraints, mass action, latent heat, pure substances, saturation, and the Antoine fit.
- The transport topic includes enthalpy carried by matter, the Joule–Thomson calculation, local equilibrium, entropy production, diffusion, stress, and moving-volume balances. The two original numerical excerpts appear in the numerical notes near the back of the master.
- The shared nozzle topic carries the AE121 Eqs. (32)–(37) from the conversion of thermal-physics units through the two-station area relation and the ideal choked thrust expression. The cold-gas topic refers to it and retains its general momentum integral and feed-system application.

## Corrections made in the course of integration

- Treat the coefficient of the volume differential as `Lambda_V` in the reversible heat one-form, and use the actual heat exchange and entropy production separately for irreversible processes. A local change of coordinates holds its specified other coordinate fixed. The constant-entropy compressibility derivation remains valid at zero thermal expansion without taking a ratio of vanishing temperature derivatives.
- State the internal-energy cancellation for an ideal gas before imposing a path constraint. Form free-energy inequalities using changes in the system and reservoir together. Distinguish latent heat per particle from the sample’s total enthalpy using the specific volume per particle.
- Use the dimensionally correct pressure-work part of enthalpy per particle. Apply the consistent work sign in the piston version of throttling and the slope sign for Joule–Thomson warming. Use the negative rotational Boltzmann exponent, correct molecular mass and quantum-concentration exponent, and distinguish the exact rotor sum from its high-temperature integral.
- Express geometric flux using insertion into the volume form. In a curvilinear coordinate frame the stress divergence includes the connection term acting on the free covector index.
- In AE121, distinguish temperature in energy units from kelvins, particle mass from Mach number, and specific gas constant from the universal molar constant. The bulk modulus differentiates pressure with respect to fractional volume, so the prefactor is the same sample volume used in the derivative. The original subscript 0 maps to explicit `stag` in the nozzle derivation. The tank balances retain their existing notation and provide the translation.
- The thrust section distinguishes the exit momentum balance from the flow model that supplies its inputs. The expanded Eq. (37) uses a sonic geometric throat, attached isentropic expansion with constant composition and heat capacities, and a uniform axial exit. The balance admits actual exit states from other flow regimes.

## Checks

The numerical compression and oxygen-pressure values were reproduced, along with real-gas isentropic and isenthalpic derivatives for a van der Waals closure. For a calorically perfect gas at exit Mach 2, the two-station area relation and sonic mass flow gave the same exit mass flow, and the pressure-drop exit speed matched the Mach-number calculation. The two forms of the thrust expression and the fixed-stagnation-pressure temperature cancellation agreed numerically.
