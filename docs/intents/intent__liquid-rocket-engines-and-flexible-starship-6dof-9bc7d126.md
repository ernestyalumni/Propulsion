# Intent: Liquid rocket engines and flexible Starship 6DOF library

<!-- pdd-intent-id: liquid-rocket-engines-and-flexible-starship-6dof-9bc7d126 -->
<!-- pdd-intent-sha256: 9bc7d12677d42f27d0680cea9503dd5ffc15412583a0c866a57563a85fc8bced -->

## Record

- Intent ID: `liquid-rocket-engines-and-flexible-starship-6dof-9bc7d126`
- Kind: `add`
- Supersedes: none
- Source kind: `inline`
- Source reference: `not applicable`
- Request SHA-256: `9bc7d12677d42f27d0680cea9503dd5ffc15412583a0c866a57563a85fc8bced`
- Project scope: `repository`
- Adoption scenario: `existing_pdd_change`
- Technology: `Rust, C++ and CUDA C++`
- Recorded by hand from `pdd intent plan`, which makes no model call.
  `pdd intent apply` was not run, so there is no apply receipt under
  `.pdd/intents/`.

## Original Request

> for this repo: /Users/ernestyeung/.openclaw/workspace/repos/Propulsion
> we've being developing a satellite orbit simulation based upon pious squid. I want you to take all the context all the propulsion books we've been reading and write a full "library" in our Rust and C++ and CUDA C++ modeling the liquid propellant rockets and rocket engines, and then flexible body spacecraft just like Starship and the booster, implement the 6 DOF please and from pious squid we could get clues on building a realsitic atmospher model for Starship to fly through both Earth and Mars, please megaswarm megaspawn to help this effort out

## Must Stay Unchanged

- None stated.

## Examples

- Starship and its booster, as flexible vehicles with six degrees of freedom.
- Starship flying through the atmospheres of Earth and Mars.

## Where It Is Built

- Contract between the modules: [`Cosmos/VEHICLE_LIBRARY.md`](../../Cosmos/VEHICLE_LIBRARY.md)
