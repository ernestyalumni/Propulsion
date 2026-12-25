# Product Intent (PRD)

This current product-intent record is maintained by `pdd intent apply`.
Each accepted change links to an immutable intent event.

<!-- pdd-intent-entry:port-pious-squid-astrodynamics-into-propulsion-161d927d:start -->
## Port pious-squid astrodynamics into Propulsion

- Intent event: [`docs/intents/intent__port-pious-squid-astrodynamics-into-propulsion-161d927d.md`](intents/intent__port-pious-squid-astrodynamics-into-propulsion-161d927d.md)
- Change kind: `add`
- Supersedes: none
- Scope: `existing_pdd_change`
- Technology: `C++ and Rust`

> Hi, given this repo, /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/Propulsion  I want you to take a look at these 2 repos: in /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/david-rc-dayton  these 2: /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/david-rc-dayton/pious-squid  and /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/david-rc-dayton/pious_squid  take a look at the code there, it appears to be an astrodynamics library. Take the physics that is being modeled in those 2 repos, make sure there's a write up in our Propulsion meganotes or mononotes, etc. deriving, presenting, and providing derivations when necessary for the mathematical physics that is being modeled, then incorporate fully the entirety of the astrodynamics library and everything else pious_squid is capable of or is demonstrating, showing, etc. Also i don't know where pious_squid and pious-squid intersect, just figure out where and what they overlap or intersect and then don't do the duplication, no need for this duplication in our "port" over into our Propulsion repo. Remember when porting over code follow TDD test driven development, and PDD prompt driven development, and have both a C++ and Rust application for any and all the "backend". If there are any front end leements to either of those repos, then make it pure typescript in our Propulsion repo and have it run directly Rust code; absolutely no Typescript doing any "backend", and any mathematical physics routines, none at all. It's super weird and a weakness if there's any typescript in piousXsquid repos having physics or math code written in typescript. Ok please work on this
<!-- pdd-intent-entry:port-pious-squid-astrodynamics-into-propulsion-161d927d:end -->

<!-- pdd-intent-entry:liquid-rocket-engines-and-flexible-starship-6dof-9bc7d126:start -->
## Liquid rocket engines and flexible Starship 6DOF library

- Intent event: [`docs/intents/intent__liquid-rocket-engines-and-flexible-starship-6dof-9bc7d126.md`](intents/intent__liquid-rocket-engines-and-flexible-starship-6dof-9bc7d126.md)
- Change kind: `add`
- Supersedes: none
- Scope: `existing_pdd_change`
- Technology: `Rust, C++ and CUDA C++`

> for this repo: /Users/ernestyeung/.openclaw/workspace/repos/Propulsion
> we've being developing a satellite orbit simulation based upon pious squid. I want you to take all the context all the propulsion books we've been reading and write a full "library" in our Rust and C++ and CUDA C++ modeling the liquid propellant rockets and rocket engines, and then flexible body spacecraft just like Starship and the booster, implement the 6 DOF please and from pious squid we could get clues on building a realsitic atmospher model for Starship to fly through both Earth and Mars, please megaswarm megaspawn to help this effort out
<!-- pdd-intent-entry:liquid-rocket-engines-and-flexible-starship-6dof-9bc7d126:end -->
