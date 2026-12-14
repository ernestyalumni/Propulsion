# Intent: Port pious-squid astrodynamics into Propulsion

<!-- pdd-intent-id: port-pious-squid-astrodynamics-into-propulsion-161d927d -->
<!-- pdd-intent-sha256: 161d927d7e83fdadcbb67c502f3da1b2d0a4751fe4770ece0465f06a5929d748 -->

## Record

- Intent ID: `port-pious-squid-astrodynamics-into-propulsion-161d927d`
- Kind: `add`
- Supersedes: none
- Approval ID: `port-pious-squid-astrodynamics-into-propulsion-161d927d`
- Source kind: `inline`
- Source reference: `not applicable`
- Request SHA-256: `161d927d7e83fdadcbb67c502f3da1b2d0a4751fe4770ece0465f06a5929d748`
- Project scope: `repository`
- Adoption scenario: `existing_pdd_change`

- Technology: `C++ and Rust`

## Original Request

> Hi, given this repo, /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/Propulsion  I want you to take a look at these 2 repos: in /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/david-rc-dayton  these 2: /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/david-rc-dayton/pious-squid  and /media/propdev/Expansion/openclaw/.openclaw/workspace/repos/david-rc-dayton/pious_squid  take a look at the code there, it appears to be an astrodynamics library. Take the physics that is being modeled in those 2 repos, make sure there's a write up in our Propulsion meganotes or mononotes, etc. deriving, presenting, and providing derivations when necessary for the mathematical physics that is being modeled, then incorporate fully the entirety of the astrodynamics library and everything else pious_squid is capable of or is demonstrating, showing, etc. Also i don't know where pious_squid and pious-squid intersect, just figure out where and what they overlap or intersect and then don't do the duplication, no need for this duplication in our "port" over into our Propulsion repo. Remember when porting over code follow TDD test driven development, and PDD prompt driven development, and have both a C++ and Rust application for any and all the "backend". If there are any front end leements to either of those repos, then make it pure typescript in our Propulsion repo and have it run directly Rust code; absolutely no Typescript doing any "backend", and any mathematical physics routines, none at all. It's super weird and a weakness if there's any typescript in piousXsquid repos having physics or math code written in typescript. Ok please work on this

## Must Stay Unchanged

- Also i don't know where pious_squid and pious-squid intersect, just figure out where and what they overlap or intersect and then don't do the duplication, no need for this duplication in our "port" over into our Propulsion repo.

## Examples

- deriving, presenting, and providing derivations when necessary for the mathematical physics that is being modeled, then incorporate fully the entirety of the astrodynamics library and everything else pious_squid is capable of or is demonstrating, showing, etc.
- Remember when porting over code follow TDD test driven development, and PDD prompt driven development, and have both a C++ and Rust application for any and all the "backend".

## Candidate Product Areas

- None stated.
