# Agent Workflow: From Installed Game to Verified Environment

> **Implementation note:** The conceptual stages below are executed in `vidyagym build --staged`
> by the declarative modular pipeline (`vidyagym/builder/workflows/default.yaml`):
> `explore -> build -> verify_structural -> solve -> verify_full -> package`.
> Run `vidyagym init <dir>` to scaffold a workspace with `notes/`, `.vidyagym/workflow.yaml`,
> skills, and `AGENTS.md`. Working notes live in `<dir>/notes/`; the shippable environment package
> lives cleanly in `<dir>/vidyagym-<id>/`.

## Overview

The Builder agent operates as an evidence-gated compiler with experiments in the loop. It may generate code
and hypotheses, but no capability is accepted because the code compiles or the agent says it looks right.
Each stage produces artifacts and must pass a gate.

```mermaid
flowchart LR
    I[Intake] --> R[Recon]
    R --> P[Route plan]
    P --> V[Vertical slice]
    V --> S[Signal discovery]
    S --> K[Step + reset]
    K --> T[Task + reward]
    T --> Q[Qualification]
    Q --> B[Bundle]
    Q -. failure .-> S
    Q -. route failure .-> P
```

## Stage 0: Intake and safety boundary

Inputs:

- game title, platform/store, version, and install path;
- proof-by-presence of a user-owned installation or user-provided dump;
- single-player/offline mode;
- desired task and acceptable observations/actions;
- whether privileged state is allowed during training;
- performance target and available hardware.

Immediate stop conditions:

- online-only competitive client;
- active anti-cheat with no official/community offline launch path;
- requested bypass of anti-cheat, DRM, ownership, or account restrictions;
- no legal source for required game files;
- task requires harming public multiplayer integrity.

Output: `INTAKE.yaml` with explicit scope and exclusions.

## Stage 1: Recon

### 1.1 Static fingerprinting

Read only:

- executable architecture and managed/native status;
- engine signatures and version;
- game/title/store IDs;
- critical file hashes;
- installed loaders and mod directories;
- anti-cheat files and known launcher protections;
- save, config, log, and crash-report locations;
- renderer and input backends;
- command-line flags.

This extends universal-modder's `um scan` model with environment-specific questions:

- Can the game pause and single-step?
- Can it run unfocused, headless, or faster than real time?
- Is there a stable tick counter?
- Is controller input injectable without foreground focus?
- Are savestates or deterministic checkpoints available?
- Can multiple isolated instances run?
- Does the engine expose reflection, scripting, console commands, or replay?

### 1.2 Living ecosystem research

Search in priority order:

1. official mod/API/editor documentation;
2. current community loader and version matrix;
3. engine-native learning packages;
4. open source ports, static recompilations, and reimplementations;
5. emulator scripting/debug APIs;
6. game-specific memory maps, replay parsers, and bot frameworks;
7. only then generic native hooks or screen automation.

Every dependency record includes repository URL, license, last verified commit/tag, supported game version,
and required retail files.

### 1.3 Recon report

```yaml
game:
  name: Example Game
  build: "1.2.3"
  executable_sha256: ...
engine: {family: unity, runtime: mono, version: 2022.3.21f1}
offline_route: true
protections: {online_anticheat: EAC, offline_launcher: official}
candidate_routes:
  - id: bepinex_bridge
    capability_ceiling: 4
    confidence: high
  - id: process_memory
    capability_ceiling: 2
    confidence: medium
  - id: pixels_input
    capability_ceiling: 0
    confidence: high
```

Gate: at least one safe route and one reset strategy are plausible.

## Stage 2: Route planning

Score each route on:

- semantic observation access;
- action fidelity;
- clock control;
- reset quality and latency;
- determinism;
- headless/faster-than-real-time ability;
- parallelization;
- game-version robustness;
- implementation effort;
- dependency and legal risk;
- community acceptance.

The agent should choose the cheapest route that meets the requested task, not the most invasive route.

Examples:

- A speedrun evaluator may need pixels, controller input, timer, and level-complete state—emulator memory is
  enough.
- A multi-agent shooter trainer needs actor identities, team/objective events, spawn/reset control, and
  simultaneous input—use a scripting or native bridge.
- A skating physics policy needing millions of samples probably needs the Rust engine or recomp, not RPCS3
  in real time.

Output: `ROUTE_PLAN.md`, including fallback and upgrade paths.

Gate: route capabilities are tied to concrete APIs or experiments, not assumptions.

## Stage 3: Build the thinnest vertical slice

Implement only:

1. launch and connect;
2. read one game tick;
3. read one observation;
4. apply one action;
5. observe the expected change;
6. restore one starting state;
7. cleanly close.

The first acceptance trace should resemble:

```text
tick 1040: x=12.250, button.jump=0
apply jump for 1 tick
tick 1041: x=12.250, vy=4.812, grounded=0
restore checkpoint A
tick 1040/epoch 2: x=12.250, vy=0.000, grounded=1
```

Do not build full rewards, entity tensors, or scenario libraries before this works.

Gate: action causes a repeatable, task-relevant state transition and reset reverses it.

## Stage 4: Discover observations and events

### 4.1 Prefer named semantic surfaces

Use, in order:

- official API or game scripting;
- reflected engine fields/events;
- mod-loader hooks;
- replay/spectator telemetry;
- emulator memory and watchpoints;
- process memory/signature scans;
- computer vision/OCR.

### 4.2 Differential experiments

For unknown state, construct paired traces:

- before/after damage;
- before/after score;
- grounded/airborne;
- menu/world;
- holding/not holding an item;
- objective incomplete/complete;
- living/dead;
- same visible state with one hidden variable changed.

Search for candidate values, then perturb and repeat across checkpoints, levels, restarts, and game builds.
A memory address is not accepted until its type, endianness, lifetime, ownership, and update timing are
known.

### 4.3 Event extraction

Prefer hooking a semantic event or the function that changes state. If only polling is available, convert
state deltas to events with explicit caveats:

```text
DamageTaken(amount=old_health-new_health)
```

Polling cannot distinguish all causes or intermediate events; the manifest marks those events as derived
rather than native.

### 4.4 Signal evidence levels

- **E0 Unknown:** plausible name/address only.
- **E1 Correlated:** changes in expected experiments.
- **E2 Causal:** controlled action changes it while controls do not.
- **E3 Cross-context:** holds across levels, checkpoints, seeds, and restarts.
- **E4 Oracle-matched:** agrees with an independent source or exact replay trace.
- **E5 Version-robust:** resolved symbolically or validated on multiple supported builds.

Only E3+ signals should drive benchmark termination. Training shaping may use E2 signals if labeled.

Gate: every policy-facing semantic field and reward event has evidence metadata.

## Stage 5: Establish the clock

Test:

- whether the game pauses when unfocused;
- whether action application occurs before or after the sampled update;
- whether render and simulation ticks differ;
- whether one bridge request advances exactly one or several ticks;
- input buffering and release semantics;
- whether fixed timestep changes alter physics;
- whether loading screens and menus increment the same counter.

Use a pulse experiment:

1. hold a control for exactly one requested tick;
2. release;
3. record action receipt, game tick, position/velocity, pixels, and event sequence;
4. repeat 1,000 times from the same checkpoint.

Measure action-to-state latency and stale observation rate. A real-time backend gets statistical timing
guarantees, not “exact step” language.

Gate: `step()` ordering and jitter are measured and documented.

## Stage 6: Build and verify reset

Reset routes, strongest first:

1. construct state through source/native test API;
2. restore engine-native snapshot;
3. emulator savestate;
4. in-game scenario/console reset;
5. load a dedicated save;
6. process restart plus scripted menu navigation.

Test at least:

- 100 repeated resets;
- post-reset state fingerprint distribution;
- first-action outcome after reset;
- RNG behavior with same and different seeds;
- leaked state: cooldowns, AI targets, event queues, physics contacts, audio, menus, and input latches;
- reset after terminal success, death, pause, and bridge timeout.

If exact reset is impossible, define a distributional reset contract and report it honestly.

Gate: reset success rate, latency, and residual-state tests meet the task's threshold.

## Stage 7: Define task and reward

The task contract states:

- initial-state family;
- policy-visible goal;
- success predicate;
- terminal failures;
- truncation horizon;
- action and observation profile;
- training reward;
- independent evaluation metric.

The agent may propose shaping, but task success must remain simple, inspectable, and game grounded. Reward
terms are generated from the event ledger rather than ad hoc reads scattered through hooks.

Gate: reward invariants, no-op policy, random policy, scripted success, scripted failure, and adversarial
probe tests pass.

## Stage 8: Qualification

### Required test suites

**API contract**

- observations belong to declared spaces;
- actions outside spaces are rejected;
- terminated/truncated semantics;
- seed behavior;
- close is idempotent;
- no step before reset or after episode end.

**Synchronization**

- monotonic ticks and event sequences;
- no stale frame/state mixtures;
- exact action duration where claimed;
- no reward outside transition interval.

**Reset**

- state fingerprint;
- leaked event/action state;
- repeated reset reliability and latency.

**Determinism**

- same checkpoint + seed + action trace;
- divergence tick and state components;
- explicitly stochastic evaluation mode.

**Oracle**

- game trace versus adapter trace;
- recomp/reimplementation versus original game trace;
- event totals versus score/HUD/replay.

**Reward**

- no-op and random baselines;
- scripted policy ordering;
- metamorphic tests;
- exploit probes;
- shadow evaluator agreement.

**Soak and failure**

- long rollouts;
- process crash;
- bridge disconnect;
- malformed message;
- instance restart;
- disk-full and timeout behavior where practical.

Gate: qualification report contains no unexplained critical discrepancy.

## Stage 9: Package

The packager includes:

- source code and patches written for the adapter;
- installer that verifies the user's game hashes;
- task/reward/schema files;
- checkpoint creation recipes;
- tests and benchmark scripts;
- dependency lockfiles;
- source attribution and licenses;
- `EVIDENCE.md`;
- removal instructions.

The packager excludes:

- retail binaries or assets;
- decompiled source;
- user saves and savestates;
- leaked symbols or source;
- secrets and local absolute paths.

Gate: clean-room install against an owned game succeeds, and a content scanner finds no retail-derived
payload.

## Stage 10: Maintain across game updates

On a new game build:

1. compute changed hashes and classify impacted modules;
2. rerun symbolic resolution and vertical-slice tests;
3. rerun signal and oracle qualification;
4. issue a new environment identity;
5. keep old trajectories tied to the old identity;
6. never silently claim compatibility.

Symbolic hooks, reflection names, signatures with structural checks, and game-owned IDs age better than
absolute addresses.

## Human review points

Human judgment is required when:

- task semantics remain ambiguous;
- reward shaping changes intended behavior;
- the only route modifies a protected binary or uses an unclear license;
- a checkpoint may contain retail content;
- an inferred signal cannot reach E3 evidence;
- the package will be published;
- an expensive real-time environment will consume substantial compute.

The goal is not to remove humans from environment design. It is to turn hidden engineering assumptions
into explicit, testable artifacts so human review is focused where meaning and risk actually live.

