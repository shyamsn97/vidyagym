---
name: vidyagym-discover-game-signals
description: Discover and validate semantic game observations and events for a VidyaGym adapter. Use when a task needs game state not yet exposed by the bridge, including reflection fields, memory values, hooks, logs, replay data, or vision-derived signals.
---

# Discover game signals

Prefer named game-owned surfaces: official APIs, scripting, reflected fields, loader hooks, replay or
spectator telemetry, emulator memory, process memory, then vision.

For an unknown signal, run controlled paired experiments such as before/after damage, grounded/airborne,
inventory absent/present, objective incomplete/complete, alive/dead, or same visible state with one hidden
variable changed.

For every field/event record:

- source and data type;
- update boundary and lifetime;
- supported game builds;
- policy visibility (`human`, `structured_visible`, `privileged`, `debug`);
- evidence level E0–E5;
- experiments and independent oracle;
- known failure modes.

Evidence levels:

- E0: plausible name/address;
- E1: correlated;
- E2: controlled action changes it;
- E3: valid across checkpoints, seeds, levels, and restarts;
- E4: agrees with an independent oracle;
- E5: symbolically resolved or validated across supported builds.

Only E3+ signals may drive benchmark termination. E2 shaping signals must be capped and labeled. A memory
address or plausible field name alone is not evidence.

Prefer native semantic events. If polling deltas, label events as derived and document missed intermediate
transitions or ambiguous causes.
