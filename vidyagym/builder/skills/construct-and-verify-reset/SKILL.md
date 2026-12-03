---
name: vidyagym-construct-and-verify-reset
description: Implement and verify the bridge's reset so every episode starts from the task's start state. Use when building reset for a VidyaGym task (constructing worlds/levels, teleporting, clearing inventory).
---

# Construct and verify reset

`reset` must leave nothing from the previous episode. Use the strongest route the game offers:

1. construct the state through game APIs (load or generate the level, place the player, set
   health, inventory, time, and weather, clear entities and velocity);
2. engine or emulator snapshots;
3. reload a lab save the bridge creates itself on first run;
4. restart the process (slow; last resort).

Build the start state from code at runtime. Never ship game saves or worlds in the package.
The whole task spec (layout, spawn, goal) arrives in reset `options` from
`Task.reset_options(seed)`; `tasks.py` is its only source, and the bridge builds it without task
constants of its own (`vidyagym-design-task-and-reward`).

As part of reset: release held inputs, clear the event queue, restart action and event `seq` at 0, wait
(on the live game, never pausing it) until the world settles, then compute
the `fingerprint` as a hash of task-relevant state (the built layout, player position rounded
sensibly, velocity, health, key world blocks or entities). Equal start states must give equal
fingerprints, and different layouts different ones. Echo the options as applied in
`info.built`.

The game keeps running during and after reset, and VidyaEnv starts its clock when reset
returns, so reply only once the start state is stable: the player standing still, no animation
playing, nothing left to load. A start state that drifts while the agent's first period runs is
not a start state.

## Verify

- `vidyagym bridge check <id>` resets twice and requires the same fingerprint with a new epoch.
- `vidyagym qualify` (`spec_drives_world`) resets with the specs for two seeds: the fingerprints
  must differ and `info.built` must match what was sent.
- Reset after success, after failure, and mid-episode; the first observation must match each time.
- Define `start_matches(state)` on the task (returns `True`, or a string explaining what differs):
  both `vidyagym qualify` (`reset` check on cold boot) and `vidyagym trace verify` check every
  reset with it, so unready menus, missing entities, or misconfigured starts (a deck, a loadout,
  a level) fail immediately.
- `vidyagym qualify` always runs the fingerprint check. It runs determinism checks only if
  `hello` claims `deterministic: true`, so claim it only if repeated runs really match.
