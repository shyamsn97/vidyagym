---
name: vidyagym-construct-and-verify-reset
description: Implement and verify the bridge's reset so every episode starts from the task's start state. Use when building reset for a VidyaGym task (constructing worlds/levels, teleporting, clearing inventory, restoring snapshots).
---

# Construct and verify reset

`reset` must leave nothing from the previous episode. Use the strongest route the game offers:

1. construct the state through game APIs (load or generate the level, place the player, set
   health, inventory, time, and weather, clear entities and velocity);
2. engine or emulator snapshots;
3. reload a lab save the bridge creates itself on first run;
4. restart the process (slow; last resort).

Build the start state from code at runtime. Never ship game saves or worlds in the package.
The whole task spec (layout, spawn, goal, start position) arrives in reset `options` from
`Task.reset_options(seed, start)`; `tasks.py` is its only source, and the bridge builds it
without task constants of its own (`vidyagym-design-task-and-reward`).

`start` asks for an episode that begins partway through the task. The task turns it into concrete
options (a spawn point along the course, items already collected) and the bridge must build a
state that looks like it was reached by playing: same world, the player placed and oriented as a
player would be there, no leftover velocity or damage. Qualification starts episodes at several
points and relies on them being faithful.

## Snapshot and restore

Implement the protocol's `snapshot` and `restore` commands and claim `snapshot: true` whenever the
world is static during an episode (courses, arenas, puzzles) or all task-relevant state fits in a
few fields. Qualification then searches for a way through each stretch of the task; random play
cannot cross anything that needs a run-up or timing, so without snapshots precise tasks fail
`stretches_witnessed`.

For a static world a snapshot is small: the player's position, velocity, rotation, on-ground and
fall state, plus any bridge-side episode counters (last platform, sent events). Keep snapshots in
memory keyed by id; `restore` puts all of it back and replies like `reset`. Verify it: snapshot,
step a few times, restore, and the state and fingerprint must match the snapshot.

Skip snapshots only when the state is genuinely large or opaque (an open world with running
simulation), and record why in `.vidyagym/NOTES.md`.

As part of reset: release held inputs, clear the event queue, let the world settle, then compute
the `fingerprint` as a hash of task-relevant state (the built layout, player position rounded
sensibly, velocity, health, key world blocks or entities). Equal start states must give equal
fingerprints, and different layouts different ones. Echo the options as applied in
`info.built`.

## Verify

- `vidyagym bridge check <id>` resets twice and requires the same fingerprint with a new epoch.
- `vidyagym qualify` (`spec_drives_world`) resets with the specs for two seeds: the fingerprints
  must differ and `info.built` must match what was sent.
- Reset after success, after failure, and mid-episode; the first observation must match each time.
- `vidyagym qualify` always runs the fingerprint check. It runs determinism checks only if
  `hello` claims `deterministic: true`, so claim it only if repeated runs really match.
