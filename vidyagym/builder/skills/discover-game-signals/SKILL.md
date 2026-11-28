---
name: vidyagym-discover-game-signals
description: Find and validate the game values and events a VidyaGym task needs (positions, health, progress, success/failure). Use when the bridge must expose state or events not yet available.
---

# Discover game signals

Prefer named game-owned sources: official APIs, loader hooks and events, reflected fields, then
memory, then vision.

For each value or event you add to the bridge:

1. Name it after what it means (`on_ground`, `checkpoint_reached`), not where it came from.
2. Prove it with a controlled experiment against the live game: perform the action that should
   change it and confirm it changes, and confirm it does not change otherwise. Use
   `vidyagym run` or a short `vidyagym.make()` script that prints `obs["state"]` and
   `info["events"]` per step.
3. Prefer native events (the game says it happened) over polling deltas. If you derive an event
   by polling, note it in `.vidyagym/NOTES.md`.
4. Add it to `state` (and to `plugin.py`) or emit it as an event with a stable `kind` and a small
   `payload`.

Every task needs a **continuous progress quantity**: something that changes a little on most
steps an agent moves toward the goal, such as distance along the path to the goal, enemy health
removed, or ticks survived. Expose the finest one the game has, not just milestones (platforms,
checkpoints, rooms). Put it in `state` if the policy may see it, otherwise in the reply's `info`
(the task reads `transition.info`).

Only proven signals may end episodes. A plausible field name is not proof. Keep anything that
would reveal the answer to the policy (hidden goal coordinates, debug flags) out of `state` unless
the task intends it to be visible.
