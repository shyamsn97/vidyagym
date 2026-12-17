---
name: vidyagym
description: >-
  Build, modify, verify or train on real-game Gymnasium environments with VidyaGym.
  Use for native Linux or Proton games, rendered RGB capture, multi-agent POVs,
  fast resets, scripted teachers, vidyagym.make, deployment and verification.
---

# Build a VidyaGym environment

Deliver `vidyagym-<id>/` for `vidyagym.make("<id>/<task>")`. For existing packages,
read `NOTES.md`, manifest, plugin, tasks and teacher first. Preserve working integrations.
Choose the experiments that answer your open questions. A playable bridge alone does
not demonstrate a working teacher.

## Contract

- Work in the current workspace and GPU host. Never nest deployments, bypass DRM or
  anti-cheat, switch Steam online or edit `loginusers.vdf`. Keep retail data, dumps
  and experiments in `.game_data/` or `notes/`. Ship redistributable source, pinned
  dependencies, tests and verified evidence only.
- Define native success, failure, controls, resets and measurable teacher goals in
  `NOTES.md`. Keep the authentic full objective as default. No idle wins or positive
  idle returns. Test reward and termination logic offline and against real gameplay.
- Use real rendered RGB, native HUD and low-level controls. For multiple players use
  simultaneous agent-keyed actions and distinct POVs. Keep privileged state out of
  policy observations. VidyaGym handles launch, scheduling, capture and checks.
- Prefer `until: lockstep, step_hz: 5` when the game can freeze. Set `ticks_per_step`
  from simulation Hz, not render FPS. Adapt the rate if needed; use `ready` for turns
  and `period` for free-running games. Default to 1×. Where acceleration is possible,
  support `options.speed` up to 32×, declare `timescale`, report native `tick` and
  `info.sim_t`, and preserve work per decision. Measure actual throughput.

## Tools

- `doctor`, `games scan`, `new`, `install`: [package and plugin](references/package-and-plugin.md).
  `bridge spec` and `bridge check`: [integration and capture](references/bridge-and-capture.md);
  for Unity see the [lockstep playbook](references/engines/unity.md).
- `session` inspects live observations; `qualify` isolates control and speed problems.
  See [failure evidence and diagnostics](references/qualify-and-forensics.md#attached-diagnostics).
- Use `forensics` for [recorded development trials](references/teacher-development.md),
  including the first baseline and losses. Iterate while progress is possible within
  budget. A failed speed probe permits 1× development, not an accelerated success claim.

## Delivery

[Checkpoint the best tested package and verify it cold](references/qualify-and-forensics.md#checkpoint).
Respect `VIDYAGYM_OPTIMIZE_UNTIL_EPOCH`; if only `VIDYAGYM_DEADLINE_EPOCH` is set,
reserve the last 20 minutes for verification and review. Stop attached hosts and remove
undeclared temporary inspection packages before the foreground `vidyagym verify`.
Use the supplied flags and report paths. Inspect scored video and POVs. Record actual
throughput, wins by profile and unmet requirements in `NOTES.md`. A failed check or
missing required evidence means incomplete delivery. Never substitute a development clip.

Only if requested, [collect data](../vidyagym-collect/SKILL.md) or
[train](references/policies-and-training.md) after verification.
