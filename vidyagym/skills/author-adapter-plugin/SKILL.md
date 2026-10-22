---
name: vidyagym-author-adapter-plugin
description: Write the Python side of a VidyaGym environment package (plugin.py spaces and the vidyagym.adapters entry point). Use once a bridge answers, to make vidyagym.make("<id>/<task>") work.
---

# Author the adapter plugin

`vidyagym new` already generated the package. Python-side work is small:

- `src/vidyagym_<id>/plugin.py`: `OBSERVATION_SPACE`, `ACTION_SPACE`, and
  `plugin = SimplePlugin.from_manifest(...)`. The generic `BridgeAdapter` does the transport,
  launch, and decoding; do not write a custom adapter for a bridge game.
- `src/vidyagym_<id>/tasks.py`: one class per task (see `vidyagym-design-task-and-reward`).
- `pyproject.toml`: the `vidyagym.adapters` entry point is already wired. Add dependencies only
  if tasks need them.

## Spaces

- Observation is `Dict(pixels=Box(0, 255, (H, W, 3), uint8), state=Dict(...))`. `pixels` is
  required (`VidyaEnv` and `package check` reject spaces without it) and must match the frame
  the bridge sends exactly. `state` keys must match the bridge's `state` object
  exactly; use bounded `Box`es where bounds are known and `Discrete` for flags and enums.
- Every environment also observes `text`, built by the task's `describe(state)` in `tasks.py`
  (`vidyagym-design-task-and-reward`). Do not put `text` in `OBSERVATION_SPACE`; `VidyaEnv`
  adds it.
- The action space is yours to design: any Gymnasium space that fits how the game is played.
- Set `NOOP_ACTION` (passed as `noop_action=` to `from_manifest`) to the action that does nothing.
  Qualification uses it to check that doing nothing earns nothing.
- Users can request `obs_mode="pixels"`, `"text"`, or `"state"`; nothing extra is needed.

## Check

```bash
vidyagym install vidyagym-<id> --json          # editable install; re-run after manifest changes
vidyagym adapters list                          # shows <id> with its tasks
vidyagym bridge check <id> --wait 600           # validates replies against your spaces
vidyagym run <id>/<task> --max-steps 50
```

Importing the plugin must not launch anything or touch the network.
