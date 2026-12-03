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
  required (`VidyaEnv` and `package check` reject spaces without it); VidyaGym captures it from
  the game window at the manifest's `frame` size. `state` keys must match the bridge's `state`
  object exactly; use bounded `Box`es where bounds are known and `Discrete` for flags and enums.
  Other keys (a `Text` log, the cards in hand) are read from the bridge reply key of that name.
- Every environment also observes `text`, built by the task's `describe(state)` in `tasks.py`
  (`vidyagym-design-task-and-reward`). Do not put `text` in `OBSERVATION_SPACE`; `VidyaEnv`
  adds it.
- Set `NOOP_ACTION` (passed as `noop_action=` to `from_manifest`) to the action that does nothing.
  Qualification uses it to check that doing nothing earns nothing.
- Users can request `obs_mode="pixels"`, `"text"`, or `"state"`; nothing extra is needed.

## Actions

Every VidyaGym environment defaults to VidyaGym's canonical **`STANDARD_ACTION_SPACE`** so a
single multi-game model can train across games without per-game action adapters:

- **Default — universal keyboard + `yaw`/`pitch` (real-time / 3D / 2D action games):**
  Omit `action_space` and `noop_action` in `plugin_from_manifest(...)`:

  ```python
  plugin = plugin_from_manifest(
      MANIFEST,
      observation_space=OBSERVATION_SPACE,
      tasks=TASKS,
  )
  ```

  `plugin_from_manifest` automatically wires `STANDARD_ACTION_SPACE` (physical keys `w`, `a`, `s`,
  `d`, `space`, `shift`, `ctrl`, `alt`, `tab`, `esc`, `enter`, `e`, `q`, `r`, `f`, `g`, `c`, `x`,
  `z`, `v`, `b`, `1`–`5`, arrows, `mouse_left`/`mouse_right`/`mouse_middle`, plus scalar `yaw` and
  `pitch` Boxes discretized by `DiscreteActions` into 11 mu-law bins) AND VidyaGym's built-in host
  OS input driver (`input.mode: host` in `vidyagym.yaml`).

  Declare `input.active_controls` in `vidyagym.yaml` (e.g. `[w, a, s, d, space, mouse_left, yaw,
  pitch]`) and tune `input.mouse_counts_per_deg` (plus `invert_yaw` / `invert_pitch` if needed).
  Policies still see the full canonical `STANDARD_ACTION_SPACE` for multi-game compatibility, while
  `VidyaEnv` exposes `info["action_mask"]`, masks `sample_action()` and OS input injection to
  allowed controls (so `esc`/`tab` cannot accidentally pause the game), and `vidyagym qualify`'s
  `action_effect` verifies every control listed in `input.active_controls`. When available controls
  change dynamically during an episode (menus, inventory, cutscenes), implement optional
  `task.action_mask(observation)` returning the currently allowed control names or per-key `0/1`
  masks. (If a real-time game needs bridge-side input for lockstep/headless stepping, keep
  `STANDARD_ACTION_SPACE` and set `input.mode: bridge` so the action space stays uniform.)

- **Custom opt-in — pointer, card, strategy, or turn-based UI games (e.g. Slay the Spire, Balatro):**
  Pass an explicit `action_space` and `noop_action` (and any custom observation keys like `Text`
  logs or structured hand/card state) and set `input.mode: bridge` in `vidyagym.yaml`. Each action
  must be one player decision going through the game's own input or command path, listed by
  `task.legal_actions(observation)` (`{id: (action, description)}`), which `vidyagym play` and
  qualify's random play sample from.

- **Discretization & strictness:** `make()` wraps scalar `Box` axes with `DiscreteActions` (11
  mu-law bins by default, `0` centered; configurable under `actions:` in `vidyagym.yaml` or
  `make(actions=...)`). `DiscreteActions` strictly enforces integer bin indices (use `env.encode`
  in policies).

- **Host input & `make_policy` quick reference (no need to inspect VidyaGym internals):**
  - Sign convention: `+yaw` moves the mouse **right** (`+dx`), `+pitch` moves the mouse **down**
    (`+dy`); set `invert_yaw: true` or `invert_pitch: true` under `input:` in `vidyagym.yaml` to
    flip either axis. `mouse_counts_per_deg` (default `15.0`) scales degrees to relative OS mouse
    counts.
  - `focus_on_reset: true` (default) activates/focuses the game window on `reset()`;
    `center_cursor: true` (default) warps the cursor to window center on `reset()` before relative
    mouse deltas begin. Set either to `false` under `input:` only if a specific game misbehaves.
  - Writing `policies/baseline.py` for `vidyagym play --policy policies/baseline.py:make_policy`:
    ```python
    from vidyagym import STANDARD_NOOP_ACTION

    def make_policy(env):
        def policy(obs):
            # Build continuous values (e.g. yaw/pitch in degrees), then encode to discrete bins:
            return env.encode({**STANDARD_NOOP_ACTION, "mouse_left": 1, "yaw": 5.0, "pitch": 0.0})
        return policy
    ```

- **Never** expose actions that aim, path-find, pick targets automatically, or chain several
  decisions: qualification cannot catch them, because rewards, wins and timing all look fine while
  the action space does the work.

## Check

```bash
vidyagym install vidyagym-<id> --json          # editable install; re-run after manifest changes
vidyagym adapters list                          # shows <id> with its tasks
vidyagym bridge check <id>                      # validates replies against your spaces
vidyagym bridge send <id> '{"cmd": "observe"}' --frame /tmp/f.png   # one raw command and its frame
vidyagym run <id>/<task> --max-steps 50
```

Importing the plugin must not launch anything or touch the network.
