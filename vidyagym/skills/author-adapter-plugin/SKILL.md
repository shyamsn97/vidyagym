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

The action space is a `Dict` of categorical choices. Declare the bridge's real values; `make()`
turns every scalar `Box` into a `Discrete` choice of values (11 per axis, mu-law spaced, one of
them exactly 0), configurable under `actions:` in `vidyagym.yaml` or `make(actions=...)`.

1. **Camera or movement games:** one `Discrete(2)` per key the task needs, held for the whole
   step, plus `yaw` and `pitch` as scalar `Box`es in degrees turned per step:

   ```python
   ACTION_SPACE = gym.spaces.Dict({
       "forward": gym.spaces.Discrete(2),
       "jump": gym.spaces.Discrete(2),
       "yaw": gym.spaces.Box(-10.0, 10.0, shape=(), dtype=np.float32),
       "pitch": gym.spaces.Box(-10.0, 10.0, shape=(), dtype=np.float32),
   })
   ```

   Choose which keys, not what they do. Never a vector `Box` (split it into scalar axes).
2. **Pointer or UI games** (cards, strategy, menus, inventories): named actions are allowed, since
   moving a cursor and clicking is very hard to learn. Each must be one thing a player does with
   one click or a short fixed click sequence, go through the game's own input or command path, and
   be listed by the task's `legal_actions(observation)` (`{id: (action, description)}`), which
   `vidyagym play --policy legal|jev` and qualify's random play sample from.
3. **Never** actions that aim, path-find, pick targets automatically, or chain several decisions:
   qualification cannot catch them, because rewards, wins and timing all look fine while the
   action space does the work.

## Check

```bash
vidyagym install vidyagym-<id> --json          # editable install; re-run after manifest changes
vidyagym adapters list                          # shows <id> with its tasks
vidyagym bridge check <id>                      # validates replies against your spaces
vidyagym bridge send <id> '{"cmd": "observe"}' --frame /tmp/f.png   # one raw command and its frame
vidyagym run <id>/<task> --max-steps 50
```

Importing the plugin must not launch anything or touch the network.
