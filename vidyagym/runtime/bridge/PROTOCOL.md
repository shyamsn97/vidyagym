# VidyaGym bridge protocol, version 3

A bridge is game-side code (a mod, plugin, emulator script, or small helper process) that lets
VidyaGym reset the game, apply actions, and read observations. Every game integration speaks this
same protocol, so VidyaGym's generic `BridgeAdapter` can drive any of them.

Print this document with `vidyagym bridge spec`. Test a running bridge with
`vidyagym bridge check <adapter-id>` (or `--port N --action '<json>'`). A complete reference
implementation in Python is `vidyagym/bridge/fake.py` (`python -m vidyagym.bridge.fake`).

## Transport

- TCP. The bridge listens; VidyaGym connects. Listen on `127.0.0.1` and the port from
  `vidyagym.yaml`. If the environment variable `VIDYAGYM_BRIDGE_PORT` is set when the game starts,
  use that port instead.
- Do **not** open or accept TCP connections (or gate `hello`/`reset`) until the game's main loop
  and world are actually ticking; opening the socket before map/scene load causes cold-boot
  `reset` timeouts.
- Each message is one UTF-8 JSON object followed by `\n`. One request, then one reply, in order.
  VidyaGym never pipelines requests.
- Bridges never send images. VidyaGym captures the game's window itself for the `pixels`
  observation, scaled to the manifest's `frame` size. A reply with a `pixels` key is rejected.
- Errors: reply `{"error": "message"}`. VidyaGym ends the episode as truncated and reports it.
- After a client disconnects, keep listening so a new client can connect.
- Answer quickly: `act` and `observe` sit inside VidyaGym's decision period (100 ms at the
  default 10 Hz). Never block a reply on the game's next frame; reply with what you have.

## Time

The game runs at its own speed by default and the bridge never pauses, slows, or advances it
unless explicitly told to. VidyaGym owns the decision clock: it sends `act` at the start of each
period and `observe` near its end. The bridge only applies inputs and reports what the game
shows, with how old it is.

**Configurable training speedup.** `reset` options may include `"speed"` (a positive float,
default `1.0`). When the engine exposes a speed lever (`host_timescale`, `Time.timeScale`,
`Engine.time_scale`, animation speed, tickrate), apply `options.get("speed", 1.0)` on every
`reset` and claim `"timescale": true` in `hello.capabilities`. VidyaGym injects `speed`
automatically from `make(..., speed=N)` / `vidyagym play --speed N` and, for `until: period`
games, scales its decision clock by the same factor, so training episodes run N× faster in
wall-clock time while decisions per game-second stay constant. Bridges without a speed lever
omit the claim; requesting `speed != 1.0` from them is an error.

- `act` changes the held input. Keep applying it (keys down, stick deflected) until the next
  `act` replaces it. Apply it on the game's next frame or update, not later.
- `observe` returns the newest complete state, and the `seq` of the newest action the game has
  applied when that state was read.
- Ages are in milliseconds measured by the bridge at reply time: `age_ms` on an event is how
  long ago it happened. VidyaGym turns them into its own times using the middle of the
  request's round trip, so the two clocks never need to agree.

Turn-based and animated games set `timing: {until: ready}` in `vidyagym.yaml`: one step is one
decision. VidyaGym sends `act`, waits at least one period, then polls `observe` until the reply has `"ready": true` and `seq` at least that action's, and
then reads the observation. Report `ready: true` only when the game accepts input again
(animations finished, nothing queued). `step_timeout_s` bounds the wait.

## Commands

### `hello`

```json
→ {"cmd": "hello", "protocol": 3}
← {"protocol": 3, "game": "minecraft", "game_version": "1.21.1", "bridge_version": "0.2.0",
   "capabilities": {"reset": "construct", "events_lossless": true, "deterministic": false,
                    "ready": false, "frame_times": true}}
```

`capabilities` are claims VidyaGym checks. Only claim what is true:

| Field | Values | Meaning |
|---|---|---|
| `reset` | free text, e.g. `construct`, `snapshot`, `reload_save` | how reset is done |
| `events_lossless` | bool | no event between two observes is ever dropped |
| `deterministic` | bool | same seed + same timed actions gives the same observations |
| `snapshot` | bool | the optional `snapshot` and `restore` commands are supported |
| `ready` | bool | `observe` replies carry `ready` |
| `frame_times` | bool | `observe` replies carry `frame_interval_ms` |
| `timescale` | bool | `reset` honors `options.speed` (training speedup; `1.0` default) |

### `reset`

```json
→ {"cmd": "reset", "seed": 42, "options": {
     "course": {"blocks": [[0, 64, 0, "stone"], ...], "spawn": [0.5, 65, 0.5]}, "start_x": 0.5}}
← {"epoch": 3, "tick": 0, "fingerprint": "a91f...", "state": {...},
   "info": {"built": {"course": {...}, "start_x": 0.5}}}
```

- `options` are the full spec of the start state, from the task's `reset_options()` plus
  `speed` injected by VidyaGym when `make(..., speed=N)` / `vidyagym play --speed N` is used.
  The task owns all task data (layout, spawn, goal, parameters); the bridge holds none and
  builds exactly what it is sent. Unknown options should produce an error, not be ignored
  silently. `speed` (default `1.0`) is the one framework-owned option: apply it through the
  engine's speed lever and claim `timescale` when the engine supports one.
- Release every held input. Reply only once the start state is genuinely playable (map loaded,
  player spawned, required entities/bots present, and ready for actions — never while still on a
  loading screen or with zero spawned entities).
- `info.built` (recommended) echoes the options the bridge applied, as it applied them.
  Qualification compares it to what the task sent.
- `epoch` increases by at least one on every reset.
- `fingerprint` is a short string (e.g. a hash) of the task-relevant start state, including the
  built layout. Two resets with the same seed and options must give the same fingerprint;
  different layouts must give different fingerprints.
- `state` is a JSON object matching the environment's `state` observation space.
- `tick` (optional) is the game's own frame or tick counter, if it has one. It is logged, never
  relied on.

### `act`

```json
→ {"cmd": "act", "seq": 17, "action": {"forward": 1, "jump": 0}}
← {"seq": 17}
```

- Hold `action` from the game's next frame until the next `act`. Reply at once; do not wait for
  the action to take effect.
- Echo `seq` exactly. `seq` starts at 0 after every reset and restore, and increases by one.

### `observe`

```json
→ {"cmd": "observe"}
← {"epoch": 3, "seq": 17, "tick": 1021, "state": {...},
   "events": [{"seq": 40, "kind": "landed", "age_ms": 31.5, "payload": {"block": "gold_block"}}],
   "frame_interval_ms": 16.7, "frames": 412, "ready": true, "info": {}}
```

- `seq` is the newest action the game had applied when this state was read (`null` before the
  first). VidyaGym checks that it is the action it sent last: an older one means the
  observation is stale. If an `act(seq)` is still pending on a brief engine frame hitch, wait
  briefly (up to `step_timeout_s`) for the game tick to apply it before replying so a single
  hitch does not trigger a spurious `ContractViolation`.
- `events` are facts that happened since the previous `observe` (or reset), never rewards; each
  is reported once. Each event has a `seq` that strictly increases across the episode
  (restarting after reset), a `kind`, `age_ms`, an optional `tick`, and an optional `payload`.
- `frame_interval_ms` (the game's recent time per frame) and `frames` (a running count of
  rendered frames) are optional; claim `frame_times` when `frame_interval_ms` is sent.
- `ready` (required with `until: ready`): the game accepts input now.

### `snapshot` and `restore` (optional)

```json
→ {"cmd": "snapshot"}
← {"id": "s7"}
→ {"cmd": "restore", "id": "s7"}
← {"epoch": 9, "tick": 412, "fingerprint": "c03e...", "state": {...}, "info": {}}
```

Claim `capabilities.snapshot` only if both work. `snapshot` saves the game state mid-episode (in
memory is fine) without changing it. `restore` returns to that state and replies like `reset`:
a new `epoch`, held inputs released, and `seq` and event `seq` restarting at 0. Unknown ids are an
error.

### `close`

```json
→ {"cmd": "close"}
← {"ok": true}
```

Release held inputs. The bridge may keep the game running for the next connection.

## Observations

The environment's observation space is a dict with two keys:

- `pixels` (required): `Box(0, 255, (H, W, 3), uint8)`. VidyaGym captures it from the game
  window after every reset, restore, and observe reply; the bridge sends nothing for it.
- `state`: a dict of named values sent as the reply's `state` object. Numbers and arrays become
  `Box` values, integers become `Discrete` values.

Any other key in the space (a `Text` of the game log, a list of the cards in hand) is read from
the reply key of the same name. These are the bridge's part of the observation: what the game
knows that the screen doesn't show plainly.

Spaces are declared in the package's `plugin.py`; the bridge must send values that fit them.
