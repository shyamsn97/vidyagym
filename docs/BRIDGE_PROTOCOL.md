# VidyaGym bridge protocol, version 2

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
- Each message is one UTF-8 JSON object followed by `\n`. One request, then one reply, in order.
  VidyaGym never pipelines requests.
- A reply may carry a raw frame: if the reply object has a `"pixels"` header, exactly
  `nbytes` raw bytes follow immediately after the reply's `\n`.

```json
{"pixels": {"shape": [128, 128, 3], "dtype": "uint8", "nbytes": 49152}}
```

  Pixels are row-major, top row first, RGB, `uint8`. Do not base64-encode frames.
- Errors: reply `{"error": "message"}`. VidyaGym ends the episode as truncated and reports it.
- After a client disconnects, keep listening so a new client can connect.
- Answer quickly: `act` and `observe` sit inside VidyaGym's decision period (100 ms at the
  default 10 Hz). Never block a reply on the game's next frame; reply with what you have.

## Time

The game runs at its own speed and the bridge never pauses, slows, or advances it. VidyaGym owns
the decision clock: it sends `act` at the start of each period and `observe` near its end. The
bridge only applies inputs and reports what the game shows, with how old it is.

- `act` changes the held input. Keep applying it (keys down, stick deflected) until the next
  `act` replaces it. Apply it on the game's next frame or update, not later.
- `observe` returns the newest complete state and frame, and the `seq` of the newest action the
  game has applied when that state was read.
- Ages are in milliseconds measured by the bridge at reply time: `frame_age_ms` is how long ago
  the frame was presented (reached the screen or capture), `age_ms` on an event is how long ago
  it happened. VidyaGym turns them
  into its own times using the middle of the request's round trip, so the two clocks never need
  to agree.

Turn-based and animated games set `timing: {until: ready}` in `vidyagym.yaml`: one step is one
decision. VidyaGym sends `act`, waits at least one period, then polls `observe` (with
`"pixels": false`) until the reply has `"ready": true` and `seq` at least that action's, and
then reads the observation. Report `ready: true` only when the game accepts input again
(animations finished, nothing queued). `step_timeout_s` bounds the wait.

## Commands

### `hello`

```json
→ {"cmd": "hello", "protocol": 2}
← {"protocol": 2, "game": "minecraft", "game_version": "1.21.1", "bridge_version": "0.2.0",
   "capabilities": {"reset": "construct", "events_lossless": true, "pixels": "synced",
                    "deterministic": false, "ready": false, "frame_times": true}}
```

`capabilities` are claims VidyaGym checks. Only claim what is true:

| Field | Values | Meaning |
|---|---|---|
| `reset` | free text, e.g. `construct`, `snapshot`, `reload_save` | how reset is done |
| `events_lossless` | bool | no event between two observes is ever dropped |
| `pixels` | `synced`, `window` | frames read from the game's renderer, or from a window capture |
| `deterministic` | bool | same seed + same timed actions gives the same observations |
| `snapshot` | bool | the optional `snapshot` and `restore` commands are supported |
| `ready` | bool | `observe` replies carry `ready` |
| `frame_times` | bool | `observe` replies carry `frame_age_ms` and `frame_interval_ms` |

### `reset`

```json
→ {"cmd": "reset", "seed": 42, "options": {"frame": [90, 160],
     "course": {"blocks": [[0, 64, 0, "stone"], ...], "spawn": [0.5, 65, 0.5]}, "start_x": 0.5}}
← {"epoch": 3, "tick": 0, "fingerprint": "a91f...", "state": {...},
   "info": {"built": {"course": {...}, "start_x": 0.5}}}
   + pixels header and frame bytes
```

- `options` are the full spec of the start state, from the task's `reset_options()`. The task
  owns all task data (layout, spawn, goal, parameters); the bridge holds none and builds exactly
  what it is sent. Unknown options should produce an error, not be ignored silently.
- `options.frame` is `[height, width]`, added by VidyaGym: the manifest's `frame` (or
  `make(..., frame="WxH")`), else the plugin's `pixels` shape. Scale the capture to it.
  Send frames at that size.
- Release every held input. Reply once the start state is built and shown.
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
   "frame_age_ms": 6.1, "frame_interval_ms": 16.7, "frames": 412, "ready": true, "info": {}}
   + pixels header and frame bytes
```

- `seq` is the newest action the game had applied when this state was read (`null` before the
  first). VidyaGym checks that it is the action it sent last: an older one means the
  observation is stale.
- `events` are facts that happened since the previous `observe` (or reset), never rewards; each
  is reported once. Each event has a `seq` that strictly increases across the episode
  (restarting after reset), a `kind`, `age_ms`, an optional `tick`, and an optional `payload`.
- `frame_age_ms`, `frame_interval_ms` (the game's recent time per frame) and `frames` (a running
  count of rendered frames) are optional; claim `frame_times` when the first two are sent.
- `ready` (required with `until: ready`): the game accepts input now.
- `"pixels": false` in the request asks for a reply without the frame (VidyaGym's ready polls).
  Report events in it as usual.

### `snapshot` and `restore` (optional)

```json
→ {"cmd": "snapshot"}
← {"id": "s7"}
→ {"cmd": "restore", "id": "s7"}
← {"epoch": 9, "tick": 412, "fingerprint": "c03e...", "state": {...}, "info": {}}
   + pixels header and frame bytes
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

- `pixels` (required): `Box(0, 255, (H, W, 3), uint8)`, sent as the binary frame with every
  reset, restore, and observe reply.
- `state`: a dict of named values sent as the reply's `state` object. Numbers and arrays become
  `Box` values, integers become `Discrete` values.

Spaces are declared in the package's `plugin.py`; the bridge must send values that fit them.
