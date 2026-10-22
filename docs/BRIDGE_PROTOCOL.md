# VidyaGym bridge protocol, version 1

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

## Time

Between `step` requests the game must not advance. The game is paused (or its tick loop
blocked) while waiting for the next request. A `step` advances exactly `ticks` game ticks and
then replies with the state at the end of those ticks. If the game cannot pause, set
`capabilities.clock` to `"realtime"` and report honest tick numbers anyway.

## Commands

### `hello`

```json
→ {"cmd": "hello", "protocol": 1}
← {"protocol": 1, "game": "minecraft", "game_version": "1.21.1", "bridge_version": "0.1.0",
   "capabilities": {"clock": "exact_tick", "exact_action_ticks": true, "reset": "construct",
                    "events_lossless": true, "pixels": "synced", "deterministic": false}}
```

`capabilities` are claims VidyaGym checks. Only claim what is true:

| Field | Values | Meaning |
|---|---|---|
| `clock` | `exact_tick`, `pause_poll`, `realtime` | how well the game is paused between steps |
| `exact_action_ticks` | bool | every step advances exactly the requested ticks |
| `reset` | free text, e.g. `construct`, `snapshot`, `reload_save` | how reset is done |
| `events_lossless` | bool | no event between two steps is ever dropped |
| `pixels` | `synced`, `window` | frames captured at the step's final tick, or from a window capture |
| `deterministic` | bool | same seed + same actions gives bit-identical observations |
| `snapshot` | bool | the optional `snapshot` and `restore` commands are supported |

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
- `options.frame` is `[height, width]` from the plugin's `pixels` space, added by VidyaGym.
  Send frames at that size.
- `info.built` (recommended) echoes the options the bridge applied, as it applied them.
  Qualification compares it to what the task sent.
- `epoch` increases by at least one on every reset.
- `fingerprint` is a short string (e.g. a hash) of the task-relevant start state, including the
  built layout. Two resets with the same seed and options must give the same fingerprint;
  different layouts must give different fingerprints.
- `state` is a JSON object matching the environment's `state` observation space.

### `step`

```json
→ {"cmd": "step", "seq": 17, "action": {"forward": 1, "jump": 0}, "ticks": 1}
← {"seq": 17, "epoch": 3, "start_tick": 16, "end_tick": 17, "state": {...},
   "events": [{"seq": 40, "tick": 17, "kind": "landed", "payload": {"block": "gold_block"}}],
   "info": {}}
   + pixels header and frame bytes
```

- Echo `seq` exactly. VidyaGym rejects replies with the wrong `seq` as stale.
- `seq` restarts at 0 after every reset.
- `start_tick` equals the previous reply's tick; `end_tick` is greater than `start_tick`.
- `events` are facts that happened during this step, never rewards. Each event has a `seq` that
  strictly increases across the episode (restarting after reset), a `tick` in
  `(start_tick, end_tick]`, a `kind`, and an optional `payload` object.
- Apply the action for the whole step, then release any held inputs if the action says so.

### `snapshot` and `restore` (optional)

```json
→ {"cmd": "snapshot"}
← {"id": "s7"}
→ {"cmd": "restore", "id": "s7"}
← {"epoch": 9, "tick": 412, "fingerprint": "c03e...", "state": {...}, "info": {}}
   + pixels header and frame bytes
```

Claim `capabilities.snapshot` only if both work. `snapshot` saves the exact game state mid-episode
(in memory is fine) without changing it. `restore` returns to that state and replies like `reset`:
a new `epoch`, `tick` as it was when saved, and `seq` and event `seq` restarting at 0. Qualification
uses them to search for a way through the task, which is much stronger evidence than random play.
Unknown ids are an error.

### `close`

```json
→ {"cmd": "close"}
← {"ok": true}
```

Release held inputs. The bridge may keep the game running for the next connection.

## Observations

The environment's observation space is a dict with two keys:

- `pixels` (required): `Box(0, 255, (H, W, 3), uint8)`, sent as the binary frame with every
  reset, restore, and step reply.
- `state`: a dict of named values sent as the reply's `state` object. Numbers and arrays become
  `Box` values, integers become `Discrete` values.

Spaces are declared in the package's `plugin.py`; the bridge must send values that fit them.
