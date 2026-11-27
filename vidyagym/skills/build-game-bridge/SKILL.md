---
name: vidyagym-build-game-bridge
description: Build the game-side bridge (mod, plugin, script, or helper) that speaks the VidyaGym bridge protocol. Use after choosing a route, to implement hello/reset/act/observe/close with state and events (VidyaGym captures the frames).
---

# Build a game-side bridge

The bridge is a thin TCP server inside (or beside) the game. It is not a Gym env and computes no
reward. The contract is `vidyagym bridge spec`: read all of it before writing code. A
reference implementation in Python is `vidyagym/bridge/fake.py` in the installed package.

## What it must do

- Listen on `127.0.0.1:<port>`; the port comes from the launch command (`{port}`) or a config
  file the launch writes. In the sandbox VidyaGym connects through `host.docker.internal`, which
  reaches host loopback; still bind loopback only.
- Speak newline-delimited JSON, one reply per request.
- `hello`: protocol 3 and honest `capabilities`.
- `reset`: release inputs, build the start state from `options`, bump `epoch`, restart action
  and event `seq` at 0, return `state`, a `fingerprint` of task-relevant state (including the
  built layout), and `info.built` echoing the options as applied.
- `act`: store the action as the held input and reply `{"seq": n}` at once.
- `observe`: the newest state you have, the `seq` of the newest action the game has applied,
  the events since the last observe with `age_ms`, and `frame_interval_ms` / `frames` if you
  can measure them (claim `frame_times`).
- `close`: release inputs and reply; the launcher stops the process.
- Never block the game's main thread on the socket: hand requests to the game thread and
  wait for its reply on the network thread.

## No frames in the bridge

Never capture, read back, encode or send frames. VidyaGym screenshots the game window on the
host for the `pixels` observation and scales it to `frame:` in `vidyagym.yaml`, so the bridge has
no frame code at all. The bridge's part of the observation is what the screen doesn't give
plainly: `state` (named values), and any extra keys the plugin declares, such as a `Text` of the
combat log or the cards in hand, sent under the same name in the reply. Hide the HUD only if the
task needs it gone; look at what the agent sees with `vidyagym frames <id>/<task> --out frames`
or `vidyagym bridge send <id> --frame /tmp/f.png`.

## The functions to write

Whatever the language, a bridge is these functions plus the socket loop that calls them. Write
them as separate functions with these names, so the next agent finds them:

| Function | Runs on | Does |
|---|---|---|
| `serve(port)` | network thread | accept one client at a time, read a line, dispatch, write the reply |
| `dispatch(request)` | network thread | route `cmd` to the functions below; unknown `cmd` is an error reply |
| `on_game_thread(job)` | network thread | queue `job` for the game's update loop and wait for its result |
| `hello()` | any | protocol, game, versions, capabilities |
| `reset(seed, options)` | game thread | release inputs, build the world from `options`, wait until it is stable, return `started()` |
| `started()` | game thread | bump `epoch`, zero `seq` and events, return epoch, tick, fingerprint, state, `info.built` |
| `act(seq, action)` | network thread | store `(seq, action)` as pending; reply `{"seq": seq}` |
| `apply_pending()` | game thread, every update | move the pending action to held and record `applied = seq` |
| `hold()` | game thread, every update | press the held keys, turn the camera at the held rate |
| `observe()` | network thread | copy the latest snapshot: epoch, applied seq, tick, state, drained events with ages, ready |
| `snapshot_state()` | game thread, every update | read `state` (and extra observation keys) from the game into the latest snapshot |
| `event(kind, payload)` | game thread | append `{seq, kind, tick, payload, at}`; `observe` turns `at` into `age_ms` |
| `ready()` | game thread | (with `until: ready`) true only when the game accepts input again |
| `fingerprint()` | game thread | a hash of the task-relevant start state, including the built layout |

`reset` holds no task data: everything about the task (layout, spawn, goal, sizes, which blocks)
arrives in `options` from `tasks.py`, and the bridge builds exactly that. A number in bridge code
that describes the task is a bug: move it into the task's spec. Read `vidyagym bridge spec` for
each reply's fields; `vidyagym/bridge/fake.py` is a working example in Python.

## Timing: the game runs live

The game always runs in real time, at its own speed. VidyaGym owns the decision clock on the
host (`docs/REAL_TIME_STEPPING.md`); the bridge never controls time. Never pause, gate, slow or
hand-step the game: no tick mixins, no `/tick freeze`, no changed tick rate, no semaphores that
make the game thread wait for VidyaGym. The bridge's job is reset, applying actions, and
reporting the latest state.

- Apply an action as soon as it arrives and hold it until the next one (keys stay down, the
  camera keeps turning at the given rate). The game thread picks it up on its next tick; the
  network thread never waits for the game thread.
- Reply with the *newest* state you already have. Never wait for the next update: keep the
  latest snapshot from the game thread, and copy it out on request.
- Report events (deaths, pickups, score changes) as they happen, in order, each with its age in
  milliseconds on your own clock at reply time. Never send absolute timestamps.
- A `reset` changes the world while the game keeps running, and replies once the start state is
  reached and stable.
- Include the game's own frame or tick counter as `tick` if you can read it; it is logged, not
  relied on.

Turn-based or animated games (card games, menus, anything that plays an animation after a move):
set `timing: {until: ready}` in `vidyagym.yaml` and claim `ready`. Every observe reply then
carries `"ready"`: true only when the game accepts input again (animations done, action queue
empty). VidyaEnv acts, waits a period, then polls observe until `ready` and `seq` reach the
action, so one step is one decision. `bridge check` and VidyaEnv reject a reply without `ready`,
and `qualify` fails `decisions_matter` if most recorded steps are do-nothing waits.

## Launch and build

- `build` runs where `vidyagym install` runs (in the sandbox that is the container). Pin
  toolchain versions in the bridge's build files.
- `launch` runs on the host in the package directory and must start the game with the bridge
  loaded, without manual clicks. It may run a script you write under the package (commit it).
  The process tree is killed on close.
- Leave the user's game as you found it. Put settings in launch flags or unsaved console
  commands, never in the game's config files. Write logs and scratch files under the package's
  `.vidyagym/`, never into the install. Stop only the processes you started, by PID, never
  `pkill -f <game>`, which would kill a game the user is playing. VidyaGym restores the install
  and the game's settings after every run, and `qualify` fails `game_untouched` on any change
  it can't undo.
- Never start Steam, `wine`, or `wineserver` from a launch script, and never set `SteamAppId`
  yourself. Set `steam_app` and pick a launch method (`launch_via`, see `vidyagym host methods
  <id>`): the `*-steam` methods start the right Steam client (one per CrossOver bottle) and set
  the Steam environment, and VidyaGym keeps the bottle's wineserver outside the game's process
  tree. A launch script that starts its own Steam ends up running a second copy.
- Start and stop the game only through VidyaGym (`vidyagym host launch|stop`, `bridge check`,
  `run`, `qualify`), never by running the binary or killing it yourself.
- Run the game windowed, never fullscreen or minimized: VidyaGym captures its window for
  `pixels`.
- Size the game window with `{width}` and `{height}` in `launch` (for example
  `-windowed -w {width} -h {height}`), set from `window: 1280x720` in `vidyagym.yaml`, never with
  fixed numbers; users override it with `make(..., window="1920x1080")`.
- Size `ready_timeout_s` for a cold first start (dependency downloads can take many minutes).

## Iterate

```bash
vidyagym install vidyagym-<id> --json      # stops the running game: it has the old mod
vidyagym bridge check <id>                 # launches the game if needed; must end with BRIDGE OK
vidyagym host logs <instance> --lines 200  # more of the log, if the check's tail isn't enough
```

The game stays running between commands (`run`, `frames`, `session`, `qualify` all reuse it);
only reinstalling the mod restarts it. Reset rebuilds the world, so there is no reason to
restart the game between episodes.

Set the limits in `vidyagym.yaml` from what you measure: `ready_timeout_s` (cold boot to
listening), `reset_timeout_s` (longest reset), `step_timeout_s` (longest act or observe, or the
longest wait for `ready`; a slower step ends the episode as `step_timeout`). Then run
`vidyagym timing calibrate <id>/<task>`: it measures act/observe time, the frame rate and input
latency on this machine and says whether the declared `step_hz` fits. Keep them tight enough that a hung game fails in seconds, not
minutes.

Log a clear line when the bridge starts listening, and log every protocol error with its cause.
