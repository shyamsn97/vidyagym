---
name: vidyagym-build-game-bridge
description: Build the game-side bridge (mod, plugin, script, or helper) that speaks the VidyaGym bridge protocol. Use after choosing a route, to implement hello/reset/act/observe/close with pixels and state.
---

# Build a game-side bridge

The bridge is a thin TCP server inside (or beside) the game. It is not a Gym env and computes no
reward. The contract is `vidyagym bridge spec`: read all of it before writing code. A
reference implementation in Python is `vidyagym/bridge/fake.py` in the installed package.

## What it must do

- Listen on `127.0.0.1:<port>`; the port comes from the launch command (`{port}`) or a config
  file the launch writes. In the sandbox VidyaGym connects through `host.docker.internal`, which
  reaches host loopback; still bind loopback only.
- Speak newline-delimited JSON; after replies that carry pixels, send the raw frame bytes
  exactly as declared in the `pixels` header.
- `hello`: protocol 2 and honest `capabilities`.
- `reset`: release inputs, build the start state from `options`, bump `epoch`, restart action
  and event `seq` at 0, return `state`, a `fingerprint` of task-relevant state (including the
  built layout), `info.built` echoing the options as applied, and a frame at `options.frame`.
- `act`: store the action as the held input and reply `{"seq": n}` at once.
- `observe`: the newest state and frame you have, the `seq` of the newest action the game has
  applied, the events since the last observe with `age_ms`, and `frame_age_ms` /
  `frame_interval_ms` / `frames` if you can measure them (claim `frame_times`).
- `close`: release inputs and reply; the launcher stops the process.
- Never block the game's main thread on the socket: hand requests to the game thread and
  wait for its reply on the network thread.

## No task data in the bridge

The bridge is a generic builder and executor. Everything about the task (layout, spawn, goal,
sizes, which blocks) arrives in `reset` options from `tasks.py`; the bridge builds exactly that.
A number in bridge code that describes the task is a bug: move it into the task's spec.

```java
JsonObject reset(JsonObject options) {
    JsonObject course = options.getAsJsonObject("course");
    clearArena();
    for (JsonElement element : course.getAsJsonArray("blocks")) {
        JsonArray b = element.getAsJsonArray();
        world.setBlockState(new BlockPos(b.get(0).getAsInt(), b.get(1).getAsInt(), b.get(2).getAsInt()),
                            blockFromId(b.get(3).getAsString()));
    }
    JsonArray spawn = course.getAsJsonArray("spawn");
    player.teleport(spawn.get(0).getAsDouble(), spawn.get(1).getAsDouble(), spawn.get(2).getAsDouble());
    frameSize = options.getAsJsonArray("frame");  // [height, width]

    JsonObject built = new JsonObject();
    built.add("course", course);
    JsonObject info = new JsonObject();
    info.add("built", built);
    reply.add("info", info);
    reply.addProperty("fingerprint", sha256(course.toString() + playerState()));
    return reply;
}
```

## Pixels

Every reset and observe reply carries a frame (unless the request says `"pixels": false`); an environment without frames is rejected. Send the
real rendered game view, never a placeholder or a drawing of `state`: `qualify` fails frames that
never change, or that stay the same while the state changes.

Read back the rendered frame (the engine's screenshot or framebuffer API), downscale on the game
side to `options.frame` `[height, width]` from the last reset (set by `frame: WIDTHxHEIGHT` in
`vidyagym.yaml`; users change it with `make(..., frame="640x360")`, so never hard-code the size),
convert to RGB uint8 row-major,
top row first. Snapshot state and frame together on the game thread (at the end of a frame) so
they describe the same moment, and record when that frame was presented for `frame_age_ms`. If
they cannot be synced, set `"pixels": "window"`. Look at what the agent will see
with `vidyagym frames <id>/<task> --out frames` (PNGs of reset and random steps); hide the HUD
unless the task needs it.

## Timing: the game runs live

The game always runs in real time, at its own speed. VidyaGym owns the decision clock on the
host (`docs/REAL_TIME_STEPPING.md`); the bridge never controls time. Never pause, gate, slow or
hand-step the game: no tick mixins, no `/tick freeze`, no changed tick rate, no semaphores that
make the game thread wait for VidyaGym. The bridge's job is reset, applying actions, and
reporting the latest state.

- Apply an action as soon as it arrives and hold it until the next one (keys stay down, the
  camera keeps turning at the given rate). The game thread picks it up on its next tick; the
  network thread never waits for the game thread.
- Reply with the *newest* state and frame you already have. Never wait for a new frame: keep the
  latest one from a capture hook or thread, and copy it out on request.
- Report events (deaths, pickups, score changes) as they happen, in order, each with its age in
  milliseconds on your own clock at reply time. Never send absolute timestamps.
- A `reset` changes the world while the game keeps running, and replies once the start state is
  reached and stable.
- Include the game's own frame or tick counter as `tick` if you can read it; it is logged, not
  relied on.
- `frame_age_ms` must be honest: `qualify` measures input latency with the plugin's
  `probe_action` and fails `observe_is_latest` when observe replies are older than they say.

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
