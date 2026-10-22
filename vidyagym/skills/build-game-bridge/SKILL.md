---
name: vidyagym-build-game-bridge
description: Build the game-side bridge (mod, plugin, script, or helper) that speaks the VidyaGym bridge protocol. Use after choosing a route, to implement hello/reset/step/close with pixels and state.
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
- `hello`: protocol version and honest `capabilities`.
- `reset`: build the start state from `options`, bump `epoch`, zero the step counter, return
  `state`, `tick`, a `fingerprint` of task-relevant state (including the built layout),
  `info.built` echoing the options as applied, and a frame at `options.frame` size.
- `step`: apply the action before advancing, advance `ticks`, return echoed `seq`, `start_tick`,
  `end_tick`, `state`, ordered `events`, and a frame rendered after the action.
- `close`: reply, then let the launcher stop the process.
- `snapshot` / `restore`: save the game state mid-episode and return to it. Required when the
  world is static during an episode or the task-relevant state is small (for a static course,
  the player's kinematics plus bridge counters); qualification searches with them. See
  `vidyagym-construct-and-verify-reset`. Skip only for large, opaque state, noted in `NOTES.md`.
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
    double x = options.get("start_x").getAsDouble();
    player.teleport(x, spawn.get(1).getAsDouble(), spawn.get(2).getAsDouble());
    frameSize = options.getAsJsonArray("frame");  // [height, width]

    JsonObject built = new JsonObject();
    built.add("course", course);
    built.addProperty("start_x", x);
    JsonObject info = new JsonObject();
    info.add("built", built);
    reply.add("info", info);
    reply.addProperty("fingerprint", sha256(course.toString() + playerState()));
    return reply;
}
```

## Pixels

Every reset and step reply carries a frame; an environment without frames is rejected. Send the
real rendered game view, never a placeholder or a drawing of `state`: `qualify` fails frames that
never change, or that stay the same while the state changes.

Read back the rendered frame (the engine's screenshot or framebuffer API), downscale on the game
side to `options.frame` from the last reset (the size in `plugin.py`, for example `[90, 160]`),
convert to RGB uint8 row-major,
top row first. Capture after the step's ticks have rendered so pixels and state describe the same
moment. If they cannot be synced, set `"pixels": "window"`. Look at what the agent will see
with `vidyagym frames <id>/<task> --out frames` (PNGs of reset and random steps); hide the HUD
unless the task needs it.

## Timing

Prefer exact stepping: pause the simulation, run exactly `ticks` updates per step, then pause
again (`clock: exact_tick`, `exact_action_ticks: true`). Step as fast as the game can simulate,
never paced to real time (in Minecraft, don't wait for the 20 TPS clock: run the ticks directly
or raise the tick rate). `vidyagym run` prints `steps/s`; aim for hundreds. Qualification's
search fits its budget to the measured rate, so a slow bridge means a weak search. If the game cannot be paused, let it run
and report measured ticks (`pause_poll` or `realtime`). Never fake tick numbers: VidyaEnv checks
them.

## Launch and build

- `build` runs where `vidyagym install` runs (in the sandbox that is the container). Pin
  toolchain versions in the bridge's build files.
- `launch` runs on the host in the package directory and must start the game with the bridge
  loaded, without manual clicks. It may run a script you write under the package (commit it).
  The process tree is killed on close.
- Size `ready_timeout_s` for a cold first start (dependency downloads can take many minutes).

## Iterate

```bash
vidyagym install vidyagym-<id> --json
vidyagym host launch <id>                  # returns an instance id
vidyagym host logs <instance> --lines 200  # loader errors, bridge "listening" line
vidyagym bridge check <id> --wait 600      # must end with BRIDGE OK
vidyagym host stop <instance>
```

Log a clear line when the bridge starts listening, and log every protocol error with its cause.
