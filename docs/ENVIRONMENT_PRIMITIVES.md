# Generated Environment Primitives

## Status

Implemented (core protocol version 3, bridge protocol version 2). This document describes what
VidyaGym's skills generate for a game and what the library provides around it. The output format
is one thing: a registered [Gymnasium](https://gymnasium.farama.org/api/env/) environment that
`vidyagym.make("<game>/<task>")` returns. Other training frameworks are out of scope for now.

## The three interfaces

Everything game-specific fits behind three small Python interfaces
(`vidyagym/runtime/contracts.py`):

```python
class GameAdapter(Protocol):          # talks to one running game
    observation_space: gym.Space
    action_space: gym.Space
    def reset(self, seed=None, options=None) -> ResetResult: ...
    def act(self, action) -> int: ...       # apply now, hold; returns the action's seq
    def observe(self, *, ready_after=None, pixels=True) -> Observed: ...  # newest, never waits
    def close(self) -> None: ...

class Task(Protocol):                 # start conditions, reward, termination
    id: str
    max_steps: int | None
    def reset_options(self, seed) -> dict: ...
    def begin(self, initial: ResetResult) -> None: ...
    def describe(self, state) -> str: ...      # the "text" observation
    def evaluate(self, transition: Transition) -> TaskResult: ...

class AdapterPlugin(Protocol):        # registers both with VidyaGym
    descriptor: AdapterDescriptor
    def create_adapter(self, config: AdapterConfig) -> GameAdapter: ...
    def create_task(self, task_id: str, **kwargs) -> Task: ...
```

Every observation has a `pixels` frame from the adapter and a `text` string from
`Task.describe(state)`; the action space is whatever the adapter declares.

VidyaGym owns the `gymnasium.Env` (`VidyaEnv`). It composes an adapter and a task, runs the
decision clock while the game runs live, validates every observation, and returns the standard
five-tuple. Timing is configured per call with `make(..., timing={"step_hz": 20})`, a profile
name, or a `Timing`. Generated packages never write their own Gym wrapper, and for bridge games
they never write a `GameAdapter` either: the generic `BridgeAdapter` is the adapter, and
`plugin_from_manifest` is the composition root.

```mermaid
flowchart LR
    subgraph Host["User's machine"]
        Game["Game process<br/>+ bridge (mod/plugin/script)"]
    end
    subgraph Package["Generated package vidyagym-&lt;id&gt;"]
        Manifest["vidyagym.yaml"]
        Spaces["plugin.py<br/>spaces"]
        Tasks["tasks.py<br/>Task classes"]
        BridgeSrc["bridge/<br/>source"]
    end
    subgraph Core["VidyaGym core"]
        Make["vidyagym.make()"]
        Env["VidyaEnv<br/>validation + five-tuple"]
        BA["BridgeAdapter"]
        Launch["launcher<br/>native / Proton"]
    end
    User["Trainer / user code"]

    User --> Make --> Env
    Env --> BA
    Env --> Tasks
    BA -- "JSON lines over TCP" --> Game
    BA -- "window capture" --> Game
    BA --> Launch -- "runs manifest launch" --> Game
    Manifest --> BA
    Spaces --> BA
    BridgeSrc -. "built + installed into" .-> Game
```

## Observations and actions

The standard observation is a dict:

```python
{"pixels": np.uint8 array (H, W, 3), "state": {"x": ..., "on_ground": ..., ...}}
```

`pixels` is an RGB frame VidyaGym captures from the game window on the host. `state` holds named
game values whose spaces the package declares, and `text` comes from `Task.describe(state)` (plus
any optional extra custom observation keys for games like card/strategy titles).

By default (`plugin_from_manifest` without a custom `action_space`), every environment exposes
VidyaGym's canonical **`STANDARD_ACTION_SPACE`** — physical keyboard keys (`w`, `a`, `s`, `d`,
`space`, `shift`, `ctrl`, `alt`, `tab`, `esc`, `enter`, `e`, `q`, `r`, `f`, `g`, `c`, `x`, `z`,
`v`, `b`, `1`–`5`, arrows), mouse buttons (`mouse_left`, `mouse_right`, `mouse_middle`), and
relative camera axes (`yaw`, `pitch` in degrees/step, auto-discretized by `DiscreteActions`) —
driven on the host by VidyaGym's built-in OS input driver (`input.mode: host`). Per-game active
controls are declared in `input.active_controls` so qualification verifies them while every game
keeps the same multi-game policy interface. Turn-based, card, strategy, or lockstep environments
can opt into a custom `action_space` + `input.mode: bridge` (with optional `legal_actions`).

## The bridge protocol

Every game-side bridge speaks the same protocol, specified in
[`vidyagym/runtime/bridge/PROTOCOL.md`](../vidyagym/runtime/bridge/PROTOCOL.md) (`vidyagym bridge spec`):
newline-delimited JSON over TCP on loopback, with commands `hello`, `reset`, `act`, `observe`,
`close` (and optionally `snapshot`/`restore`). Frames never cross it: VidyaGym captures the game
window after each reply.

```mermaid
sequenceDiagram
    participant E as VidyaEnv
    participant A as BridgeAdapter
    participant B as Bridge (in game)
    E->>A: reset(seed, task.reset_options(seed))
    A->>B: {"cmd":"hello","protocol":3}
    B-->>A: capabilities
    A->>B: {"cmd":"reset","seed":0,"options":{...}}
    B-->>A: epoch, fingerprint, state
    loop every period (1 / step_hz), the game running throughout
        E->>A: act(action)
        A->>B: {"cmd":"act","seq":n,"action":{...}}
        B-->>A: {"seq": n}
        Note over E: agent thinks; game keeps running
        E->>A: observe() at t_capture
        A->>B: {"cmd":"observe"}
        B-->>A: epoch, seq, state, events with age_ms
        A->>A: capture the game window
        A-->>E: Observed
        E->>E: validate, task.evaluate → reward, terminated; timing limits
    end
    E->>A: close()
    A->>B: {"cmd":"close"}
```

`hello` reports capabilities (pixel sync, frame times, ready, determinism, ...). They are
claims that VidyaEnv and qualification check: a stale `seq` or an event out of order is a
`ContractViolation`, and determinism checks run only when determinism is claimed.

`vidyagym/bridge/fake.py` is a complete reference bridge in Python (a 1-D jump course) used by the
tests and runnable with `vidyagym bridge fake`.

## Launching games on any OS

The manifest says what the game binary is (`platform: windows | macos | linux | any`). VidyaGym
picks the launcher from that and the host OS; nothing about a particular game is hardcoded.

| Game platform | macOS host | Linux host | Windows host |
|---|---|---|---|
| `any` (JVM, cross-platform) | native | native | native |
| `macos` | native | unsupported | unsupported |
| `linux` | unsupported | native | unsupported |
| `windows` | unsupported | Proton (umu-launcher) | native |

`vidyagym platform` shows which launchers are available. The game is
started with the manifest's `launch` command in the package directory (placeholders `{port}`,
`{game_dir}`, `{python}`), in its own process group, logged to `~/.vidyagym/logs/`, and killed on
`env.close()`.

## The generated package

```text
vidyagym-<id>/
├── vidyagym.yaml              manifest (schema: `vidyagym schema`)
├── pyproject.toml             vidyagym-<id>, entry point under vidyagym.adapters
├── README.md                  generated by `vidyagym docs`
├── INSTALLATION.md            generated: numbered steps an agent can follow, error-code fixes
├── AGENTS.md                  generated: how to change the package
├── src/vidyagym_<id>/
│   ├── plugin.py              observation/action spaces + SimplePlugin.from_manifest
│   └── tasks.py               one class per task
├── bridge/                    game-side source + PROTOCOL.md
├── tests/
│   ├── test_tasks.py          offline: replay evidence/traces through tasks
│   └── test_live.py           live: rollout + qualify against the real game (-m live)
├── evidence/
│   ├── qualification/<task>.json  written by `vidyagym qualify --output`, one per task
│   ├── runs/*.json            agent runs written by `vidyagym session`
│   └── traces/*.jsonl         written by `vidyagym record`
└── .vidyagym/                 build notes (never packaged)
```

The manifest is flat and every field is read by a command:

| Field | Read by |
|---|---|
| `id`, `display_name`, `tasks` | plugin descriptor, docs, `package check` |
| `platform` | launcher selection, install, docs |
| `requires` | `install`, `doctor`, INSTALLATION.md prerequisites |
| `game_dir` | `install`, `{game_dir}`, `host game-dirs` |
| `build` | `install` |
| `install` (`from`, `to`) | `install` / `uninstall` (receipt-tracked copy into the game) |
| `launch`, `port`, `ready_timeout_s` | `BridgeAdapter`, host service, `install --verify` |
| `notes`, `troubleshooting` | README.md, INSTALLATION.md |

`vidyagym install <dir>` checks requirements and the launcher, pip-installs the package in
editable mode, runs `build`, copies the artifact into the game (backing up anything it would
overwrite), and writes a receipt to `~/.vidyagym/installs/<id>.json`. `vidyagym uninstall <id>`
removes exactly what the receipt lists. Failures carry stable codes (`E_GAME_NOT_FOUND`,
`E_BRIDGE_NO_HELLO`, ...) that match INSTALLATION.md's troubleshooting sections.

`vidyagym package check <dir>` is the definition of a finished package: valid manifest and
layout, plugin tasks matching the manifest, no game files, secrets, or personal absolute paths,
docs equal to what `vidyagym docs` would render, and a passing qualification report.

## Building in a sandbox, with any agent

VidyaGym does not run or depend on a particular coding agent. `vidyagym sandbox shell --workspace DIR`
opens a Docker builder container (JDK, Gradle, Node, Python, uv, Claude Code preinstalled) with only
`DIR` mounted, and you run whichever agent you like inside it:

```bash
vidyagym sandbox shell --workspace DIR                                   # interactive bash
vidyagym sandbox shell --workspace DIR --install "npm i -g @openai/codex" # extra agent, built once
vidyagym sandbox shell --workspace DIR --env OPENAI_API_KEY \
    -c 'codex exec --full-auto "Make a parkour environment. Follow AGENTS.md."'  # headless
```

Before starting, VidyaGym prepares the workspace so any agent finds its instructions:

- the skills as plain markdown in `.agents/skills/` (and `.claude/skills/` for Claude Code);
- a briefing (what runs where, the `vidyagym host` and `vidyagym platform` commands, and the skill
  list) in a marked section of `DIR/AGENTS.md`, keeping anything else in that file;
- `CLAUDE.md` containing `@AGENTS.md`, only if it does not exist.

`/home/builder` is the named volume `vidyagym-home`, so agent logins, config, and build caches
survive between sessions; log in once inside the sandbox. Tools are installed outside it so image
updates still apply. `--install CMD` builds a derived image `vidyagym/builder:<version>-<hash>`
once and reuses it. `--env NAME` forwards a host variable by name; nothing is forwarded by default.

Games cannot run in the container, so VidyaGym starts a host service next to it that launches,
stops, tails logs, lists game files, detects the game's platform, and installs mods, but only for
packages declared by a `vidyagym.yaml` inside the workspace.

The sandbox is hands-off by default: the briefing tells the agent to make every choice itself and
never stop to ask. `--interactive` sets `VIDYAGYM_INTERACTIVE=1` and switches the briefing so the
agent asks for a go-ahead before choosing the route, changing game files, and designing the task.

Every launch leaves the user's game as it was (`vidyagym/launch/guard.py`). Before starting, it
records the game directory, the game's Steam `userdata/<user>/<app>` folders, and any manifest
`settings_dirs`, and backs up their small files. After the game stops, it restores changed and
deleted files and removes new ones, except paths listed in `game_writes`. A backup left behind by
a crash is applied before the next launch. `qualify` fails `game_untouched` on any change it
couldn't undo.

```mermaid
flowchart LR
    subgraph Container["Builder container (Linux)"]
        Agent["Any coding agent"]
        CLI["vidyagym CLI"]
    end
    subgraph Host["Host (macOS / Linux / Windows)"]
        Service["vidyagym host service<br/>127.0.0.1, bearer token"]
        Game["Game + bridge"]
        WS["workspace DIR<br/>AGENTS.md, .agents/skills"]
    end
    Agent --> CLI
    CLI -- "launch / stop / logs / ls / detect / install-mod" --> Service
    Service -- "manifest launch command" --> Game
    CLI -- "bridge TCP via host.docker.internal" --> Game
    Container -. "bind mount /workspace" .- WS
```

Host launches are approved automatically (`--approve auto`, the default). Launch commands are
written by the agent and run as you, on your machine, in the package directory, and every launch
is logged to `DIR/.vidyagym/host.log`. `--approve prompt` asks in the terminal before each new
launch command; it works only with `-c`, because an interactive session owns the terminal.
Headless output is saved to `DIR/.vidyagym/runs/`. When the agent exits, the sandbox runs
`vidyagym package check` on every package in the workspace, prints `OK` or the failing checks for
each, and exits non-zero if any package isn't done.

Without a sandbox, `vidyagym skills install` puts the same skills into a project and any agent can
work there directly; games then launch locally.

## Detecting platforms

`vidyagym platform` reports the host OS, architecture, OS version, and available launchers. Inside
the sandbox it asks the host service, so it reports the real host rather than the container.
`vidyagym platform --game <id>` scans the package's `game_dir` on the host (`--path` scans a local
path) and classifies executables by their headers: PE (Windows), Mach-O executables including
universal binaries (macOS), ELF (Linux), and `.jar` files (cross-platform). Libraries are ignored,
evidence is weighted by size, and anything under a `launcher` path counts for a tenth, so a store
launcher does not outvote the game. It returns the chosen platform, a confidence, every candidate,
the evidence files, and engine hints (Unity, Unreal, Godot). `vidyagym new --game-dir` uses it to
fill in `platform`.

## Qualification

`vidyagym qualify <id>/<task>` runs checks in stages, each only if the earlier ones passed:

1. **Protocol:** reset.
2. **API:** Gymnasium structure, reset fingerprint, deterministic trace and reset observation
   (only when `deterministic` is claimed; clock fields are left out), and idempotent close.
   `spec_drives_world` checks that different task specs build different worlds.
3. **Observations:** frames change, frames follow the state, and the task's `describe` text
   follows the state.
4. **Rollouts:** reward accounting.
5. **Timing:** the schedule holds, the frame rate and frame age fit `step_hz`, input latency
   (with a `probe_action`), observe freshness, and fps-dependent physics; the measured
   `timing_profile` goes into `EVIDENCE.md`.
6. **Task validity:** doing nothing earns nothing (`noop_action`), random play sees a dense,
   varying reward without winning too often, and recorded agent runs from `vidyagym session`
   (each one's trace verified offline with `vidyagym trace verify`) show the task can be won, with every win
   out-earning every episode that didn't. See [TASK_VALIDATION.md](TASK_VALIDATION.md) for the
   reasoning and the related work.

The dummy adapter's seeded faults (stale observation, off-by-one action, reset leak, duplicate
event, stale seq, slow observe, crash, blank or stale frames) each fail it, and `tests/test_validity.py` has one broken task per validity
check. `vidyagym bridge check` runs faster protocol-only checks against an already running bridge.
