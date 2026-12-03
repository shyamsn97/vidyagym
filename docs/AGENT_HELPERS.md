# Agent helpers

**Status:** implemented November 4, 2026, except the open question in section 6. See
[What shipped](#what-shipped) for where the implementation differs from the proposals below.

Changes to VidyaGym that would make agent-built environments faster and cheaper to build. They're
generic: none is about one game or engine. They come from a clean end-to-end run on November 3, 2026, in
which Claude Code built a Slay the Spire 2 environment (`sts2/combat`, configurable single battles) from
an empty workspace, given only:

> Make a Slay the Spire 2 learning environment with configurable single battles. At the end, verify the
> actual rollouts saved with timesteps (vidyagym trace verify) show the real-time stepping is working.

The run finished and qualified in 73 minutes, 228 turns and about $17. Its 202 tool calls went roughly:

| Activity | Tool calls | Output read |
|---|---|---|
| Searching the decompiled game | 53 | ~200 KB |
| Recording runs, sessions, qualify, trace verify | 42 | ~60 KB |
| Reading VidyaGym's own source | 36 | ~85 KB |
| Other shell work, writes, builds, installs | 71 | — |

Each item below was checked against what already exists, so nothing here duplicates it:

- VidyaGym's CLI, skills and code;
- the vendored universal-modder (`vidyagym skills path --vendor`): its skills, engine references,
  knowledge base and `um` tools;
- Gymnasium 1.3's wrappers.

[Not proposed](#not-proposed) lists what was considered and dropped, and why.

## What shipped

Every item below landed, with tests in `tests/test_agent_helpers.py`. Where the code differs from the
proposal:

- **Categorical actions (8)** are applied inside `VidyaEnv`, not by a wrapper `make()` returns. Code
  across VidyaGym and every package reads `env.unwrapped`, `wait()` and `noop_action`, which a wrapper
  would hide. `vidyagym/runtime/actions.py` has an `ActionMap` that `VidyaEnv` uses:
  - `env.action_space` is the discrete space;
  - each action is decoded right before `adapter.act`;
  - `noop_action`, the action buffer and traces all hold bin numbers;
  - `env.encode(bridge_action)` gives the nearest bins.

  The same module exports `DiscreteActions(gym.ActionWrapper)` for other Gymnasium environments. A vector
  `Box`, a bare `Box` and an unbounded `Box` are rejected, each with the fix in the message.
- **Restart marking (1).** The bridge adapter counts its connections, and each reset line records the
  count. `trace verify`'s `complete` check and `trace show` say when the bridge reconnected before an
  episode.
- **`play --policy` (6)** takes `random`, `legal`, `jev`, `module:factory` or `path/to/file.py:factory`,
  plus `--episodes` and `--max-steps`. The skills now say: win by hand first, then a policy may re-record.
- **Jev (7)** calls DecisionWorld's `client.choose(state=text, fields=...)` directly over the task's
  `legal_actions`. It rejects a choice that isn't a legal move and skips the call when only one move is
  legal. The default client needs DecisionWorld installed; if it isn't, the error gives the install
  command. `qualify`'s random play samples legal moves when the task lists them.
- **`trace render` (10)** needs no new libraries:
  - `.png` writes a contact sheet of sampled frames, which an agent can read as a single image;
  - `.apng` writes an animated PNG;
  - `.mp4` and `.gif` go through `ffmpeg` if it's on `PATH`.

  Frames are stored once per distinct frame, keyed by the hash the trace already keeps, in
  `<trace>.frames.npz`. `trace record --pixels` and every `session`/`play` recording write that file.
- **`trace show --stats`** reports, per value, the step count, mean and total reward, errors, late
  steps, episode ends, and p50/p99 milliseconds of `step_duration`, `time_step_duration` and `obs_age`.
- **Qualify verdict (10).** The saved report gets a top-level `ok`, the same key `--json` already prints,
  rather than `passed`.
- **`bridge send --watch`** labels a frame as unchanged only while the bridge's `frames` count keeps
  rising. A static scene is labeled the same way, so the label states what was observed and doesn't
  diagnose it.
- **Knowledge base (11).** The vendored CLI is reachable as `vidyagym um ...`. Notes written with
  `um kb new` go into the vendored `knowledge/` directory.

## Bugs

### 1. Traces drop the error message

When `act` or `observe` raises, `VidyaEnv._truncate_on_error` puts the exception text in `info["error"]`.
`TraceRecorder` lists `error` in `ENV_INFO`, the keys it strips from a step's `info`, and nothing else
writes it, so the trace shows `reason: adapter_error, info: {}`. The agent spent about 15 minutes grepping
game logs and re-running 90 episodes to find an exception the framework had already caught.

Fix, in the step line in `vidyagym/package/traces.py`:

```python
            "reason": info.get("terminal_reason") or info.get("truncation_reason"),
            "error": info.get("error"),
            "timing": info.get("timing"),
```

The same recording spanned two game processes: the game died and was relaunched mid-recording, which the
agent found only by matching log files. Recording which game process served each episode, from the
bridge's `hello` or the launch handle, would show a restart in the trace itself.

### 2. `trace verify` replay fails any trace with an error step

`TraceVerify.replay` compares `replay(task, lines, space)`, which replays every step, against
`self._steps(evaluated=True)`, which skips steps whose reason is `adapter_error` or `step_timeout`. A trace
with one error step therefore fails on count alone ("replay gave 1 results for 0 steps"), as two of the
STS2 recordings do. The other checks already skip error steps; `replay` should drop them from the replayed
results too.

### 3. Recording paths depend on the current directory

`qualify --runs`, `session start` and `play` all default to the relative path `evidence/runs`. Run from
the workspace instead of the package, `qualify` silently finds nothing and reports "no recorded agent
runs". Resolve the default against the package that defines the task, in `vidyagym/session.py`:

```python
def package_root(environment: str) -> Path:
    """The directory holding the environment's `vidyagym.yaml`."""

    path = Path(sys.modules[_task_module(environment)].__file__ or "").resolve()
    for parent in path.parents:
        if (parent / MANIFEST_NAME).exists():
            return parent
    return Path.cwd()
```

Then `runs: Path | None = None` with `runs or package_root(environment) / "evidence/runs"`, and the same
default for `session start` and `play`.

### 4. `install` places one file

`Manifest.install` is a single `InstallStep` (`from`, `to`). Mods that need more than one file (here a
manifest next to the DLL) have to write the rest from the launch script on every launch. Accept a list;
`uninstall` already removes exactly what `install` added.

```yaml
install:
  - {from: bridge/build/vidyagym.dll, to: mods/vidyagym/}
  - {from: bridge/vidyagym.json, to: mods/vidyagym/}
```

### 5. `vidyagym docs` writes control characters

Reported by the agent and reproduced: `docs` printed `str(Text(...))`, which includes the space's whole
character set, `\r` and other control characters among them; the agent reported that this made
`package check` fail on every run. `space_text` now names the character groups instead (letters,
digits, punctuation, ...).

## Helpers

### 6. `vidyagym play --policy`

`qualify`'s `agent_runs` check needs a recorded run that wins. Today that means `vidyagym session`, where
the agent picks every action (one model turn per step), or `vidyagym play`, a fixed action list that can't
react to the game. Recordings are tied to a hash of the package's Python (`session.code_version`), so each
edit to `tasks.py` invalidates earlier wins. The agent hand-played three full fights for this reason.

`Rollout.run` already takes a policy callable; only the CLI lacks one. Add `--policy module:factory` to
`play`, where `factory(env)` returns a function from an observation to an action. The run goes through the
same `Session`, so it's an ordinary recording that `trace verify` and `qualify` check as usual:

```python
    def run_policy(
        self,
        policy: Callable[[Any], Any],
        max_steps: int,
        echo: Callable[[str], None] = print,
    ) -> Path:
        """Step `policy(observation)` until the episode ends; returns the recording."""

        while not self.episode.done and self.episode.steps < max_steps:
            self._step(policy(self.rollout.observation), 1)
        echo(f"steps={self.episode.steps} return={self.episode.ret:.4g} "
             f"success={self.episode.success} reason={self.episode.reason}")
        return Path(self.handle({"cmd": "end"})["record"])
```

The policy can be a short heuristic the agent writes once, or Jev (section 7). Re-recording after a code
change then takes one command and no model turns.

**Open question.** Should a scripted or Jev win count as evidence the task can be won? It's a real, timed,
verified run in the real game, but not one the building agent played.

### 7. Jev policy and `legal_actions`

Jev is the fast model discussed in the archived
[real-time research](archive/REAL_TIME_RESEARCH.md).
VidyaGym's built-in factory is `vidyagym.gym.policies.jev:jev`. It uses DecisionWorld's
`JevActionClient` and the TypeSafe SDK:

```bash
pip install "vidyagym[jev]"
vidyagym play sts2/combat --policy jev --seed 3 --episodes 3 --max-steps 500
```

You can also pass any observation-only Python baseline policy factory (`def make_policy(env): return lambda obs: ...`) with zero extra dependencies:

```bash
vidyagym play sts2/combat --policy path/to/baseline.py:make_policy --episodes 3
```

It's cheaper because each hand-played step is a full Claude Code turn that re-reads the agent's whole
context (well over 100K tokens late in a build). A Jev decision is one small request with the observation
text and the move list. Turn-based games wait for the policy, so Jev's latency doesn't matter there; in a
real-time game each call has to fit inside one period, or steps are flagged late.

Jev chooses among named actions, and a `Dict` action space mostly holds illegal combinations at any
moment. A task used with `--policy jev` must implement:

```python
class Task(Protocol):
    def legal_actions(self, observation: Any) -> dict[str, tuple[Any, str]]:
        """Each legal action by id, with a one-line description, e.g.
        {"play-2-at-0": ({"kind": 1, "card": 2, "target": 0, "potion": 0},
                         "Play Bash (2 energy) at Leaf Slime (13/13 HP)")}."""
```

The built-in factory reads `observation["text"]`, calls `legal_actions`, and asks Jev to choose exactly
one listed move. A single move bypasses the model call. Missing or empty legal actions fail explicitly.

The current CLI configures the run, but not Jev itself:

```text
--seed          episode seed
--episodes      number of attempts
--max-steps     per-episode limit
--record        explicit recording path
--option        environment/task options
```

Programmatic callers can provide a DecisionWorld-compatible client and custom instructions:

```python
from vidyagym.gym.policies.jev import jev

policy = jev(
    env,
    client=my_client,
    instructions="Prioritize survival, then maximize damage to the boss.",
)
```

Until first-class JEV CLI flags are implemented, wrap it in a policy factory:

```python
# policies/boss.py
from vidyagym.gym.policies.jev import jev

def factory(env):
    return jev(
        env,
        instructions="Prioritize survival, then maximize damage to the boss.",
    )
```

```bash
vidyagym play sts2/combat --policy policies/boss.py:factory --seed 3
```

The desired first-class CLI surface is `--policy-instructions`, repeatable `--policy-option KEY=VALUE`,
and `--policy-config PATH`. Recordings and qualification evidence must include the resolved policy
configuration, backend/client identity, and instructions digest so policy changes cannot reuse stale
evidence.

`legal` is the random legal-action baseline. "Jev beats legal" is a cheap learnability check: if a fast
model reading the observation text cannot beat that baseline, the observation, action descriptions, or
reward likely omit important information.

### 8. Categorical actions by default

The `author-adapter-plugin` skill says "the action space is yours to design: any Gymnasium space", so
camera games get continuous actions: Minecraft's `yaw` and `pitch` are `Box(-10, 10)`, CS2's `look` is
`Box(-1, 1, (2,))`. Every action should be a `Dict` of `Discrete`, with keyboard keys plus yaw and pitch as
the default for camera games.

Plugins keep declaring the bridge's real space, `Box` for yaw and pitch in degrees per step. `make()` wraps
the environment in a `gym.ActionWrapper` that turns every scalar `Box` into a `Discrete` choice of values.
Bridges don't change.

Gymnasium 1.3's `DiscretizeAction` doesn't fit: it only takes a top-level `Box`, flattens it into one
`Discrete`, uses uniform bins, and with an even bin count has no bin at 0 (no turn).

Everything is configurable, with the same precedence as timing: defaults, then `actions:` in
`vidyagym.yaml`, then `make(actions=...)`.

```yaml
actions:
  discretize: true      # false: keep the continuous spaces
  bins: 11              # default for every continuous axis (VPT used 11 per camera axis)
  spacing: mu_law       # mu_law (fine near 0, coarse at the ends) or uniform
  mu: 5.0
  axes:                 # per-axis overrides
    yaw: {bins: 15}
    pitch: {bins: 7, low: -5, high: 5}
    zoom: {values: [-1, 0, 1]}
```

```python
env = vidyagym.make("minecraft/parkour", actions={"bins": 7, "axes": {"yaw": {"spacing": "uniform"}}})
env = vidyagym.make("minecraft/parkour", actions={"discretize": False})  # raw Box actions
```

```python
@dataclass(frozen=True)
class Axis:
    bins: int = 11
    spacing: Literal["mu_law", "uniform"] = "mu_law"
    mu: float = 5.0
    low: float | None = None
    high: float | None = None
    values: tuple[float, ...] | None = None

    def table(self, box: gym.spaces.Box) -> np.ndarray:
        """The values this axis's bins send; one is 0 whenever 0 is in range."""

        if self.values is not None:
            return np.asarray(self.values, dtype=np.float64)
        low = float(box.low) if self.low is None else self.low
        high = float(box.high) if self.high is None else self.high
        x = np.linspace(-1.0, 1.0, self.bins)
        if self.spacing == "mu_law":
            x = np.sign(x) * np.expm1(np.abs(x) * np.log1p(self.mu)) / self.mu
        values = (low + high) / 2 + x * (high - low) / 2
        if low < 0 < high:
            values[np.argmin(np.abs(values))] = 0.0
        return values


class DiscreteActions(gym.ActionWrapper):
    """Each scalar `Box` in a `Dict` action space becomes a `Discrete` choice of values."""

    def __init__(self, env: gym.Env, config: ActionConfig):
        super().__init__(env)
        inner = env.action_space
        self.tables = {
            key: config.axis(key).table(space)
            for key, space in inner.spaces.items()
            if isinstance(space, gym.spaces.Box)
        }
        for key in self.tables:
            if inner[key].shape != ():
                raise ValueError(f"action {key!r} is a {inner[key].shape} Box; split it into scalar axes")
        self.action_space = gym.spaces.Dict(
            {
                key: gym.spaces.Discrete(len(self.tables[key])) if key in self.tables else space
                for key, space in inner.spaces.items()
            }
        )
        noop = env.unwrapped.noop_action
        self.noop_action = None if noop is None else self.encode(noop)

    def action(self, action: dict[str, Any]) -> dict[str, Any]:
        return {
            key: self.env.action_space[key].dtype.type(self.tables[key][int(value)])
            if key in self.tables
            else value
            for key, value in action.items()
        }

    def encode(self, action: dict[str, Any]) -> dict[str, Any]:
        """The nearest bins to an inner action, such as the plugin's no-op."""

        return {
            key: int(np.argmin(np.abs(self.tables[key] - float(value))))
            if key in self.tables
            else value
            for key, value in action.items()
        }
```

`make()` applies it after building `VidyaEnv` when `discretize` is on and the action space has a `Box`.
Other changes it needs:

- Gymnasium 1.x wrappers don't forward attributes, so call sites that read `env.unwrapped.noop_action`
  (`package/traces.py`, `qualification/validity.py`, `session.py`) switch to
  `env.get_wrapper_attr("noop_action")`, and likewise for `env.wait()` and other `VidyaEnv` methods.
- The trace header records the resolved `actions:` config and each axis's values, so `trace verify` and
  replay rebuild the same wrapper. Recorded actions are bin numbers.
- The observation's action buffer is built inside `VidyaEnv`, so it holds decoded values, not bins.
- `make()`'s return type becomes `gym.Env`.

The template's `ACTION_SPACE` becomes keys plus look:

```python
# One entry per key the task needs, held for the whole step; yaw/pitch are degrees turned per step.
# `make()` discretizes yaw and pitch (vidyagym.yaml `actions:` sets the bins).
ACTION_SPACE = gym.spaces.Dict(
    {
        "forward": gym.spaces.Discrete(2),
        "jump": gym.spaces.Discrete(2),
        "yaw": gym.spaces.Box(-10.0, 10.0, shape=(), dtype=np.float32),
        "pitch": gym.spaces.Box(-10.0, 10.0, shape=(), dtype=np.float32),
    }
)
```

**Open choice.** Opposite keys (`forward` and `back`) could be one `Discrete(3)`, so a policy can't press
both; smaller and consistent, but less literally a keyboard.

### 9. Who designs the action space

The skill's "the action space is yours to design" becomes a rule:

1. **Camera or movement games:** the keys the task needs (`Discrete(2)` each) plus `yaw` and `pitch`,
   discretized by section 8. The agent picks which keys, not what they mean.
2. **Pointer or UI games** (cards, strategy, menus, inventories): the agent may name actions, because raw
   "move the cursor to (x, y) and click" is very hard to learn. Each action must be one thing a player
   does with one click or a short fixed click sequence, go through the game's own input or command path,
   and be listed by `legal_actions()` (section 7).
3. **Never** actions that aim, path-find, pick targets automatically, or chain several decisions into one.
   Qualification can't catch these: rewards, wins and timing all look fine while the action space does the
   work.

Slay the Spire 2's actions (play hand card *i* at enemy *j*, use potion *k*, end the turn) follow rule 2.

### 10. Tools instead of throwaway scripts

The agent should never write its own plumbing to look at the game or its data. In the STS2 build it wrote
about 20 throwaway scripts besides code edits. Each group below is a missing command.

**Talk to the bridge directly: `vidyagym bridge send`.** Before the Python package existed, the agent
wrote its own TCP client to send raw commands and save frames (`.vidyagym/dev/probe.py`, 8 uses), then
polled it in a loop to see whether frames had frozen. It crashed importing Pillow, then borrowed a private
PNG helper from `vidyagym.rollout`. `vidyagym frames` and `session` save frames, but only through a
finished package and task.

```bash
vidyagym bridge send sts2 '{"cmd": "reset", "options": {"encounter": "BOWLBUGS_WEAK"}, "seed": 3}'
vidyagym bridge send sts2 '{"cmd": "observe"}' --frame /tmp/frame.png
vidyagym bridge send sts2 '{"cmd": "observe"}' --watch 5   # tick, frames, ready each second; flags a frozen window
```

**Read traces and recordings: `vidyagym trace show`.** Seven times the agent wrote Python to read trace
JSONL or recording JSON: list each episode's end reasons, find error steps, print one step's state and
events, count reasons over a batch, and compute step-time percentiles by action kind. It also wrote
`.vidyagym/dev/errors.py` to rerun random episodes and print errors.

```bash
vidyagym trace show evidence/traces/random-default.jsonl              # per episode: steps, return, reason, error
vidyagym trace show evidence/traces/random-default.jsonl --errors     # only error and timeout steps, with messages
vidyagym trace show evidence/runs/sts2-combat-seed2.json --step 1:27  # one step: action, state, events, timing
vidyagym trace show evidence/traces/*.jsonl --stats --by action.kind  # p50/p99 step time, frame age, period
```

**Watch a rollout: `vidyagym trace render`.** Traces keep only frame hashes, so nobody can look back at
what an episode looked like. With `trace record --pixels` (and recordings, which already write a PNG per
step to a temporary directory) keeping frames next to the trace, render turns an episode into a GIF or
MP4 for a human or the agent to check:

```bash
vidyagym trace render evidence/runs/sts2-combat-seed2.json --out seed2.mp4
vidyagym trace render evidence/traces/random-default.jsonl --episode 3 --out ep3.gif
```

**Read a qualify result.** The report has no top-level verdict. The agent wrote Python twice to dig the
`agent_runs` check and the overall result out of `evidence/qualification/combat.json`. Add a top-level
`passed` and a command that prints the result and any failed check's detail:

```bash
vidyagym qualify --show evidence/qualification/combat.json
```

**Stop all of a game's instances: `vidyagym host stop <id> --all`.** `host stop` takes one instance, so
the agent parsed `host status` JSON in Python to find every live `sts2-*` instance.

**Check generated docs: `vidyagym docs --check`.** The agent imported `render_docs` and diffed it against
`README.md` by hand to see why `package check` said the docs were stale. `--check` prints that diff.

### 11. Reach universal-modder's knowledge base

universal-modder already has a knowledge base of field notes with tools to use it: `um kb search`,
`show`, `new`, `check` and `pr`. VidyaGym vendors it, but `um` isn't on the venv's `PATH`, and no VidyaGym
skill mentions `um kb`. So the agent saved this build's gotchas to Claude Code's private workspace memory
(`~/.claude/projects/<workspace>/memory/`) instead, where only Claude Code in that one workspace sees them.

Expose it, for example as `vidyagym um kb ...` passing through to the vendored `um`, and add two lines to
the `build-learning-environment` skill: `um kb search <game>` before recon, `um kb new` when the build
qualifies.

For clean end-to-end tests, also clear Claude Code's workspace memory. The November 3 run read leftover
notes from an October 24 build as its first command.

### 12. Two rules the skills don't state

The agent read VidyaGym's source to learn these. Add them to `qualify-environment`:

- Recordings are tied to a hash of every `.py` file in the package. Finish the Python before recording
  wins; manifest, docs and bridge edits don't invalidate them.
- Only the adapter's `act` and `observe` are wrapped: an exception there truncates the episode as
  `adapter_error`, with the message in the step's `error` (after bug 1). An exception in task code
  (`describe`, `evaluate`) raises normally.

### 13. Settings the game needs while VidyaGym drives it

Slay the Spire 2 loads no mod until the player accepts a "load mods?" popup, which writes
`mod_settings.mods_enabled: true` to `settings.save` and quits the game. A bridge can't click it
before it's loaded. The skill said "never edit the game's settings", so the November 4 run went
looking for a command-line flag and found the answer only in an earlier build's notes.

No tool: settings formats differ too much (JSON, INI, plists, the registry, cvars, binary saves),
and the edit itself is a few lines. The rule in `build-learning-environment` now says: prefer a
launch flag or unsaved console command; otherwise set the file from the `launch` script right
before the game starts and list its folder in `settings_dirs`, which VidyaGym snapshots before
each launch and restores after (`qualify` fails `game_untouched` if it can't). The
`inspect-game-and-select-route` inventory now asks for whatever must be switched on before a mod
loads.

### 14. Todo: background play and shipping window capture

Pixels come from the game window (`vidyagym/capture/` on the
`vidyagym-capture` PyO3 wrapper around xcap in `capture/`). Two things are left:

- **Background play.** Capture reads a covered window, but some engines stop drawing while
  covered (Godot on macOS, Chromium), so frames and readiness freeze. Give the game a display
  nothing covers: on macOS a virtual display (`CGVirtualDisplay`, as DeskPad does; untested whether
  macOS counts it visible, else keep a 1-pixel sliver on screen), on Linux its own Xvfb, on
  Windows build xcap with `wgc`. Add a `background` qualify check that covers the window and
  verifies frames and steps keep going.
- **Distribution.** Build `vidyagym-capture` abi3 wheels in CI with `maturin-action` (macOS
  arm64/x86_64, Windows x64, manylinux x86_64/aarch64; Linux needs PipeWire and XCB headers,
  bundled by `auditwheel`), publish to PyPI, and add it to VidyaGym's `dependencies`.

### 15. Bridges carry no frames (November 6, implemented)

Protocol 3 removes frames from the bridge. VidyaGym captures the game window after every reset,
restore and observe reply, scales it to `frame:`, and uses the capture's time as the frame's
time. The bridge sends state, events, readiness and any extra observation keys the plugin
declares (a `Text` log, the cards in hand), nothing else. Gone: the `pixels` header and its raw
bytes, `options.frame`, `"pixels": false`, `frame_age_ms`, the `pixels` capability and the
manifest's `pixels:` field. A reply with a `pixels` key is rejected. `bridge check` and
`bridge send --frame/--watch` capture the window too, so they need the adapter id.

`build-game-bridge` now lists the functions a bridge implements (`serve`, `dispatch`,
`on_game_thread`, `reset`, `started`, `act`, `apply_pending`, `hold`, `observe`,
`snapshot_state`, `event`, `ready`, `fingerprint`) with where each runs and what it does, in no
particular language, instead of a Java snippet.

Existing bridges (STS2's `Bridge.cs`) need their frame code removed and `protocol: 3` in hello.

### 16. Proposed next

- **`vidyagym host screenshot <instance>`.** Capture runs on the host, so the agent could see
  the game from the first launch, before any bridge answers.
- **`vidyagym next <package>`.** One command that reports the stage the package is at (scanned,
  scaffolded, bridge answering, installed, recorded runs, qualified) and the exact next command,
  built from the checks that already exist. The ten skills are 893 lines; the agent rereads them
  to work out what's next.
- **A smaller CLI.** 26 top-level commands. `make()` records by default now, so `record` is
  `play --policy random`, `run` is `play` without saving, and `frames` is `trace render`. Fold
  them, and fold `platform` and `runtime check` into `doctor`.
- **Game console tool** (from the CS2 and STS2 runs, which each wrote a console relay script):
  `vidyagym host console <instance> "<cmd>"` for games that expose one, declared in the manifest.

### 17. Modal GPU host (November 9, spike works)

Modal GPU containers run gVisor: NVIDIA compute, EGL and Vulkan work, but there is no
`/dev/nvidia-modeset` or `/dev/dri`, so nothing can present to an X server directly, and 32-bit
Linux binaries don't execute. What works on a T4 (ubuntu:24.04, `NVIDIA_DRIVER_CAPABILITIES=all`):

- `Xvfb :99` + VirtualGL (64-bit `virtualgl_*_amd64.deb`) with `vglrun -d egl`: OpenGL renders
  on the T4 (`Tesla T4/PCIe/SSE2`, GL 4.6) and VirtualGL copies each frame into the Xvfb window,
  so window capture works unchanged. glxgears runs at ~1500 fps.
- `vglrun -d egl /usr/lib/wine/wine64 app.exe`: a Windows OpenGL program and a Direct3D 11
  program (Wine's wined3d, adapter "NVIDIA Tesla T4", feature level 11_0) both render on the GPU
  at 60 fps into a visible window.

Limits: DXVK and vkd3d (Proton's default Direct3D path) need a Vulkan swapchain, which can't be
created here, so Proton must run with `PROTON_USE_WINED3D=1`; Direct3D 12 games have no path.
32-bit Windows games need Wine's new WoW64 mode (no 32-bit Linux libraries). Steam and steamcmd
are 32-bit, so games come from DepotDownloader. Godot games can take `--rendering-driver opengl3`.
Untested: a real game, Proton/umu itself, and how `vidyagym host` would run inside a sandbox.

Workarounds tried (November 12): Kron4ek's WoW64 Wine 11.21 (no 32-bit Linux libraries) boots
and runs 64-bit programs, but a 32-bit program loops on `EXCEPTION_ILLEGAL_INSTRUCTION` /
"unexpected trap 0": gVisor doesn't handle the switch into 32-bit code. NVIDIA's Vulkan has no
`VK_EXT_headless_surface`. Left: a Vulkan layer that fakes the swapchain (render offscreen, copy
to the X window, as VirtualGL does for OpenGL) would unlock DXVK, vkd3d-proton and Vulkan games;
asking Modal for `/dev/nvidia-modeset` or a GPU VM sandbox would remove both limits.

## Not proposed

| Idea | Why not |
|---|---|
| Bridge libraries per engine or mod language | Bridges are game-specific. universal-modder's `mod-any-game` engine references and its reference agent bridge, plus VidyaGym's protocol spec, fake bridge and `bridge check`, already cover it; the STS2 protocol layer compiled first try. |
| Engine-specific bridge notes (Godot rendering, boot order) | Engine detail the agent works out itself. If worth keeping, it belongs in universal-modder's knowledge base (section 11). |
| A decompile index command | universal-modder's `reverse-engineering` skill already points to ILSpy-MCP and dnspy-mcp for querying types and methods directly. It would also be .NET-only. |
| An `AGENTS.md` note about `sleep` | A Claude Code harness rule, not VidyaGym's. |
| Documenting `info.built` and `Transition`/`TaskResult` | Already in `construct-and-verify-reset`, `build-game-bridge`, `qualify-environment` and `design-task-and-reward`. |

## Effort

| Item | Size |
|---|---|
| 1. Error in traces | one line, plus restart marking |
| 2. Replay skips error steps | small |
| 3. Package-relative paths | small |
| 4. Multi-file install | small |
| 5. `docs` control characters | small, once reproduced |
| 6. `play --policy` | small |
| 7. Jev policy and `legal_actions` | feature, plus a per-task hook |
| 8. Categorical actions wrapper | wrapper, config and call-site changes |
| 9. Action-design rule | skill text |
| 10. `bridge send`, `trace show`, `trace render`, `qualify --show`, `host stop --all`, `docs --check` | small each; `render` needs frames kept with traces |
| 11. `um kb` access | passthrough command, plus skill text |
| 12. Two skill rules | skill text |

None changes the bridge protocol, so any can land while an agent is mid-build; it picks them up the next
time it calls `vidyagym`.
