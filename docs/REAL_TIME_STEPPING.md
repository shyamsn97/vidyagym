# Real-time stepping: plan

Status: plan, November 2, 2026. Replaces the time agent and `TIME_CONTROL.md`, which are removed.
The background research is in [REAL_TIME_RESEARCH.md](REAL_TIME_RESEARCH.md) and
[REAL_TIME_ALGORITHMS.md](REAL_TIME_ALGORITHMS.md).

## Decision

Every VidyaGym environment runs the game live. VidyaGym never pauses, steps, slows or injects
into the game.

The rules:

1. **We never assume control of the game's clock**, and we don't depend on reading it. Time is the
   host's monotonic clock, measured by VidyaGym.
2. **Nothing is injected into the game process.** No speedhacks, no hook DLLs, no `LD_PRELOAD` or
   `DYLD_INSERT_LIBRARIES`. A bridge (mod, plugin, helper process) or OS-level capture and input is
   all we use.
3. **It works the same everywhere:** native Windows, Linux and macOS, plus CrossOver, Wine and Proton.
   The clock is plain Python, so the only per-platform code is capture, input and the optional
   frame-rate cap.
4. **Timing is measured, configurable and checked.** Every step records how long each part took.
   Every knob is settable in `make()`, with defaults that work. Runs that fall outside the
   configured limits are flagged, or refused when evaluating.

## What we take from rtgym

[rtgym](https://github.com/yannbouteiller/rtgym) (MIT, Yann Bouteiller) is the real-time
Gymnasium clock behind the [tmrl](https://github.com/trackmania-rl/tmrl) TrackMania agents. We port
the parts we need into VidyaGym, with its license and the source commit recorded in
`vidyagym/vendor/rtgym/`. We don't depend on the package itself, because its Gymnasium
environment and interface class would replace `VidyaEnv`, which owns tasks, text observations and
validation.

| From rtgym | What it is | Where it goes |
|---|---|---|
| Elastic time steps | a nominal period; an overrun is paid back by shorter following steps; past `time_step_timeout_factor × period` the schedule restarts | `vidyagym/runtime/clock.py` |
| Observation capture offset | `start_obs_capture`: capture before the step ends, so slow capture still fits in the period | `Timing.capture_at` |
| Action buffer in the observation | `act_buf_len`, `act_in_obs`, `reset_act_buf` | `Timing.action_buffer`, `Timing.reset_action_buffer` |
| `reset` and `wait` semantics | the clock starts at `reset()`; `wait()` stops the clock (not the game) between episodes; `wait_on_done` | `VidyaEnv.reset`, `VidyaEnv.wait` |
| Benchmarks | per-step timings: averages with deviations (Polyak) or full traces | `Timing.benchmark`, `env.timing()` |
| Thread-safe stepping | `real-time-gym-ts-v1`: a persistent background thread that sends actions on schedule | the clock's worker thread |
| "Get the latest observation, don't capture in the step" | if capture is slow, a separate process keeps the newest frame and the step just reads it | bridge rule (see Protocol) |

What we add on top of rtgym:
- frame age and frame-rate measurement;
- an action-to-effect latency probe;
- an optional frame-rate cap at launch;
- optional latency padding;
- limits with pass/fail checks;
- host profiles for different hardware.

## Configuration

### In `make()`

```python
import vidyagym
from vidyagym import Timing

env = vidyagym.make("minecraft/parkour")                           # defaults
env = vidyagym.make("minecraft/parkour", timing={"step_hz": 20})   # change any field
env = vidyagym.make("minecraft/parkour", timing=Timing(step_hz=5, action_buffer=3))
env = vidyagym.make("minecraft/parkour", timing="slow-host")       # a named profile
```

`timing=` takes a `Timing`, a dict of `Timing` fields, or a profile name. It replaces
`ticks_per_step`. Unknown fields are errors.

```python
@dataclass(frozen=True)
class Timing:
    # Clock
    step_hz: float = 10.0          # decisions per second; rtgym time_step_duration = 1 / step_hz
    capture_at: float = 1.0        # fraction of the step at which the observation is read
                                   #   (rtgym start_obs_capture / time_step_duration)
    max_overrun: float = 1.0       # a step may stretch to (1 + max_overrun) × period before the
                                   #   schedule restarts (rtgym time_step_timeout_factor)
    until: Literal["period", "ready"] = "period"
                                   # "ready": after the period, also wait for the bridge to report
                                   #   the game accepts input (turn-based and animated games)

    # Observation
    action_buffer: int = 1         # last N actions sent, in obs["actions"] (rtgym act_buf_len);
                                   #   0 turns it off
    reset_action_buffer: bool = True   # refill with no-ops on reset (rtgym reset_act_buf)
    frame_stack: int = 1           # last N distinct frames in obs["pixels"]

    # Episodes
    wait_on_done: bool = True      # release inputs and stop the clock when an episode ends

    # Making hardware comparable
    fps_cap: float | None = None   # cap the game's frame rate at launch (see Frame-rate cap)
    latency_ms: float | None = None    # hold observations back so observation-to-action delay
                                       #   is always this long; a host that can't meet it fails

    # Measurement
    benchmark: Literal["off", "summary", "trace"] = "summary"
    smoothing: float = 0.2         # Polyak factor for "summary" (rtgym benchmark_polyak)
    limits: Limits = Limits()
    on_violation: Literal["flag", "warn", "raise"] = "flag"


@dataclass(frozen=True)
class Limits:
    window: int = 200                      # steps over which limits are evaluated
    max_late_fraction: float = 0.01        # steps that broke the schedule
    max_inference_ms: float | None = None  # default: one period
    min_fps: float | None = None           # default: 3 × step_hz, so every observation has a new frame
    max_frame_age_ms: float | None = None  # default: one period
    max_latency_ms: float | None = None    # action-to-effect, from the probe
```

Why these defaults:
- `step_hz = 10`: GT Sophy found no gain above 10 Hz on a 60 Hz game, and 100 ms is a usable
  inference budget.
- `action_buffer = 1`: the previous action, which makes a one-step delay Markov, as in RTMDP.
- `capture_at = 1.0`: read at the end of the step, so the observation is as fresh as possible.
- `min_fps = 3 × step_hz`: keeps the decision rate well below the frame rate, so each step sees
  new frames.

### Precedence

Each source overrides the one before it:

1. `Timing` defaults.
2. The package's `vidyagym.yaml` `timing:` section: what the game needs, for example
   `step_hz: 20` for Minecraft's 20 Hz ticks, or `until: ready` for a card game.
3. The host profile in `~/.vidyagym/timing.yaml`: what this machine needs. It holds named
   profiles, plus per-game overrides that apply automatically.
4. `make(..., timing=...)`.

```yaml
# ~/.vidyagym/timing.yaml
profiles:
  slow-host: {step_hz: 5, fps_cap: 30, limits: {max_late_fraction: 0.05}}
games:
  minecraft: {fps_cap: 60}        # applied whenever minecraft is made on this host
```

`vidyagym timing calibrate <game>/<task>` runs the game for a minute with a no-op agent. It
measures the frame rate, capture cost and latency, prints the measurements, and suggests a
profile, optionally writing it to the host file.

## Measurements

Every step puts its timings in `info["timing"]`. `env.timing()` returns the summary, or the
trace when `benchmark="trace"`. The first six names and meanings are rtgym's; durations are in
seconds, as in rtgym.

| Name | Meaning |
|---|---|
| `inference_duration` | from `step()` returning to the next `step()` call: the agent's thinking time |
| `send_control_duration` | the bridge `act` call |
| `get_obs_duration` | the bridge `observe` call |
| `join_duration` | time `step()` spent waiting for the previous period to end |
| `step_duration` | total time inside `step()` |
| `time_step_duration` | the actual length of the period that just ended |
| `frame_age` | how old the observed frame was when read (see Protocol) |
| `frame_interval` | time between distinct frames, i.e. 1 / the game's measured frame rate |
| `distinct_frames` | new frames since the previous step |
| `late` | this step broke the elastic schedule |
| `latency` | action-to-effect time, from the most recent probe |

The summary also reports `ok` and, if not ok, which limits were violated over the last
`limits.window` steps. With `on_violation`:
- `"flag"` sets `info["timing"]["ok"] = False` and marks the trace non-comparable;
- `"warn"` also logs a warning;
- `"raise"` ends the episode as truncated with `truncation_reason: "timing"`. Use it for evaluation.

## Step loop

Steps are pipelined as in rtgym: each period runs on a background thread that acts at its
start, observes at `capture_at × period`, and ends with the period. `step(a)` joins the current
period, starts the next one with `a`, and returns what the joined period observed. That
observation reflects the action held during it (the previous one), so the observation-to-action
delay is exactly one period and the agent's thinking time sits inside the next period.

```python
class VidyaEnv(gym.Env):
    def reset(self, *, seed=None, options=None):
        self.join()                                           # finish any running period
        self.clock.wait()                                     # next begin() restarts the schedule
        result = self.adapter.reset(seed=seed, options=...)   # game keeps running; returns once
                                                              #   the start state is reached
        self.actions.fill(self.noop) if self.timing.reset_action_buffer else None
        self.meter.begin_episode()
        self.t0 = now()
        if self.timing.until == "period":
            self.start_period(self.noop)                      # period 0 holds the no-op
        self.t_returned = now()
        return self._observation(result), info

    def start_period(self, action):                           # on a background thread
        t_act = now()
        seq = self.adapter.act(action)                        # applied now, held until the next act
        late = self.clock.begin()                             # elastic schedule (rtgym)
        sleep_until(self.capture_time())                      # capture_at × period, earlier with
                                                              #   latency_ms padding
        observed = self.adapter.observe()                     # newest frame, state, events
        sleep_until(self.clock.t_end)
        return Period(action, seq, observed, late, t_act)

    def step(self, action):
        inference = now() - self.t_returned
        if self.timing.until == "period":
            period = self.join()                              # wait for the current period's end
            self.start_period(action)                         # the next period acts on `action` now
            held = period.action                              # what `period.observed` reflects
        else:                                                 # until: ready (turn-based)
            seq = self.adapter.act(action)
            sleep(self.timing.period)
            period = Period(action, seq, self.adapter.observe(ready_after=seq))
            held = action
        self.validator.check(period.observed, expected_seq=period.seq)   # stale seq → error
        result = self.task.evaluate(transition(period.observed, held))
        timing = self.meter.record(measure(period, inference))           # limits, on_violation
        if (result.terminated or truncated) and self.timing.wait_on_done:
            self.wait()
        self.t_returned = now()
        return self._observation(period.observed), result.reward, result.terminated, \
               truncated, {**info, "t": ..., "action_seq": period.seq, "timing": timing}

    def wait(self):
        self.join()
        self.clock.wait()                                     # the game keeps running
        self.adapter.act(self.noop)                           # release inputs
```

The elastic clock, ported from rtgym (`_update_timestamps`):

```python
class ElasticClock:
    def begin(self) -> bool:                  # at the start of every period; returns late
        t = now()
        if self.waiting:                      # after reset or wait(): restart, not late
            self.waiting, start, late = False, t, False
        elif t < self.t_end + self.max_overrun * self.period:
            start, late = self.t_end, False   # overrun absorbed: this period is shorter
        else:
            start, late = t, True             # schedule broken: restart from here
        self.t_start = start
        self.t_capture = start + self.capture_at * self.period
        self.t_end = start + self.period
        return late
```

Sleeping uses `time.sleep` until about 2 ms before the deadline, then spins on
`time.perf_counter`. rtgym notes that Windows `sleep` granularity limits precision; spinning
removes that on every platform.

## Bridge protocol v2

The bridge never controls time. It applies inputs and reports what it sees.

```json
→ {"cmd": "hello", "protocol": 2}
← {"protocol": 2, "game": "...", "capabilities": {"reset": "construct", "pixels": "bridge",
     "events_lossless": true, "ready": false, "snapshot": false, "frame_times": true}}

→ {"cmd": "reset", "seed": 42, "options": {...}}
← {"epoch": 3, "fingerprint": "...", "state": {...}, "info": {...}}   + pixels
   (reply once the start state is reached and stable; the game keeps running)

→ {"cmd": "act", "seq": 17, "action": {...}}
← {"seq": 17}
   (apply immediately; hold until the next act)

→ {"cmd": "observe"}
← {"epoch": 3, "state": {...}, "frame_age_ms": 6.1, "frame_interval_ms": 16.7,
   "events": [{"seq": 40, "age_ms": 31.0, "kind": "landed", "payload": {...}}],
   "ready": true, "tick": 1234}   + pixels
```

The rules:
- `observe` returns the *newest* state and frame and must not wait for a new one. If capture is
  slow, the bridge keeps the latest frame from a capture thread, as rtgym requires.
- `events` are all events since the previous `observe`, in order.
- **Times are relative, never absolute.** The bridge reports `age_ms` (for events) and
  `frame_age_ms`, measured on its own clock at reply time. VidyaGym converts them to host time as
  receive time − age − half the round trip. This works even when the bridge's clock is a different
  clock, as under Wine or in another process.
- `tick` is optional: the game's own counter, if the bridge can read it. It's reported in `info` and
  used for nothing else.
- `frame_interval_ms` is optional. Without it, VidyaGym estimates the frame rate from frame hashes.
- `ready` is required only if `capabilities.ready` is true. It means "the game accepts input now",
  and is used by `until: ready`.
- `snapshot` and `restore` stay optional and unchanged, except that the game keeps running.

The following are removed from version 1: `step`, `ticks`, `until`, `start_tick` and `end_tick`;
`capabilities.clock` (`exact_tick`, `pause_poll`); and `exact_action_ticks`.

## Making hardware comparable

### Frame-rate cap (`fps_cap`)

Applied at launch, using the first mechanism that works:

1. **The game's own limiter**, through launch arguments or a settings file the package knows. The
   manifest gets `fps_cap: {args: [...]}` or `{settings: ...}`. This is the only option that works
   everywhere.
2. **Wine or Proton running DirectX through DXVK:** DXVK's frame limiter (`DXVK_FRAME_RATE`).
3. **Linux with Vulkan or OpenGL:** MangoHud's `fps_limit`.

When no mechanism applies, `fps_cap` is an error at `make()`. It is never silently ignored.

### Latency padding (`latency_ms`)

The observation-to-action delay of each step is measured. If it's below the target, the
observation is held back by the difference, so every host gives the same delay, as with OpenAI
Five's fixed offset. A step that can't meet the target counts against
`limits.max_inference_ms`.

### Latency probe

During `reset()` and at qualification, VidyaGym sends the plugin's `probe_action`, something with an
immediate visible effect such as a camera nudge. It then times until the frame changes in the
probe's region. This is Tan et al.'s one-step spike measurement, and gives `latency` without any
game cooperation. It is skipped if the plugin declares no probe.

## Qualification checks (`vidyagym qualify`)

| Check | Passes when |
|---|---|
| `schedule` | `late` on at most `max_late_fraction` of steps, under a no-op agent and under a random agent |
| `frame_rate` | measured frame rate ≥ `min_fps`, and `distinct_frames ≥ 1` on ≥ 99% of steps |
| `frame_age` | p99 `frame_age` ≤ `max_frame_age_ms` |
| `latency` | the probe works and p99 ≤ `max_latency_ms` |
| `fps_dependent_physics` | a scripted input sequence replayed at two `fps_cap` values gives the same outcome; otherwise `fps_cap` becomes required in the manifest |
| `parallel` | with N instances on the target host (Modal included), `schedule` still passes |
| `observe_is_latest` | `observe` never blocks for a new frame (`get_obs_duration` ≪ period) |

The measured profile (p50 and p99 of every measurement) goes into `EVIDENCE.md`.

## Testing without a real game

The fake bridge becomes a real-time simulated game. A thread advances its world at a configurable
`fps`, with optional jitter and an optional render lag. Tests cover:
- the period accuracy of the elastic clock, with late steps flagged when the test agent sleeps;
- frame-rate and frame-age detection at a simulated 15, 30 and 60 fps;
- the probe measuring an injected render lag;
- latency padding equalizing two fake games with different lags;
- `on_violation` behavior;
- `Timing` precedence across defaults, manifest, host file and `make()`.

## Removal (done with this plan)

- `agent/`: the C time agent (macOS, Windows/MinHook, `vginject`) and its spikes.
- `vidyagym/agent/`: the client.
- `tests/test_agent.py`.
- `docs/TIME_CONTROL.md`.
- `Game.agent_environment()` and `agent_socket()` in `vidyagym/launch/game.py`.
- The manifest's `fps` field and its schema entry.
- The skill and doc text that told bridges to use the agent.

## Phases

1. **Clock and configuration.** Port rtgym's elastic clock and benchmarks. Add `Timing`, `Limits`
   and `make(timing=)`, removing `ticks_per_step`. Implement bridge protocol v2 in `BridgeAdapter`
   and the fake bridge, and make the fake a real-time simulated game. Change `StepValidator` to
   check epochs, action seqs and event order only.
2. **Observation and violations.** Add the action buffer and frame stack, `until: ready`, limits
   with `on_violation`, and `wait()`.
3. **Hardware comparability.** Add frame-rate estimation from hashes, the latency probe,
   `fps_cap` mechanisms, latency padding, host profiles and `vidyagym timing calibrate`.
4. **Qualification.** Add the checks above and the measured profile in `EVIDENCE.md`.
5. **Migration.** Port the Minecraft bridge, the Slay the Spire 2 bridge (still a time-agent
   client) and the dummy plugin to protocol v2. Update the bridge, reset and qualify skills.
6. **End-to-end acceptance: Slay the Spire 2.** Build a real environment with the builder skills
   and check its saved rollouts. This is where the plan is done. See the next section.

## Saved rollouts

Traces (`vidyagym.package.traces`) and session records (`vidyagym.session`) carry the timing
too. Without it, a saved rollout can't show that the real-time system did what it claims.

A trace starts with a header line:

```json
{"type": "header", "environment": "sts2/run", "seed": 3, "code": "...",
 "timing": {"step_hz": 10, "until": "ready", "...": "the resolved Timing, every field"},
 "timing_sources": ["defaults", "manifest", "host:slow-host"],
 "host": {"os": "macos", "cpu": "Apple M2 Pro", "launch_method": "native-steam"},
 "task_kwargs": {"character": "IRONCLAD", "relics": ["..."]}}
```

Every reset and step line adds:
- `t`: host time since the episode's reset, in seconds;
- `timing`: the step's `info["timing"]`;
- events with their host times;
- `epoch`, `action_seq`, and `tick` when the bridge reports it.

Pixels stay out of the trace. With `--frames`, the frame hash of each step is kept so distinct
frames can be checked.

`vidyagym trace verify <file>` checks a saved rollout on its own, with no game running:

| Check | Passes when |
|---|---|
| `complete` | every step has every timing field, and the header has the resolved `Timing` |
| `clock` | `t` strictly increases. With `until: period`, `time_step_duration` stays within `(1 + max_overrun) × period` except on steps marked `late`. With `until: ready`, no step is shorter than one period or longer than `step_timeout_s`. |
| `limits` | the trace's own `ok` flags agree with its numbers under the header's `Limits` |
| `sequence` | `action_seq` has no gaps, `epoch` is constant within an episode, and events are in order, each falling between the previous step's `t` and its own |
| `fresh` | `frame_age` < one period, and with `--frames`, the frame hash changes whenever the state does |
| `replay` | replaying the trace through the task offline (`traces.replay`) reproduces every reward and the terminal flags |
| `start` | the state at reset matches the configured start (deck, relics, HP and so on) for tasks that declare a `start_matches(state)` check |

`qualify` runs `trace verify` on every trace it records, so a package can't pass with traces that
fail it.

## Acceptance: a Slay the Spire 2 environment

The last step of this plan is to give the builder (the `build-learning-environment` skill) this
request, then check what it produces:

> Make a Slay the Spire learning environment where we do a full run, but we can configure
> starting cards and relics, and battles. The modes can be full run or just a single battle, all
> configurable.

It starts from the existing `vidyagym-sts2` package, which already has a `combat` task (one fight,
with a configurable character, deck, relics, potions, act, encounter or room, ascension, HP and
gold) and a bridge that handles combat. What the request adds:

```python
start = dict(character="IRONCLAD", deck=["STRIKE_IRONCLAD"] * 4 + ["BASH+"],
             relics=["BURNING_BLOOD", "ANCHOR"], ascension=0)

vidyagym.make("sts2/combat", task_kwargs={**start, "encounter": "BOWLBUGS_WEAK"})
vidyagym.make("sts2/run", task_kwargs={**start,
              "battles": {"1": "BOWLBUGS_WEAK", "boss:1": "CEREMONIAL_BEAST_BOSS"},   # pin some fights
              "acts": 3})                                            # end after act 3
```

- **One set of start options for both modes.** `run` takes the same options as `combat`,
  plus:
  - `battles`: which fight a given floor or room gets (by floor number, or `elite:N` / `boss:N`
    for the Nth of that kind). Unpinned fights come from the game's own pools for the seed.
  - `acts`: how many acts the run lasts.
- **The bridge for `run` needs more decisions than combat:**
  - choosing a path on the map;
  - card rewards and skipping them;
  - shops;
  - rest sites;
  - events, with their options as text;
  - treasure;
  - boss relics.

  Every one of these is a step with `until: ready`. Runs are never saved to the player's run
  history, the same as fights today.
- **Rewards for `run`:**
  - progress per floor;
  - a bonus for each fight won, scaled by HP kept (the `combat` reward, reused per fight);
  - a bonus for clearing an act;
  - a death penalty.

  `info` reports floor, act and fights won.
- **Timing:** the game is turn-based, so the manifest sets `timing: {until: ready}` and leaves
  `step_hz` at the default, which acts as the minimum step length. Animation speed stays a task
  option (instant by default).

### What counts as done

1. `vidyagym bridge check sts2` and `vidyagym qualify sts2` pass for both tasks on this Mac, under
   protocol v2, with nothing injected for time.
2. Record rollouts with timing traces:
   - `combat`: 20 episodes with a random agent, across three configured starts;
   - `run`: 3 full runs with a random agent (a run can die on floor 1; at least one should reach
     act 2 with a scripted "always fight, take the first card" agent).
3. `vidyagym trace verify` passes on every one of them. In particular:
   - `start` confirms the configured deck and relics were in place at reset;
   - `replay` reproduces the rewards offline;
   - `sequence` confirms events and actions line up in time;
   - `battles` pins show up as the configured encounters on those floors.
4. The same rollouts run under `timing="slow-host"`, a profile with `step_hz` 5 and looser limits,
   still verify. Their headers show which profile they ran under.
5. `EVIDENCE.md` has the measured timing profile: p50 and p99 of every measurement, per action
   kind (card play, end turn, map choice).

Slay the Spire 2 tests the `until: ready` path, configurable resets and long episodes on a real
game. It doesn't exercise frame rates or reaction-speed latency. Those are covered by the
real-time fake game in phase 1, and by the Minecraft bridge in phase 5.

## Open questions

- **Rewards between observations.** Events arrive with ages, so each one can be credited to the
  action that was held when it happened, rather than to the step in which it was observed. Should
  tasks get per-event "held action" attribution, or only per-step events? Per-step is simpler and
  is what rtgym and tmrl do.
- **Window capture as a built-in fallback.** Bridges without pixels could use a cross-platform
  capture library (for example `mss`) and OS input. That would be an `observe` and `act`
  implemented host-side. It belongs with the Tier 0 route, not this plan.
