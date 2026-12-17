# Package, Manifest, Plugin, Tasks & Teacher Reference

Everything needed to author `vidyagym-<id>/` without reading VidyaGym internals.

---

## 1. Standard Package Layout

```text
vidyagym-<id>/
├── pyproject.toml           # entry-point: [project.entry-points."vidyagym.adapters"]
├── vidyagym.yaml            # manifest (strict schema — no unknown keys!)
├── bridge/                  # general game-wide mod/plugin + build script (no game DLLs/SDKs!)
├── src/vidyagym_<id>/
│   ├── __init__.py
│   ├── plugin.py            # PLUGIN = plugin_from_manifest(MANIFEST, ...)
│   ├── tasks.py             # pure-Python Task classes (spaces/rewards/termination)
│   └── teacher.py           # make_teacher(env) -> callable(obs, info, env) -> action
├── tests/
│   └── test_tasks.py        # fast offline unit tests (spaces, rewards, do_nothing == 0)
└── evidence/                # qualification/*.json + forensics/*
```

Entry point in `pyproject.toml`:
```toml
[project.entry-points."vidyagym.adapters"]
cs2 = "vidyagym_cs2.plugin:PLUGIN"
```

---

## 2. `vidyagym.yaml` Allowed Keys (`extra="forbid"`)

```yaml
id: cs2                                 # ^[a-z0-9][a-z0-9-]*$
display_name: Counter-Strike 2
platform: linux                         # linux | windows | macos | any
steam_app: 730                          # optional; enables Steam discovery & *-steam launch
requires: ["dotnet>=8"]                 # optional host tool checks
apt: ["love", "lua-cjson"]              # optional Linux apt packages (auto-installed by `vidyagym install` on containers)
brew: ["love"]                          # optional macOS Homebrew formulae
game_dir:                               # candidate paths (~ and $ENV expanded)
  - "~/.local/share/Steam/steamapps/common/Counter-Strike Global Offensive"
downloads:                              # optional checksum-pinned archives/files fetched cold by VidyaGym
  - url: "https://example.com/loader.zip"
    sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    to: "bridge/.deps/loader"           # relative to package root (ignored by source fingerprint)
    extract: true                       # extract zip/tar safely into `to`
    strip_components: 0                 # optional leading dir components to strip
build: ["{python}", "bridge/build.py"]  # run in package root during `vidyagym install`
install:                                # transactional copy into game_dir (restored on detach/uninstall)
  - from: "bridge/out/VidyaGymBridge.dll"
    to: "game/csgo/addons/counterstrikesharp/plugins/VidyaGymBridge"
launch: ["{python}", "bridge/launch.py", "--game-dir", "{game_dir}", "--port", "{port}", "--width", "{width}", "--height", "{height}"]
launch_via: native                      # auto | native | native-steam | steam | proton | proton-steam
port: 17777
pixels: true
window: "1280x720"                      # fills {width} and {height} in launch
frame: "320x180"                        # optional observation resize (WxH)
ready_timeout_s: 180                    # cold boot timeout (<= 600)
reset_timeout_s: 120                    # single reset timeout (<= 300)
step_timeout_s: 30                      # single step timeout (<= 120)
game_writes: ["game/csgo/console.log"]  # globs game may mutate without guard rollback
settings_dirs: []                       # extra user save dirs to snapshot/restore
timing:
  until: lockstep                       # period | ready | lockstep
  step_hz: 5                            # recommended starting rate, configurable per task
  speed: 1.0                            # >1.0 requires capabilities.timescale = true
  ticks_per_step: 12                    # lockstep example: native 60 Hz / 5 decisions per second
actions:
  discretize: true                      # default true; bins continuous yaw/pitch axes
  bins: 11                              # 11 mu-law bins centered at 0
input:
  mode: bridge                          # host | bridge | hybrid
  cursor_mode: false                    # true for 2D/UI absolute window-normalized (cursor_x, cursor_y) + scroll
  active_controls: ["w", "a", "s", "d", "space", "ctrl", "r", "e", "mouse_left", "yaw", "pitch"]
  # For 2D/UI/computer-use games (e.g. management/strategy/card games, Dexter-1/CUA):
  # set `actions: {discretize: false}`, `input: {mode: host|hybrid, cursor_mode: true, active_controls: ["cursor_mode", "cursor_x", "cursor_y", "mouse_left", "mouse_right", "scroll", "space", "esc", "enter"]}`.
tasks:
  dust2_5v5: "5v5 competitive de_dust2 (10 controllable agents, 10 first-person POVs)"
```

---

## 3. Core Data Models (`from vidyagym import ...`)

- **`ResetResult(observation, info={}, epoch=None, tick=None, fingerprint=None)`**
- **`Observed(observation, t, events=(), epoch=None, action_seq=None, ready=None, frame_age=None, frame_interval=None, frames=None, tick=None, info={})`**
- **`Transition(observation, events=(), epoch=None, t_start=None, t_end=None, action_seq=None, action=None, tick=None, info={})`**
- **`GameEvent(seq, kind, epoch=None, t=None, tick=None, actor=None, payload={})`**
- **`TaskResult(reward_terms={}, terminated=False, reason=None, metrics={}, progress=None, success=False, done=None)`**
  - Single-agent: `reward_terms={"damage": 0.2, "kill": 1.0}`, `terminated=bool`, `success=bool`.
  - Multi-agent: `reward_terms={"ct_0": {"kill": 1.0}, "t_0": {"death": -0.5}, ...}`, `terminated={"ct_0": False, ..., "__all__": False}`, `success={"ct_0": True, ...}`, `done=round_over`.
- **`CapabilitySet(reset="fast", events_lossless=False, deterministic=False, snapshot=False, headless=False, ready=False, frame_times=False, seeded_reset=False, lockstep=False, timescale=False)`**

---

## 4. Minimal Multi-Agent + N-POV `plugin.py` Pattern

`VidyaEnv` natively supports per-agent dict spaces when `adapter.observation_space` and `adapter.action_space` are `gym.spaces.Dict` keyed by every `aid in task.agents`:

```python
from pathlib import Path
import gymnasium as gym
import numpy as np
from vidyagym.gym.input_space import STANDARD_ACTION_SPACE, STANDARD_NOOP_ACTION
from vidyagym.package.plugin import plugin_from_manifest
from vidyagym.runtime.bridge.adapter import BridgeAdapter
from .tasks import AGENTS, TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

def _agent_obs_space(h: int = 180, w: int = 320) -> gym.spaces.Dict:
    return gym.spaces.Dict({
        "pixels": gym.spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8),
        "state": gym.spaces.Box(-np.inf, np.inf, shape=(24,), dtype=np.float32),
    })

class MyMultiAgentAdapter(BridgeAdapter):
    agents = AGENTS
    observation_space = gym.spaces.Dict({aid: _agent_obs_space() for aid in AGENTS})
    action_space = gym.spaces.Dict({aid: STANDARD_ACTION_SPACE for aid in AGENTS})
    noop_action = {aid: dict(STANDARD_NOOP_ACTION) for aid in AGENTS}

    def encode_action(self, action):
        return {aid: dict(act) for aid, act in action.items()}

    def decode_observation(self, raw_state, pixels=None):
        # Populate per-agent pixels (dict of {aid: HxWx3 uint8} captured via N-POV sweep)
        # and per-agent state vectors; put privileged data in Observed.info[aid]["privileged"].
        ...

PLUGIN = plugin_from_manifest(
    MANIFEST,
    adapter_class=MyMultiAgentAdapter,
    tasks=TASKS,
)
```

### Conditional controls in `action_effect`

Keep each required key in `input.active_controls`. For a key that only works in context, set `PLUGIN.control_probes[key] = (setup, effect)` in `plugin.py`. For example, if walking speed is below 6 and sprint speed is above it:

```python
def walking(env, obs, info):
    aid = env.unwrapped.agents[0]
    noop = env.noop_action
    walk = {**noop, aid: {**noop[aid], "w": 1}}
    for _ in range(4):
        obs, _, term, trunc, _ = env.step(walk)
        if term["__all__"] or trunc["__all__"]:
            break
        if 0 < obs[aid]["state"]["speed"] < 6:
            return {"w": 1}  # hold forward on both trials
    raise ValueError("could not reach walking speed")

PLUGIN.control_probes = {"shift": (walking, lambda state: state["speed"] >= 6)}
```

VidyaGym resets with the same seed before each `setup(env, obs, info)`. Check the precondition **both times** and return the same primary-agent controls to hold (`{}` for none), omitting the tested key. Raise `ValueError` naming any missing condition, e.g. “equipment slot empty”. This fails as **not demonstrated**.

`effect(state)` must return a boolean from native primary-agent state, never a button echo. It must stay false with the key at noop and become true with the key toggled within the matched window (up to three steps). Use a real transition such as a cooldown starting or an objective activating. Other keys keep the generic check. Test with `vidyagym qualify <id>/<task> --only action_effect --no-validity`.

---

## 5. `tasks.py` & `teacher.py` Contracts

- **`Task` methods:**
  - `id: str`, `agents: tuple[str, ...]` (omit or `("agent_0",)` for single-agent), `max_steps: int`
  - `reset_options(self, seed: int | None = None) -> dict[str, Any]`
  - `begin(self, initial: ResetResult) -> None`
  - `describe(self, state: Any) -> str | dict[str, str]` (required! VidyaGym adds unbounded full-Unicode `"text"` to obs — emit rich structured context for text/VLM/LLM agents with no length limit)
  - `evaluate(self, transition: Transition) -> TaskResult`
  - Optional `start_matches(self, state: Any) -> bool | str` (verifies reset landed in live gameplay)
- **`teacher.py` exports:**
  - `make_teacher(env)` (or `Teacher(env)` with `.act(obs, info, env)` and optional `.reset()`, or plain `act(obs, info, env)`).
  - Returns `{aid: action}` for multi-agent envs (or single action for 1-agent).
  - Read privileged positions/targets from `info[aid]["privileged"]` (never bake privileged info into the student observation).
  - **Human-like, smooth, realistic controls (critical for both BC & World Models):**
    - **Smooth camera/aim motion — no robotic snap-thrashing:** Never slam raw `±30°` yaw/pitch on consecutive frames or flick 180° in one step. Use a **damped proportional controller with a deadzone** (e.g. `deadzone = 1.5°`, smooth gain `0.35–0.55 × error`, capped angular velocity per step, and an EMA/slew-rate limiter on `yaw`/`pitch` so turns accelerate and decelerate like a real human mouse swipe).
    - **Target hysteresis & commitment:** Hold focus on the active target/waypoint for at least 0.3–0.8s (hysteresis margin before switching targets) instead of flickering back and forth between two enemies every tick.
    - **Natural movement & button cadence:** Hold `w/a/s/d` for sustained strides (0.3–1.5s) with deliberate strafing, bursts of fire, and brief pauses rather than 1-tick random key-chatter; scale per-step `yaw`/`pitch` deltas cleanly to the env's active `step_hz` / `ticks_per_step` (never hardcode step-size assumptions that overshoot if `fps` changes).
    - **Forensics check:** Verify `aim_stats.<axis>.thrash_detected == false` and smooth motion in `teacher_motion_strip.png` / `teacher_forensics.json` during `vidyagym verify`.
- **Dense, rich `reward_terms` & authentic defaults:**
  - Return structured, interpretable `reward_terms` from `Task.evaluate()` covering **every phase of the episode**:
    1. **Continuous objective shaping:** delta/potential-based progress toward the current goal (e.g. distance/path-length reduction to objective/teleporter/site, charge or score delta, monotonic high-water mark so oscillating cannot farm reward).
    2. **Intermediate native gameplay signals:** damage dealt / boss damage, enemy kills, loot/chest/gold/economy gain, health-loss penalty (all derived from real engine state/events).
    3. **Milestones & terminal outcomes:** clear bonuses for sub-goals (activate objective, clear boss, win round/blind) plus decisive terminal win/loss terms.
  - Verify `do_nothing` earns `0` positive reward (no free survival bonus; idle standing cannot trigger shaping) and that both random exploration and teacher rollouts receive dense, non-zero shaping early and throughout the episode.
  - Keep default `reset_options()` faithful to standard vanilla gameplay (e.g. 0 bonus items / default loadout unless the user requested otherwise); expose `items`, `equipment`, `difficulty`, `scene`, etc. as optional `reset(options=...)` overrides and build a genuinely skilled teacher (kiting, strafing, aiming, dodging, using skills) rather than stacking OP starting items to survive.

---

## 6. Rich, World-Model-Friendly `state` & `info` Design (Best-Effort)

VidyaGym datasets (`vidyagym collect`) record `(frames, state, action, reward, done, info)` and feed directly into **policy training, VLM/LLM agents, and world-model training** (`vidyagym wm train`: `Waypoint-1.5` LoRA video world model + optional **Kyutai SCWM `FlowStateDynamics`** `(state_≤t, action_t) -> (next_state, reward, done)`).

- **Not mandatory for opaque games:** If a game has no clean memory/engine API, emit a minimal telemetry vector (or pixels-only) — `Waypoint-1.5` LoRA works without a rich state vector. Never stall or block verification trying to reverse-engineer obscure structs.
- **When the engine *does* expose clean state** (Unity, Source 2, Unreal, Godot, LÖVE/Lua, structured APIs), don't stop at a minimal reward-only vector — expose the core mechanics the engine already knows:
  1. **Ego kinematics & stance:** position `(x, y, z)`, velocity `(vx, vy, vz)`, look/aim direction, and movement/state flags (e.g., grounded, crouching, sprinting, climbing, in-vehicle, firing/attacking, reloading, interacting).
  2. **Vitals, resources & economy:** health / max health, shield / armor, stamina / mana / energy, score / currency / gold / XP / level, and active buffs, debuffs, or status timers.
  3. **Inventory, loadout & abilities:**
     - Put fixed numeric summaries in `obs["state"]` (e.g., equipped weapon/slot, ammo & reserve, ability stock counts **and** remaining cooldown seconds, total item/card count, equipment readiness).
     - Put full structured breakdowns in `info` (e.g., `inventory: {item_name: count}`, equipped gear/weapons/consumables, hand/deck/joker/shop contents) so teachers, text wrappers, and offline analysis retain exact item identity rather than only an integer count.
  4. **Map, geography & local navigation:**
     - Put static/episode map context in `info`: canonical map/scene name, stage/level/round index, difficulty, seed, and named zones/callouts or world bounds when available.
     - Expose spatial & traversal context (`info["privileged"]` for hidden/omniscient data; `obs["state"]` only for legally visible HUD/minimap info): objective/goal coordinates & zone radius, path/waypoint distance from the engine's native navmesh/navgraph, nearby interactables/POIs (chests, shops, shrines, doors, pickups, capture points with position, cost, and availability), and—when helpful for steering/cover—a compact local geometry probe (e.g., radial wall/cliff clearance rays, local elevation delta, or a coarse local occupancy grid).
  5. **Entities, threats & hazards:**
     - Export relevant nearby actors (enemies, bosses, teammates, NPCs) and active hazards (hostile projectiles, grenades, AoE/telegraph windups, smokes/fire zones) with position/relative offset, velocity, health, type/role, and line-of-sight `visible` flag — full omniscient list in `info["privileged"]`, and optionally a legally visible fixed-slot top-K subset in `obs["state"]`.
  6. **Objectives, phase & native events:**
     - Include simulation clock (`sim_t`, `tick`), phase/round/wave/charge progress, alive/win/loss flags, and structured `GameEvent` entries (damage dealt/taken with inflictor, kills, pickups/purchases, objective milestones) when the engine emits them cleanly.
- **Formatting & dynamics hygiene:**
  1. **Avoid wrap-around discontinuities:** encode yaw/heading angles as unit vectors `(cos(yaw), sin(yaw))` or `(look_x, look_y, look_z)` rather than raw degrees/radians that jump from `-180°` to `+180°`.
  2. **Use canonical, stable slot ordering:** keep fixed slots for teams/players (`0..4 CT, 5..9 T`) or sort dynamic entities/cards deterministically (e.g., nearest-K enemies, fixed hand slots) with an explicit `active` flag (`0.0` / `1.0`) and zero-padding for empty slots — avoid random per-frame slot shuffling so `s_{t+1} - s_t` deltas stay smooth.
  3. **Clean numeric hygiene & naming:** emit finite `float32` values (no `NaN`/`Inf`, no raw pointer/hash IDs), keep binary flags in `{0.0, 1.0}`, and expose `state_names: tuple[str, ...]` (or a named `gym.spaces.Dict`) so downstream world-model visualizers and state-overlay tools know what each field represents.
  4. **Keep legal vs. privileged separation intact:** never leak wallhack positions, hidden decks, or omniscient map data into student `obs[aid]["state"]`; keep full global state in `info[aid]["privileged"]` so teachers and omniscient world models can use it while student policies cannot.

