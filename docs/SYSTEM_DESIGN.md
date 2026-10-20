# VidyaGym: System Design

## 1. Design target

Given an owned, offline-capable game and a task intent:

> “Expose Skate 3 balance, velocity, trick state, score, and bail events; let a policy control both sticks;
> reset to a marked approach; reward landing a specified trick.”

the Builder should produce:

1. a game-side or emulator-side adapter;
2. a Gymnasium or PettingZoo package;
3. one or more reproducible task definitions;
4. observation and action schemas;
5. reset/checkpoint behavior;
6. event-derived rewards and terminations;
7. contract, oracle, and regression tests;
8. a capability and evidence report;
9. a distributable package that contains no retail game files.

The target is a **semantically explicit, synchronized, reproducible interface**. Gym compatibility by itself
is not sufficient.

## 2. Non-goals

- Perfect zero-shot understanding of arbitrary game semantics.
- Bypassing DRM, ownership checks, anti-cheat, or online protections.
- Shipping a game, ROM, decompiled source, extracted assets, or retail-derived checkpoints.
- Claiming deterministic behavior when only process restart or menu automation is available.
- Making every commercial game run headless or faster than real time.
- Treating a learned visual reward as equivalent to a game-owned event or state variable.

## 3. Architecture

```mermaid
flowchart LR
    U[Task intent + owned install] --> R[Recon and route planner]
    R --> E[Evidence store]
    R --> G[Adapter generator]
    G --> B[Game-side bridge]
    G --> P[Python environment]
    B <--> X[Local transport]
    P --> X
    P --> T[Task + reward evaluator]
    P --> C[Checkpoint manager]
    P --> O[Trajectory recorder]
    B --> Q[Game / emulator / recomp]
    V[Validator and oracle runner] --> B
    V --> P
    V --> T
    V --> E
    E --> M[Environment bundle manifest]
```

### 3.1 Builder control plane

The Builder control plane runs during environment creation and maintenance.

- **Install resolver:** identifies store, app ID/title ID, version, executable hashes, and ownership-bound
  files without copying them.
- **Engine and protection scanner:** detects Unity, Unreal, Java, .NET, native engines, emulators, loaders,
  and anti-cheat indicators.
- **Community route resolver:** discovers supported loaders, mappings, source ports, recompilations,
  emulator APIs, and current game-version compatibility.
- **Capability planner:** ranks possible routes by signal quality, step control, reset quality, speed,
  maintenance risk, and safety.
- **Instrumentation agent:** writes the bridge and searches for needed state through reflection,
  decompilation notes, memory differential analysis, logs, or game scripts.
- **Task/reward agent:** proposes explicit task state, event vocabulary, reward terms, and success/failure
  conditions.
- **Validation agent:** runs traces, reset tests, perturbation tests, differential checks, and exploit
  probes.
- **Packager:** emits code, schemas, tests, hashes, and evidence while excluding retail-derived content.

No one stage may silently promote an inferred signal to “verified.” Evidence state is part of the artifact.

### 3.2 Environment data plane

The data plane runs for every rollout and should contain no LLM calls.

- process supervisor;
- backend driver;
- transport;
- clock and step barrier;
- action actuator;
- observation sensors;
- event ledger;
- task evaluator;
- reset/checkpoint manager;
- recorder;
- health monitor.

The rollout path must be small, typed, bounded, and deterministic to the degree advertised by the
capability manifest.

## 4. Backend-neutral interfaces

The Python implementation can expose Gymnasium, PettingZoo, `dm_env`, or an asynchronous vector API, but
the internal interfaces should not depend on one framework.

```python
class BackendDriver(Protocol):
    capabilities: CapabilitySet
    def launch(self, spec: LaunchSpec) -> Session: ...
    def close(self) -> None: ...
    def health(self) -> Health: ...

class Clock(Protocol):
    def pause(self) -> None: ...
    def advance(self, ticks: int) -> TickReceipt: ...
    def current_tick(self) -> int: ...

class Actuator(Protocol):
    action_schema: Schema
    def apply(self, action: Action, for_ticks: int) -> ActionReceipt: ...

class Sensor(Protocol):
    observation_schema: Schema
    def sample(self, barrier: TickReceipt) -> ObservationPart: ...

class EventSource(Protocol):
    event_schema: Schema
    def drain(self, after_seq: int, through_tick: int) -> list[GameEvent]: ...

class CheckpointStore(Protocol):
    def restore(self, checkpoint_id: str, seed: int | None) -> RestoreReceipt: ...
    def verify(self, expected: StateFingerprint) -> VerificationResult: ...

class TaskEvaluator(Protocol):
    def begin(self, task: TaskSpec, initial_state: StateView) -> None: ...
    def evaluate(self, transition: TransitionView) -> Evaluation: ...
```

Game-specific implementations may be a Fabric mod, BepInEx plugin, UE4SS Lua module, native DLL,
emulator Lua script, PINE client, Rust library, GSC script, or source-port patch. The Python environment
does not need to know which.

## 5. The step transaction

The most important runtime primitive is a transactional frame barrier:

```text
policy action A_k
    ↓ validate and clamp
actuator applies A_k for N game ticks
    ↓
backend advances or observes exactly N ticks
    ↓ receipt {start_tick, end_tick, action_seq}
sensors sample state labeled end_tick
event source drains (previous_end_tick, end_tick]
task evaluator computes reward and terminal state
    ↓
StepResult {observation, reward, terminated, truncated, info}
```

Required invariants:

1. Every observation includes a monotonically increasing game tick or bridge epoch.
2. Every event has a tick and monotonic sequence number.
3. `step()` never mixes pre-action pixels with post-action semantic state.
4. Reward is derived only from events/state inside the transition interval.
5. A repeated request ID is idempotent or rejected.
6. Timeouts produce `truncated=True`, never a fabricated terminal success/failure.
7. On bridge loss or game crash, the environment truncates with a typed cause.

Backends without pause/advance control can only provide a **real-time approximate barrier**. Their manifest
must report timing jitter and stale-frame rate.

## 6. Transport

The reference transport is a local, versioned binary protocol over:

- Unix domain socket on Linux/macOS;
- named pipe on Windows;
- loopback TCP only when the bridge runtime makes that substantially easier.

Loopback services must bind to `127.0.0.1`, use a per-launch random token, accept one supervisor-owned
client, limit message sizes, and expose no arbitrary memory or code-execution command to the trainer.

Suggested message envelope:

```json
{
  "protocol": "vidyagym/1",
  "session_id": "01J...",
  "request_id": 918,
  "kind": "step",
  "expected_tick": 84012,
  "payload": {
    "action": {"move": [0.4, -0.1], "buttons": ["jump"]},
    "ticks": 4
  }
}
```

Bulk pixels, depth, segmentation, and tensors should use shared memory with a small control message carrying
shape, dtype, slot, generation, tick, and checksum. Sending full frames as JSON or per-step PNG is only a
debug mode.

## 7. Capability model

Capability is measured **per subsystem**, not assigned once to the whole environment. A backend can provide
Tier-4 semantic observations, Tier-2 action timing, and only a Tier-1 scripted reset. The weakest
task-critical subsystem determines which claims the environment can support.

Capabilities are machine-readable and measured:

```yaml
clock:
  mode: exact_tick_barrier       # exact_tick_barrier | pause_poll | realtime
  tick_hz: 60
  frameskip: [1, 2, 4, 8]
  timing_jitter_p99_ms: 0.2
reset:
  mode: native_snapshot          # native_snapshot | savestate | scripted | process_restart
  median_ms: 31
  state_fingerprint: exact
observations:
  rgb: {shape: [180, 320, 3], tick_aligned: true}
  semantic: [player.pose, player.velocity, enemies, objectives]
actions:
  controller: {analog: true, simultaneous_buttons: true}
events:
  lossless: true
  names: [damage, death, objective, trick_landed]
execution:
  headless: true
  faster_than_realtime: 6.4
  parallel_instances_tested: 16
determinism:
  same_seed_trace_match_1000_ticks: 0.9998
```

The Builder must benchmark these fields rather than infer them from route names.

## 8. Observation design

Observations are a typed dictionary of independently versioned sensor channels:

```python
spaces.Dict({
    "rgb": spaces.Box(0, 255, (180, 320, 3), np.uint8),
    "proprio": spaces.Box(-np.inf, np.inf, (24,), np.float32),
    "entities": EntitySet(max_entities=64, feature_dim=20, mask=True),
    "inventory": spaces.MultiDiscrete(...),
    "task": spaces.Dict(...),
})
```

Recommended channel classes:

- **human-equivalent:** RGB, audio, HUD text, controller feedback;
- **structured visible state:** player pose, inventory, nearby entities, objective state;
- **privileged training state:** hidden entity state, collision probes, navigation graph;
- **debug-only:** raw pointers, engine object IDs, hook diagnostics.

Every channel has a visibility classification. Benchmark configurations should state whether policies receive
human-equivalent, structured-visible, or privileged observations. Debug-only values must never leak into a
policy tensor.

Variable entity sets should use fixed-capacity tensors plus masks, stable sorting rules, and explicit
overflow counters. Raw engine iteration order is not a stable observation contract.

## 9. Action design

The Builder should preserve at least two action layers:

1. **Physical actions:** controller axes/buttons or keyboard/mouse. These maximize comparability with human
   demonstrations and minimize injected game knowledge.
2. **Semantic actions:** engine-native commands such as select-slot, interact-with-entity, or issue-unit
   order. These improve sample efficiency but change the problem.

Action schema fields need bounds, dead zones, combination constraints, duration, and update frequency.
Illegal actions should be rejected or masked, never silently mapped to arbitrary behavior.

For multi-agent environments, use PettingZoo's Parallel API when game actors act simultaneously and AEC
when the underlying game truly alternates turns. Do not convert between them if reward timing changes.

## 10. Reset and checkpoint model

`reset(seed, options)` selects a **task instance**, not merely “press restart.”

```yaml
task: skate3.kickflip_gap.v1
checkpoint: approach-west-03
seed: 8137
randomization:
  spawn_offset_m: [-0.5, 0.5]
  speed_mps: [6.0, 8.0]
  stance: [regular, goofy]
```

Reset sequence:

1. pause or quarantine input;
2. restore checkpoint or invoke game-native constructor;
3. apply seed and domain randomization through approved setters;
4. clear event ledger and action state;
5. advance settling ticks if required;
6. sample and compare a state fingerprint;
7. begin a new episode epoch;
8. return initial observation and reset diagnostics.

A reset is not successful until verification passes. Pixel-only backends may use perceptual fingerprints,
but semantic backends should check exact or tolerance-bounded state.

Checkpoints derived from retail game memory or saves remain local. The distributable bundle includes a
recipe and expected hash, not the file.

## 11. Gymnasium semantics

The generated wrapper follows the current five-return API:

```python
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(action)
```

- `terminated=True`: a task-owned terminal MDP condition such as success, death, or an explicitly terminal
  failure.
- `truncated=True`: time limit, process crash, bridge timeout, invalid checkpoint, manual interruption, or
  infrastructure failure.

Conflating these causes corrupts bootstrapping targets. Typed terminal/truncation reasons belong in `info`,
and final observations must be retained under vector autoreset.

## 12. Vector execution

Commercial games make environment stepping the bottleneck. Use three execution modes:

### Synchronous pool

Simple and deterministic. Wait for all `N` instances each step. Appropriate when instances have similar
cost or strict on-policy synchronization matters.

### Asynchronous pool

Modeled after [EnvPool](https://github.com/sail-sg/envpool): send actions with environment IDs, allow
independent workers to step, and receive the first completed batch. This prevents one slow game instance
from blocking all learners.

### Actor pool

Modeled after [Sample Factory](https://www.samplefactory.dev/): rollout actors own game processes and send
trajectory fragments to inference and learning workers. This maximizes utilization but introduces policy
lag, so policy version must be recorded with every action.

The supervisor needs:

- isolated user/save/config directories per instance;
- distinct bridge ports/pipes and GPU/window assignments;
- crash detection and bounded restart;
- checkpoint warm pools;
- CPU affinity and GPU memory accounting;
- license/store-launch constraints;
- per-instance frame, event, and policy-version metrics.

## 13. Artifact identity and provenance

Environment identity is a digest over:

- executable and critical data hashes;
- platform/store/title ID;
- backend and loader version;
- adapter source and build;
- protocol/schema versions;
- task and reward definitions;
- checkpoint recipe and local checkpoint hash;
- deterministic settings and launch flags.

Trajectories carry this digest, policy version, task ID, seed, action schema, observation schema, and reward
version. A changed game patch creates a new environment identity even when the Python package is unchanged.

## 14. Trust boundaries

```mermaid
flowchart TB
    A[Trainer process] -->|actions only| B[Environment runtime]
    B -->|typed commands| C[Thin game bridge]
    C --> D[Offline game instance]
    C -->|events/state| B
    B --> E[Training reward]
    C --> F[Append-only trace]
    F --> G[Isolated shadow evaluator]
    G --> H[Benchmark result]
```

- The policy cannot edit task, reward, or bridge code.
- The game bridge cannot report benchmark success directly.
- The training evaluator cannot modify the shadow evaluator.
- Hidden benchmark criteria are not sent through policy observations or `info`.
- Generated adapter code is reviewed and sandboxed before first execution.

## 15. What transfers from universal-modder

Useful patterns from
[universal-modder](https://github.com/rehan-remade/universal-modder):

- bounded, read-only install fingerprinting;
- engine playbooks and ranked routes;
- prefer community loaders over bespoke injection;
- decompiled output remains outside distributable source;
- the live game is an oracle;
- one vertical slice before broadening;
- backup and separate lab profiles;
- versioned journals and exact evidence;
- circuit breakers after repeated failures;
- publish-time scanning for game files and decompiler artifacts.

Required additions:

- clock and synchronization probes;
- reset quality measurement;
- action/observation schema generation;
- event ledger and reward DSL;
- determinism and replay tests;
- vector-process supervision;
- policy-facing privilege classification;
- benchmark-owned shadow evaluators;
- trajectory and artifact identity.

