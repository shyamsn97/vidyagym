# Generated Environment Primitives

## Status

This document defines the proposed extension API that VidyaGym's agent skills should generate. It is a
design target, not a description of the current implementation. The current runtime still exposes
`Clock`, `Actuator`, `Sensor`, `EventSource`, `ResetStrategy`, `Session`, and `BackendDriver`; those
interfaces should be collapsed during the next runtime refactor.

The first release targets one output format: a local
[Gymnasium](https://gymnasium.farama.org/api/env/) environment. Exporters for other environment or
training frameworks are explicitly deferred.

## Current implementation status

This design has **not** been implemented yet.

The repository already has useful foundations:

- `vidyagym.make()` and a shared Gymnasium façade;
- entry-point adapter discovery;
- a deterministic dummy adapter;
- behavioral qualification checks;
- first-party environment-authoring skills.

However, the runtime and dummy adapter still use the previous object graph:

```text
AdapterBuild
└── BackendDriver
    └── Session
        ├── Clock
        ├── Actuator
        ├── Sensor(s)
        ├── EventSource
        └── ResetStrategy
```

`TaskEvaluator` is also returned inside `AdapterBuild`. The migration described at the end of this
document is required before generated adapters can target the smaller API.

## Decision

Generated integrations have three required Python primitives:

1. `GameAdapter` communicates with one running game instance.
2. `Task` defines starting conditions, reward, and successful termination.
3. `AdapterPlugin` registers adapters and tasks with VidyaGym.

VidyaGym owns the concrete `gymnasium.Env`. A generated package does not implement another Gym wrapper.
The library combines a `GameAdapter` and `Task`, validates their results, and exposes the standard
Gymnasium API through `vidyagym.make()`.

A game-side bridge is a generated artifact when the selected integration route needs one, but it is not a
separate Python protocol. It is an implementation detail of `GameAdapter`.

```mermaid
flowchart LR
    subgraph Owned["User-owned installation"]
        Game["Game process"]
    end

    subgraph Generated["Generated adapter package"]
        Bridge["Optional game-side bridge"]
        Adapter["GameAdapter"]
        Task["Task(s)"]
        Plugin["AdapterPlugin"]
        Evidence["Tests and qualification evidence"]
    end

    subgraph Core["VidyaGym core — not generated"]
        Registry["Plugin registry"]
        Env["VidyaGymEnv"]
        Qualifier["Qualification runner"]
    end

    User["Gymnasium user or trainer"]

    Game <--> Bridge
    Bridge <--> Adapter
    Game -. "direct API route" .-> Adapter
    Plugin --> Adapter
    Plugin --> Task
    Registry --> Plugin
    Env --> Adapter
    Env --> Task
    Qualifier --> Adapter
    Qualifier --> Task
    Qualifier --> Evidence
    User --> Env
```

## Why this is the minimum useful boundary

The generated interface should be easy for an engineering agent to implement correctly. Requiring every
integration to decompose itself into a clock, actuator, sensors, event source, reset strategy, session,
and backend driver adds ceremony without guaranteeing correct behavior. Real bridges commonly perform an
action, advance the game, collect events, and capture an observation in one atomic request. Splitting that
transaction into interchangeable objects makes the generated adapter harder to understand and can make
ordering less safe.

VidyaGym still needs stronger semantics than accepting an arbitrary `gymnasium.Env`. In particular, it
must be able to qualify:

- action-to-observation ordering;
- tick or frame bounds when the backend exposes them;
- ordered event delivery;
- reset identity and reproducibility;
- task reward and termination independently from transport;
- crashes and time limits as distinct from task success.

Those guarantees belong in result models, qualification checks, and observable behavior—not in a required
class decomposition.

## Primitive 1: `GameAdapter`

`GameAdapter` owns one isolated game session. It may launch a game, connect to an existing process, speak
to a mod, drive an emulator, or use pixels and operating-system input. Those choices are private to the
adapter.

The required interface is intentionally Gym-like:

```python
class GameAdapter(Protocol):
    observation_space: gym.Space
    action_space: gym.Space

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> ResetResult: ...

    def step(self, action: Any) -> Transition: ...

    def close(self) -> None: ...
```

### Adapter responsibilities

The adapter must:

- lazily launch or connect during `reset()` if necessary;
- reject actions outside `action_space`;
- apply exactly one environment action per `step()` call;
- return the observation associated with that completed action;
- include synchronization and event evidence that the backend can provide;
- restore or construct the state requested by `reset(options=...)`;
- release processes, sockets, temporary files, and input devices idempotently in `close()`.

The adapter does not calculate training reward or decide task success.

### Canonical spaces

An adapter exposes one selected observation profile and one selected action profile at a time. Adapter
configuration chooses those profiles before the environment is created. For the first release, tasks
sharing an adapter are expected to use the selected canonical spaces.

If two tasks require incompatible spaces, they should use different profiles or separate registered
environment IDs. VidyaGym should not introduce a general space-transformation framework until real
adapters demonstrate the need.

## Primitive 2: `Task`

A `Task` turns game transitions into an episodic objective. Keeping it separate allows one installed game
bridge to support many tasks without duplicating transport and reset code.

```python
class Task(Protocol):
    id: str
    max_steps: int | None

    def reset_options(self, seed: int | None = None) -> dict[str, Any]: ...

    def begin(self, initial: ResetResult) -> None: ...

    def evaluate(self, transition: Transition) -> TaskResult: ...
```

### Task responsibilities

The task must:

- describe the requested starting state through `reset_options()`;
- initialize episode-local evaluator state in `begin()`;
- compute reward from the bounded transition;
- declare successful, failed, or otherwise task-defined termination;
- expose useful task metrics without controlling the game transport.

The task does not launch the game, inject input, capture observations, or close the adapter.

`reset_options()` is intentionally data rather than an adapter callback. The adapter interprets the
request using its integration route. This keeps task definitions testable and prevents evaluators from
reaching around the adapter contract.

## Primitive 3: `AdapterPlugin`

An `AdapterPlugin` is a side-effect-free factory discovered through the `vidyagym.adapters` Python entry
point group.

```python
class AdapterPlugin(Protocol):
    descriptor: AdapterDescriptor

    def create_adapter(self, config: AdapterConfig) -> GameAdapter: ...

    def create_task(self, task_id: str) -> Task: ...
```

Importing or discovering a plugin must not launch a game, connect to a process, install a mod, or inspect
the user's filesystem. Side effects begin only when the environment is reset.

The descriptor declares stable metadata such as:

- adapter ID and package version;
- supported game versions;
- available tasks;
- observation and action profiles;
- clock, reset, event, headless, and throughput capabilities.

Capabilities are metadata and qualification claims. They do not require separate runtime component
objects.

## Result models

The models below show the required meaning. Exact typing and serialization details may evolve during the
runtime refactor.

### Reset result

```python
@dataclass(frozen=True)
class ResetResult:
    observation: Any
    info: dict[str, Any]
    tick: TickToken | None = None
    fingerprint: str | None = None
```

- `observation` must belong to the adapter's observation space.
- `tick` identifies the stable game instant when the backend exposes one.
- `fingerprint` identifies task-relevant reset state and supports reproducibility checks.
- `info` carries non-space diagnostics intended for users and qualification.

### Transition

```python
@dataclass(frozen=True)
class Transition:
    observation: Any
    events: tuple[GameEvent, ...] = ()
    tick_start: int | None = None
    tick_end: int | None = None
    action_seq: int | None = None
    info: dict[str, Any] = field(default_factory=dict)
```

- `observation` is captured after the action represented by this transition.
- `events` are ordered and bounded to the transition.
- tick fields describe the interval when the backend can provide meaningful ticks.
- `action_seq` allows the runtime to reject stale or duplicated responses.
- unavailable evidence is represented explicitly with `None`; adapters must not invent precision.

### Task result

```python
@dataclass(frozen=True)
class TaskResult:
    reward: float
    terminated: bool
    info: dict[str, Any] = field(default_factory=dict)
```

`terminated` means the task reached a terminal condition. VidyaGym owns `truncated`, which covers runtime
limits and recoverable interruptions that end an episode without satisfying a task terminal condition.

## Gymnasium composition

`VidyaGymEnv` is library code and is not regenerated for each game.

Reset composition:

```text
task.reset_options(seed)
    → adapter.reset(seed, options)
    → validate observation and reset evidence
    → task.begin(reset_result)
    → return (observation, info)
```

Step composition:

```text
adapter.step(action)
    → validate observation, action sequence, ticks, and events
    → task.evaluate(transition)
    → apply runtime time limit and health policy
    → return (observation, reward, terminated, truncated, info)
```

The complete call sequence is:

```mermaid
sequenceDiagram
    participant User as Gymnasium user
    participant Env as VidyaGymEnv
    participant Task
    participant Adapter as GameAdapter
    participant Game as Game / bridge

    User->>Env: reset(seed)
    Env->>Task: reset_options(seed)
    Task-->>Env: reset options
    Env->>Adapter: reset(seed, options)
    Adapter->>Game: launch/connect and restore state
    Game-->>Adapter: initial state and evidence
    Adapter-->>Env: ResetResult
    Env->>Env: validate observation/reset evidence
    Env->>Task: begin(reset_result)
    Env-->>User: observation, info

    User->>Env: step(action)
    Env->>Adapter: step(action)
    Adapter->>Game: apply action and advance
    Game-->>Adapter: state, events, timing evidence
    Adapter-->>Env: Transition
    Env->>Env: validate space/order/ticks/events
    Env->>Task: evaluate(transition)
    Task-->>Env: TaskResult
    Env->>Env: apply time-limit and health policy
    Env-->>User: observation, reward, terminated, truncated, info
```

The public user experience remains ordinary Gymnasium:

```python
import vidyagym

env = vidyagym.make("minecraft/survive-night")
observation, info = env.reset(seed=42)

observation, reward, terminated, truncated, info = env.step(action)
env.close()
```

Runtime execution does not require an LLM. The engineering agent is used to generate and qualify the
plugin package; installed environments are normal deterministic Python software.

## Generated package

The agent should normally produce a separately installable package:

```text
vidyagym-minecraft/
├── pyproject.toml
├── src/
│   └── vidyagym_minecraft/
│       ├── __init__.py
│       ├── adapter.py
│       ├── tasks.py
│       ├── plugin.py
│       └── bridge/
├── tests/
│   ├── test_contract.py
│   ├── test_reset.py
│   ├── test_step.py
│   └── test_rewards.py
├── vidyagym.yaml
└── README.md
```

The ownership of those files is:

```mermaid
flowchart TD
    Package["Generated adapter package"]

    Package --> Packaging["pyproject.toml<br/>dependency and entry-point metadata"]
    Package --> Source["Python source"]
    Source --> AdapterFile["adapter.py<br/>one GameAdapter"]
    Source --> TasksFile["tasks.py<br/>one or more Tasks"]
    Source --> PluginFile["plugin.py<br/>one AdapterPlugin"]
    Source --> BridgeDir["bridge/<br/>only when the route needs it"]

    Package --> Tests["tests/"]
    Tests --> ContractTest["space and API contract"]
    Tests --> ResetTest["reset and reproducibility"]
    Tests --> StepTest["action/observation synchronization"]
    Tests --> RewardTest["reward and termination replay"]

    Package --> Manifest["vidyagym.yaml<br/>game compatibility and capabilities"]
    Package --> Readme["README.md<br/>installation and usage"]
```

`bridge/` contains Fabric, BepInEx, emulator scripts, native code, launch configuration, or other
game-side material only when the selected route requires it. Retail binaries, extracted assets,
credentials, saves containing restricted data, and user-owned game files must not be packaged.

The package registers its plugin through `pyproject.toml`:

```toml
[project.entry-points."vidyagym.adapters"]
minecraft = "vidyagym_minecraft.plugin:plugin"
```

After installation, the environment is discoverable without changing VidyaGym core.

## What the agent skills generate

Given a request such as:

> I installed Minecraft on my Mac. Make a cool learning environment.

the skill workflow should:

1. inspect the installation and current mod ecosystem;
2. choose the least invasive route that satisfies the task;
3. generate or reuse the necessary game-side bridge;
4. generate one `GameAdapter`;
5. generate at least one `Task`;
6. generate the plugin metadata and entry point;
7. exercise a vertical slice of reset, action, observation, and close;
8. run qualification and retain evidence;
9. install the generated package locally;
10. demonstrate `vidyagym.make()` with a real rollout.

```mermaid
flowchart TD
    Prompt["Plain-English request"] --> Recon["Inspect game and ecosystem"]
    Recon --> Route["Choose integration route"]
    Route --> NeedsBridge{"Does the route need<br/>game-side code?"}
    NeedsBridge -- Yes --> BuildBridge["Generate and install bridge/mod"]
    NeedsBridge -- No --> Direct["Use existing API/emulator/input route"]
    BuildBridge --> Slice["Prove launch → reset → action → observation → close"]
    Direct --> Slice
    Slice --> Generate["Generate GameAdapter + Task + AdapterPlugin"]
    Generate --> Tests["Generate contract and behavioral tests"]
    Tests --> Qualify["Run VidyaGym qualification"]
    Qualify -- Fails --> Diagnose["Use evidence to repair the route or implementation"]
    Diagnose --> Slice
    Qualify -- Passes --> Install["Install adapter package"]
    Install --> Demo["Run vidyagym.make() rollout"]
```

The workflow should infer safe defaults and perform discovery before asking questions. It should interrupt
the user only for missing information or choices that cannot be safely inferred, such as selecting between
incompatible game installations or approving a privileged installation step.

## Qualification boundary

Qualification enforces behavior rather than internal architecture. A simple adapter implemented in one
class and a complex adapter composed from many private services face the same checks.

At minimum, qualification should verify:

- observations and actions conform to their declared spaces;
- reset returns a usable initial observation;
- repeated seeded resets satisfy the declared reproducibility level;
- one action produces one fresh transition;
- available tick and action sequence evidence is monotonic;
- transition events are ordered and bounded;
- reward replay through the task evaluator is stable;
- task termination is distinct from runtime truncation;
- `close()` is idempotent and leaves no owned process or input held.

Exact-tick, lossless-event, headless, and faster-than-real-time checks run only when the descriptor claims
those capabilities.

## Internal composition remains allowed

Complex adapters may privately define clocks, sensors, actuators, reset strategies, process supervisors,
or event buffers. VidyaGym may also retain reusable helper implementations for adapter authors. They are
not required extension interfaces and should not appear in the minimal generated package unless the
integration genuinely benefits from them.

The public rule is:

> Generate the smallest adapter that can prove correct `reset()` and `step()` behavior.

## Explicit non-goals for the first release

The first release does not generate:

- OpenEnv, OpenReward, Verifiers, NeMo Gym, or other framework variants;
- trainer-specific launchers or algorithm configuration;
- network services merely to wrap a local adapter;
- a generic publishing system for mods or game assets;
- interchangeable component graphs for clocks, sensors, or actuators;
- game-specific code inside VidyaGym core.

Other formats can later be implemented as adapters around the canonical Gymnasium environment. They
should not complicate the game integration contract before there is demonstrated demand.

## Migration from the current implementation

The runtime refactor should:

1. introduce `GameAdapter`, `Task`, `ResetResult`, `Transition`, and `TaskResult`;
2. change `AdapterPlugin.create()` into explicit adapter and task factories;
3. update `VidyaGymEnv` to compose those two objects;
4. rewrite the dummy adapter as one small `GameAdapter`;
5. preserve the existing seeded qualification faults as behavioral tests;
6. move reusable clock, sensor, actuator, event, and reset implementations to private helpers or remove
   them until a real adapter needs them;
7. add a test proving a complete adapter can be implemented in one small class;
8. update the first-party generation skills to target this contract.

The migration is complete when existing qualification behavior remains covered while generated plugin
authors no longer need to implement the previous nine-protocol object graph.
