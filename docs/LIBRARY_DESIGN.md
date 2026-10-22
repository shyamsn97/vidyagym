# VidyaGym Library and CLI Design

## 1. Product model

VidyaGym is a Python library and CLI for turning an owned, offline game into a qualified learning
environment. It has two deliberately separate parts:

1. **Builder:** an agent-assisted engineering workflow that investigates a game, writes or adapts an
   integration, runs experiments, and packages evidence.
2. **Runtime:** deterministic code used by training jobs. It launches the game, applies actions, advances
   time, captures observations, evaluates events and rewards, resets episodes, and recovers processes.

The Builder may use Claude Code, Cursor, another coding agent, or a human. The runtime never requires an
LLM. A bundle is promoted only by executable qualification tests, not by an agent saying that it works.

Universal-modder is a pinned build-time resource pack for the Builder: it supplies reconnaissance and
reverse-engineering skills, engine playbooks, field-note knowledge, and the `um` CLI. It should not be a
runtime dependency or package skeleton. VidyaGym needs stricter contracts for synchronized steps, resets,
rewards, evidence, and long-running process supervision, so the core remains a separate Python package.

## 2. Vocabulary

Use these terms consistently in APIs and documentation:

- **VidyaGym:** the top-level Python package and `vidyagym` CLI.
- **EnvironmentBuilder:** the public Python service that coordinates creation and qualification.
- **Builder:** the agent-assisted workflow behind `EnvironmentBuilder`.
- **Agent backend:** a Claude Code, Cursor, manual, or future implementation used by the Builder.
- **Game Adapter:** executable integration for one game or game family.
- **Game Recipe:** versioned instructions and declarations used to build and maintain a Game Adapter.
- **Task Recipe:** initial state, goal, observations, reward, termination, and reset for one learning task.
- **Environment Bundle:** immutable packaged adapter, task, contracts, tests, provenance, and evidence.
- **Capability Evidence:** machine-readable proof supporting one claimed capability on one game build.
- **Route:** the technical integration method, such as pixels/input, emulator memory, mod loader, plugin,
  static recompilation, or source integration.
- **Profile:** a named action or observation contract, such as `physical-controller`,
  `structured-visible`, or `privileged-training`.

“Recipe” describes declarative engineering knowledge. “Adapter” describes executable integration code.
Keeping them distinct allows one adapter to support many tasks and lets recipes evolve without pretending
that YAML alone can reverse engineer a game.

## 3. User experience

### 3.1 Install and inspect

```bash
uv add vidyagym
vidyagym doctor
vidyagym games list
vidyagym inspect "/Games/ELDEN RING/Game/eldenring.exe"
```

`inspect` is read-only. It reports executable hashes, likely engine, matching recipes, available routes,
anti-cheat or online-safety concerns, and missing tools.

### 3.2 Build a game integration

```bash
vidyagym build game "Elden Ring" \
  --install "/Games/ELDEN RING/Game" \
  --agent claude-code \
  --offline-only
```

This creates a workspace, proposes routes, performs approved experiments, writes a Game Adapter, and emits
a draft bundle. Native injection, process writes, executable patching, or installation changes require
explicit policy approval. A failed build is a normal result and includes the evidence gathered.

### 3.3 Build a task

```bash
vidyagym build task elden-ring "Defeat Tree Sentinel" \
  --observation-profile structured-visible \
  --action-profile physical-controller
```

Task creation should reuse a qualified Game Adapter. It should not repeat game reverse engineering unless
the requested task exposes a missing capability.

### 3.4 Qualify and run

```bash
vidyagym qualify elden-ring/defeat-tree-sentinel
vidyagym bundle show elden-ring/defeat-tree-sentinel
vidyagym run elden-ring/defeat-tree-sentinel --episodes 3 --render
```

Python training code remains ordinary Gymnasium code:

```python
import vidyagym

env = vidyagym.make(
    "elden-ring",
    task="defeat-tree-sentinel",
    observation_profile="structured-visible",
)

observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

The Builder API supports notebooks and automation:

```python
from vidyagym import EnvironmentBuilder

builder = EnvironmentBuilder(agent="claude-code")
game_bundle = builder.build_game("Elden Ring", install="/Games/ELDEN RING/Game")
task_bundle = builder.build_task(game_bundle, "Defeat Tree Sentinel")
```

Builder operations should stream typed progress events and produce resumable workspaces. They are not hidden
inside `vidyagym.make()`.

## 4. Package structure

```text
vidyagym/
├── pyproject.toml
├── src/vidyagym/
│   ├── __init__.py
│   ├── api.py                    # make(), inspect(), public types
│   ├── registry.py               # adapter and agent plugin discovery
│   ├── schemas/
│   │   ├── recipe.py
│   │   ├── task.py
│   │   ├── capability.py
│   │   ├── bundle.py
│   │   └── evidence.py
│   ├── runtime/
│   │   ├── driver.py
│   │   ├── clock.py
│   │   ├── transport.py
│   │   ├── supervisor.py
│   │   ├── trajectory.py
│   │   └── env.py
│   ├── adapters/                 # only built-in/reference adapters
│   ├── tasks/
│   ├── rewards/
│   ├── evidence/
│   ├── bundles/
│   ├── builder/
│   │   ├── service.py
│   │   ├── workspace.py
│   │   ├── planner.py
│   │   ├── experiments.py
│   │   ├── qualification.py
│   │   └── agents/
│   └── cli/
├── recipes/
│   ├── platforms/
│   ├── engines/
│   ├── loaders/
│   ├── games/
│   └── tasks/
├── dependencies/
│   └── universal-modder.lock.toml
├── skills/                       # agent-readable route and validation playbooks
├── tests/
│   ├── contracts/
│   ├── conformance/
│   └── fixtures/
└── docs/
```

Large or toolchain-specific adapters should be separate distributions:

```text
vidyagym-elden-ring
vidyagym-minecraft
vidyagym-rpcs3
vidyagym-iw4x
```

The core package must remain importable on a machine that has none of those games or toolchains.

## 5. Technology choices

- Python 3.11 or newer.
- Pydantic v2 as the canonical model layer, with generated JSON Schema.
- Typer for the CLI.
- Gymnasium and PettingZoo façades; neither protocol leaks into game-side bridges.
- Python entry points for adapter and agent-backend plugins.
- Plain `subprocess` and blocking sockets for process supervision and IPC; no async runtime.
- JSON lines for control messages and raw bytes for frames
  ([bridge protocol](BRIDGE_PROTOCOL.md)); shared memory only after measurement shows a need.
- Arrow/Parquet for trajectories and offline datasets.
- `uv` for workspace and environment management.
- pytest plus protocol conformance suites.

Avoid a custom distributed scheduler in the initial package. First make one local environment correct and
recoverable, then add a local process pool, and only then integrate existing cluster systems.

## 6. Core Python contracts

The implemented contracts (`vidyagym/runtime/contracts.py`) are synchronous and deliberately small:

```python
class GameAdapter(Protocol):
    observation_space: gym.Space
    action_space: gym.Space
    def reset(self, *, seed: int | None, options: dict | None) -> ResetResult: ...
    def step(self, action: Any) -> Transition: ...
    def close(self) -> None: ...

class Task(Protocol):
    id: str
    max_steps: int | None
    def reset_options(self, seed: int | None) -> dict: ...
    def begin(self, initial: ResetResult) -> None: ...
    def evaluate(self, transition: Transition) -> TaskResult: ...

class AdapterPlugin(Protocol):
    descriptor: AdapterDescriptor
    def create_adapter(self, config: AdapterConfig) -> GameAdapter: ...
    def create_task(self, task_id: str) -> Task: ...
```

For games with a bridge, `BridgeAdapter` is the `GameAdapter`, and `SimplePlugin.from_manifest` builds
the plugin from `vidyagym.yaml`. A task owns reward and success semantics. This prevents a generic game
bridge from silently baking in one benchmark's reward.

The runtime step contract is strict:

1. validate and stage action `a_t`;
2. advance the game through a declared tick/frame interval;
3. cross a game-thread or emulator barrier;
4. capture observations tagged with the resulting tick token;
5. drain game events for exactly that interval;
6. evaluate reward, termination, and truncation;
7. return a trace identifier in `info`.

If the backend cannot prove that order, it must declare weaker asynchronous timing instead of claiming
lock-step capability.

## 7. Recipes and schemas

Pydantic models are canonical. YAML is a reviewable serialization, not an alternate source of truth.
Recipes use versioned, Kubernetes-like documents:

```yaml
apiVersion: vidyagym.ai/v1alpha1
kind: GameRecipe
metadata:
  id: elden-ring
  version: 1.0.0
extends:
  - platform/windows-native
  - engine/fromsoftware-dantelion
  - loader/modengine2
spec:
  detection:
    executables: [eldenring.exe]
  supportedBuilds:
    - executableSha256: "<pinned hash>"
  routeCandidates:
    - id: siphon-native
      adapter: vidyagym_elden_ring:SiphonAdapter
  launch: {}
  sensors: []
  actions: []
  events: []
  resetStrategies: []
  safety:
    offlineOnly: true
    forbiddenProcesses: [start_protected_game.exe]
  qualification: []
```

Other document kinds are `TaskRecipe`, `CapabilityEvidence`, and `EnvironmentBundle`. Unknown fields fail
validation by default. Schema migrations are explicit and never happen silently inside a training run.

Recipe inheritance is deterministic:

- parents are resolved by immutable identifier and version;
- maps merge only where the schema permits it;
- lists replace by default, with explicit keyed merge operations;
- the fully resolved recipe is embedded in the bundle;
- no network lookup occurs while an environment is running.

## 8. Plugin model

Python entry points keep heavyweight adapters and agent integrations outside core:

```toml
[project.entry-points."vidyagym.adapters"]
elden_ring = "vidyagym_elden_ring:EldenRingAdapter"

[project.entry-points."vidyagym.agent_backends"]
claude_code = "vidyagym_claude:ClaudeCodeBackend"
```

Every adapter plugin declares:

- supported core protocol range;
- game/build detection rules;
- supplied capabilities and profiles;
- required local tools and permissions;
- qualification test factories;
- distribution and safety constraints.

Loading a plugin must not launch a game, inspect unrelated processes, or mutate an installation.

## 9. Builder workspace

The Builder uses an auditable workspace rather than allowing an agent to make unconstrained changes:

```text
.vidyagym/workspaces/<build-id>/
├── request.yaml
├── inventory/
├── hypotheses/
├── experiments/
├── generated/
├── qualification/
├── approvals.jsonl
├── transcript.jsonl
└── result.yaml
```

Each experiment declares its inputs, expected observations, timeout, allowed process/file scope, and cleanup
procedure. Results are immutable records. Agent context can be compacted from those records without making
the conversation transcript the only source of provenance.

The Builder loads focused skills for an engine or route, following universal-modder's strongest pattern.
Examples include Unity/BepInEx reflection, Fabric events, MAME memory search, native game-thread barriers,
reset construction, and reward-oracle validation.

## 10. Pinned universal-modder dependency

VidyaGym should consume the universal-modder repository without copying its files or tracking a mutable
branch. The repository is an immutable Builder resource pack pinned by full commit SHA:

```toml
# dependencies/universal-modder.lock.toml

[universal_modder]
repository = "https://github.com/rehan-remade/universal-modder.git"
revision = "<full 40-character commit SHA>"
version = "0.2.0"
archiveSha256 = "<verified archive digest>"

skills = [
  "skills/mod-any-game",
  "skills/game-recon",
  "skills/reverse-engineering",
  "skills/game-automation",
  "skills/share-field-notes",
]

knowledge = "knowledge"
cli = "bin/um"
license = "LICENSE"
```

The pinned checkout supplies three different Builder inputs:

- selected skills and engine references teach the agent how to inspect and modify games;
- `knowledge/` is searched as untrusted prior art that must be requalified;
- `bin/um` provides `scan`, `backup`, `win`, `publish check`, and `kb`.

Asset generation, sprite processing, Blender rendering, and showcase-video tooling are not loaded unless a
specific task requests them.

### 10.1 Resolution and cache behavior

Builder operations resolve dependencies automatically:

```text
vidyagym build ...
  → read dependency lock
  → check shared cache by repository + commit
  → verify the cached digest
  → download and extract atomically only when missing
  → expose selected skills, knowledge, and pinned `bin/um`
```

The default cache is:

```text
~/.cache/vidyagym/dependencies/
└── universal-modder/
    └── <commit-sha>/
```

The cache is shared across projects. A dependency is downloaded again only when the pinned revision
changes, the cache is removed, or verification fails. Concurrent builders use a filesystem lock and an
atomic rename so they cannot observe a partial extraction.

`vidyagym deps sync` is an optional prefetch command for CI images, offline preparation, and managed labs.
Ordinary users do not run it after installation or before every build. Supporting commands are:

```text
vidyagym deps status
vidyagym deps sync [--offline]
vidyagym deps clean --revision <sha>
```

`--offline` forbids network access and fails with the exact missing dependency and prefetch instruction.
`vidyagym.make()`, qualification of an already-built bundle, and training runs never resolve or download
Builder dependencies.

### 10.2 Why this is not a normal Python dependency

Installing `universal-modder` as a Python package supplies `um/`, but its top-level skills, engine
references, knowledge, and examples are not guaranteed Python package resources. VidyaGym therefore
fetches the source archive at the pinned commit and invokes `<checkout>/bin/um`; it does not discover files
inside uv or pip implementation caches.

A local checkout or git submodule may override the cache for VidyaGym contributors, but released behavior
is defined by the lock manifest and verified archive. Branch names and marketplace “latest” installs are
never sufficient for a reproducible build.

### 10.3 Provenance

Every build workspace records the resolved dependency before experiments begin. Every resulting
Environment Bundle carries enough provenance to identify the exact Builder inputs:

```yaml
builderDependencies:
  universalModder:
    repository: https://github.com/rehan-remade/universal-modder.git
    revision: "<commit SHA>"
    archiveSha256: "<digest>"
    skillDigests:
      gameRecon: "<digest>"
      reverseEngineering: "<digest>"
```

The bundle does not embed universal-modder or require it at rollout time. It records its provenance because
different skill or knowledge versions may produce different adapters even when runtime code is unchanged.
VidyaGym retains universal-modder's MIT license and attribution alongside the cached source and any
redistributed derivative material.

## 11. “Defeat Tree Sentinel” end to end

For this request:

```bash
vidyagym build task elden-ring "Defeat Tree Sentinel"
```

the Builder should:

1. resolve and verify a qualified Elden Ring Game Adapter;
2. refuse protected/online launch paths and verify the executable hash;
3. choose a dedicated lab save and ModEngine2/EMEVD scenario setup;
4. identify authoritative encounter readiness and boss/player state signals;
5. declare physical controller actions and a visible structured observation profile;
6. define event-sourced reward terms without editing player or boss combat values;
7. implement victory, death, disengagement, timeout, and crash outcomes;
8. test reset leakage across inventory, AI state, position, health, encounter flags, and RNG-sensitive state;
9. compare the training evaluator with an independent shadow evaluator;
10. package only adapter code, recipes, tests, hashes, and provenance—not game assets or saves that cannot
    be redistributed.

This can be substantially automated after the Elden Ring adapter exists. Creating that first trustworthy
adapter remains an engineering project, not a prompt-only operation.

