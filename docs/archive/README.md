# VidyaGym

## Agent-built learning environments from games you own

**Status:** research and architecture proposal, September 30, 2026.

The name uses “vidya,” internet slang for video games, to distinguish the project from existing packages
while keeping the Gymnasium-style environment goal recognizable.

VidyaGym is a proposed Python library and CLI in which an engineering agent inspects an installed game, selects the
best available instrumentation route, and produces a versioned
[Gymnasium](https://gymnasium.farama.org/api/env/) or
[PettingZoo](https://pettingzoo.farama.org/) learning environment. The output is not only a Python wrapper.
It includes the game-side bridge, observations, actions, tasks, rewards, reset/checkpoint logic, tests,
provenance, and evidence that the implementation matches the game.

The idea is feasible, but not as a magical “arbitrary game to perfect RL environment” compiler.

- **Broad automation is realistic:** detect the engine and game version, rank integration routes, scaffold
  adapters, search memory or reflection data, generate a bridge, exercise it, and package the result.
- **A minimum environment is nearly universal:** pixels plus keyboard/controller input can wrap most
  offline games.
- **A useful training environment is not universal:** semantic state, exact rewards, deterministic resets,
  frame barriers, headless execution, and high throughput require game- or engine-specific work.
- **Reward meaning cannot be inferred reliably from pixels alone.** The Builder must generate hypotheses,
  test them against independent evidence, and leave unresolved semantics for human review.
- **Commercial games will often run at tens or hundreds of environment steps per second per machine, not
  millions.** Static recompilations, open engines, native training builds, and many parallel instances are
  the routes to serious throughput.

The closest precedent is
[universal-modder](https://github.com/rehan-remade/universal-modder): it turns the messy workflow of
modding an owned game into engine detection, route selection, reverse engineering, in-game validation, and
safe packaging. VidyaGym reuses that *workflow pattern* but changes the acceptance criterion. A mod is done
when a feature works in the game. A learning environment is done only when `reset()` and `step()` have
defined semantics, observations and rewards are synchronized, tests reject stale or exploitable signals,
and exact artifacts can be reproduced.

The Builder consumes universal-modder as a pinned repository dependency rather than copying its files. One
immutable revision supplies selected skills, engine playbooks, read-only field-note knowledge, and the
`um` CLI. Builder commands fetch and verify that revision once in a shared cache; `vidyagym deps sync` is
only an optional prefetch for CI or offline use. Existing bundles and training runs never fetch it or
require an agent.

## The core proposal

The system has two planes:

1. **Builder control plane:** an agent performs recon, chooses a capability tier, builds an adapter,
   discovers semantic signals, proposes tasks and rewards, runs differential tests, and emits an evidence
   report.
2. **Environment data plane:** a small deterministic runtime owns launch, reset, action injection, tick
   advancement, observation capture, reward/event accounting, termination, recording, and process cleanup.

Every generated environment is a content-addressed **Environment Bundle**:

```text
<game>-<version>-<task>/
├── manifest.yaml             # game hashes, route, capabilities, provenance
├── spaces.yaml               # observation/action contracts
├── tasks/*.yaml              # initial state, goal, horizon, evaluator
├── rewards/*.yaml            # event terms, weights, invariants
├── adapter/                  # game-, engine-, emulator-, or recomp-side code
├── env/                      # Gymnasium/PettingZoo package
├── checkpoints/manifest.json # user-created states; no retail files in source control
├── tests/                    # contract, synchronization, reset, oracle, exploit tests
└── EVIDENCE.md               # what is proven, inferred, fragile, or unresolved
```

The bundle references a user-owned installation by hash and ships no game executable, ROM, extracted asset,
or decompiled source.

## Capability ladder

The Builder chooses the highest trustworthy tier it can safely reach:

| Tier | Integration | Typical observations | Reset | Best use |
|---|---|---|---|---|
| 0 | Window capture + OS input | pixels, audio, OCR | menu/save automation | demonstrations, evaluation, slow prototypes |
| 1 | Vision plus external telemetry | pixels + logs/OCR/accessibility | scripted restart | games with useful logs or spectator APIs |
| 2 | Emulator/process memory | pixels + RAM variables | savestate/checkpoint | console and native games with stable memory maps |
| 3 | Loader/mod/plugin bridge | reflected semantic state + events | in-game task reset | Unity, Unreal, Minecraft, Source, moddable games |
| 4 | Engine/source/recomp integration | direct state, exact clock, events | snapshot or state constructor | static recompilations, open engines, source ports |
| 5 | Training-native build | batched/headless state tensors | vectorized constructor | maximum throughput and reproducibility |

Tier 0 has the widest coverage and the weakest learning semantics. Tier 4 or 5 has the narrowest coverage
and the strongest control. The architecture must preserve this distinction instead of calling every
wrapper equivalent.

## Principal findings

### 1. Stable-Retro is the best small-scale template

[Stable-Retro](https://github.com/Farama-Foundation/stable-retro) already captures the right decomposition
for supported emulated systems: game/ROM identity, memory variables, starting savestates, reward expressions,
and episode conditions. VidyaGym generalizes that integration model to modern emulator APIs, mod
loaders, native bridges, and recompilations.

### 2. OpenAI Universe is the warning

[OpenAI Universe](https://github.com/openai/universe) made arbitrary applications look like Gym
environments through VNC pixels and input. It was deprecated in favor of Retro. Its environments were
real-time, asynchronous, latency-sensitive, and often depended on unreliable screen-based state detection.
VidyaGym must offer a pixel fallback but treat a synchronized tick barrier and semantic telemetry as major
capabilities, not optional polish.

### 3. NVIDIA NitroGen is the closest universal control-plane precedent

[NitroGen](https://github.com/MineDojo/NitroGen) is NVIDIA's open foundation model for generalist gaming
agents. Its universal simulator wraps Windows games with a Gymnasium-style pixel/gamepad interface and
controls simulation frame-by-frame by intercepting the system clock. This is much closer than Universe to
the proposed Tier-0 runtime: exact executable selection, DX frame capture, virtual gamepad actions, and
pause/step behavior across commercial titles without game-code changes.

The boundary is equally important. NitroGen's released `game_gym` provides action execution and game
pause/step, not arbitrary task reset, semantic observations, reward discovery, termination, or independent
validation. The paper's 30 tasks across 10 games use defined start/goal states and human success evaluation.
VidyaGym should reuse or adapt this mechanical substrate, then add the semantic and certification layers.

### 4. Engine-native RL packages show the correct separation

[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents), Unreal
[Learning Agents](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Plugins/LearningAgents),
and [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents) independently separate:

- observation specification and collection;
- action specification and application;
- reward and completion logic;
- episode reset;
- batched communication with an external trainer.

VidyaGym should generate these engine-side roles where possible and map them into one backend-neutral
protocol.

### 5. The requested games span four different integration classes

- **Minecraft Java:** a mature mod bridge is the obvious route. MCio already demonstrates Fabric,
  Gymnasium, ZeroMQ, structured/RGB observations, synchronous one-tick stepping, and faster-than-real-time
  operation; Malmo, MineRL, MineStudio, and CraftGround cover complementary task/data/runtime designs.
- **MW2 (2009):** IW4x/GSC offers a practical offline semantic bridge; the Rust
  [IW4L](https://github.com/vladtrc/iw4L) runtime is a higher-control route if available and legally used
  with the owner's files. Modern MW2 multiplayer is protected by Ricochet and is out of scope.
- **Skate 3:** RPCS3 plus memory discovery is a workable prototype route. The
  [Skate 3 static recompilation](https://github.com/mchughalex/skate3recomp) or
  [Rust/Bevy skating engine](https://github.com/SK8-ENGINE/skate-3-rust-engine) is a much better long-term
  backend because it can expose exact state and clock control.
- **Elden Ring:** EldenGym already combines a Gymnasium wrapper with Siphon, a C++/gRPC memory/input/capture
  backend and boss scenarios. It is the correct prototype base, but its save/title-screen reset, fragile
  version-specific signatures, nondeterminism, and single-instance expense make it an evaluation or
  fine-tuning environment rather than the first large-scale training target.

### 6. Rewards must be event sourced and separately validated

The bridge should emit typed game events such as `DamageDealt`, `TrickLanded`, `ObjectiveCaptured`,
`ItemCrafted`, `Death`, and `CheckpointReached`. A task-owned evaluator reduces those events to reward.
This is safer and easier to test than writing directly to one mutable reward number inside a hook.

Training reward and benchmark success should not be the same code path. A hidden or shadow evaluator must
check task success from independent state, traces, or replay to catch reward hacking and incorrect hooks.

## Suggested first implementation

Do not begin with “all games.” Build VidyaGym against three deliberately different vertical slices:

1. **Stable-Retro game:** prove memory search, savestate reset, reward DSL, integration tests, and vector
   execution.
2. **Minecraft/Fabric:** prove generated semantic bridge code, task initialization, event rewards,
   multi-agent support, and crash recovery.
3. **Skate 3 recomp or RPCS3:** prove modern controller actions, physics observations, trick events,
   checkpoint reset, oracle traces, and a capability upgrade from emulator to recomp backend.

Elden Ring and IW4x then validate native-loader and expensive-real-time backends. This sequence exercises
the architecture without making the hardest commercial title the critical path.

## Documents

- [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) — control plane, runtime interfaces, protocol, bundle format, and
  step semantics.
- [ENVIRONMENT_PRIMITIVES.md](ENVIRONMENT_PRIMITIVES.md) — the implemented contract: adapter, task, and
  plugin interfaces, the bridge, launchers, the generated package, and the build sandbox.
- [BRIDGE_PROTOCOL.md](BRIDGE_PROTOCOL.md) — the wire protocol every game-side bridge speaks.
- [LIBRARY_DESIGN.md](LIBRARY_DESIGN.md) — Python API, CLI, schemas, plugins, recipes, and terminology.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — concrete MVP work plan, milestones, and acceptance
  criteria.
- [AGENT_WORKFLOW.md](AGENT_WORKFLOW.md) — how an agent discovers and validates an environment.
- [AGENT_HELPERS.md](AGENT_HELPERS.md) — bugs and generic helpers, checked against what already
  exists, to make agent builds faster and cheaper; from the Slay the Spire 2 build.
- [LANDSCAPE.md](LANDSCAPE.md) — existing RL game interfaces, modding systems, emulators, and lessons.
- [CASE_STUDIES.md](CASE_STUDIES.md) — Skate 3, MW2, Minecraft, and Elden Ring feasibility analyses.
- [REWARD_AND_VALIDATION.md](REWARD_AND_VALIDATION.md) — task contracts, rewards, oracles, tests, and
  reward-hacking defenses.
- [TASK_VALIDATION.md](TASK_VALIDATION.md) — how other work proves generated tasks valid and solvable,
  and the proposed task-validity checks for `vidyagym qualify`.
- [REAL_TIME_STEPPING.md](REAL_TIME_STEPPING.md) — plan: live games, the host-side decision clock, `make(timing=...)`, bridge protocol v2.
- [REAL_TIME_RESEARCH.md](REAL_TIME_RESEARCH.md) — how prior work trains and runs agents in live games
  without freezing, and the proposed real-time stepping mode.
- [REAL_TIME_ALGORITHMS.md](REAL_TIME_ALGORITHMS.md) — pseudocode for every real-time and delay-aware
  algorithm cited, with its paper and equations.
- [SAFETY_LEGAL_AND_DISTRIBUTION.md](SAFETY_LEGAL_AND_DISTRIBUTION.md) — offline boundary, anti-cheat,
  provenance, ownership, and packaging.
- [ROADMAP.md](ROADMAP.md) — phased implementation and evaluation plan.
- [SOURCES.md](SOURCES.md) — curated primary resources and annotated links.

## Relationship to the surrounding research

The workspace's existing
[LLM-generated environment survey](../LLM_GENERATED_LEARNING_ENVIRONMENTS_SURVEY.md) asks how agents can
generate new executable worlds and curricula. VidyaGym addresses a different substrate: converting an
already-existing game into a trustworthy learning interface. The two can compose:

1. VidyaGym creates a verified base environment.
2. An environment-design agent generates tasks, checkpoints, scenarios, wrappers, or curricula within it.
3. The original game-owned shadow evaluator remains immutable.

That composition is more defensible than allowing the same model to invent the game bridge, reward, and
success judge with no independent oracle.

