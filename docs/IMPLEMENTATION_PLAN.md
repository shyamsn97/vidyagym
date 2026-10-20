# VidyaGym Implementation Plan

## 1. Product acceptance test

The primary product is not a collection of hand-written game integrations. It is a Python library, plugin
SDK, qualification suite, CLI, and set of **VidyaGym-authored Claude Code skills** that let Claude turn an
installed game into a reusable learning environment.

The first compelling user interaction is:

> I installed Minecraft on my Mac. Make a cool learning environment.

From that request, Claude Code should:

1. discover the installed game and create an isolated lab profile;
2. load VidyaGym's workflow skill plus the relevant vendored engine/modding references;
3. choose a safe integration route;
4. create or adapt the game-side mod/bridge;
5. create a separately installable VidyaGym adapter plugin;
6. create one bounded task with reset, observations, actions, events, reward, and an independent evaluator;
7. run the vertical slice and qualification suites against the real game;
8. package and locally register a qualified Environment Bundle;
9. demonstrate the result through `vidyagym.make()`.

The completed environment must then work without Claude:

```python
import vidyagym

env = vidyagym.make(
    "minecraft",
    task="tree-to-crafting-table-v1",
    observation_profile="structured-visible",
    action_profile="physical-keyboard-mouse",
)

observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

This end-to-end request is the acceptance test for the Builder. Minecraft is the first test case, not
special logic baked into the core package.

## 2. Product boundaries

VidyaGym has three deliberately separate layers.

### 2.1 Claude Code plus VidyaGym skills: the Builder

Claude Code is the primary supported engineering agent for the first release. VidyaGym ships its own Agent
Skills that give Claude a staged workflow, exact artifact contracts, safety rules, and qualification
commands. Those skills selectively use the vendored universal-modder scanner, engine playbooks,
reverse-engineering guidance, automation tools, and field notes.

The skills are the orchestration layer. The deterministic VidyaGym CLI owns workspace state, policy checks,
schemas, experiments, qualification, and packaging. Claude writes code and proposes semantic claims; it
cannot mark its own output qualified.

The first release does **not** need a Python abstraction that launches every possible coding harness.
Users start Claude Code in a project with the VidyaGym skills installed. Other agents can be supported later
because the skills use the portable Agent Skills format and the CLI is agent-neutral.

### 2.2 Generated game integrations: mods plus adapter plugins

A generated integration normally has two executable halves:

- a game-side mod, plugin, emulator script, source patch, or native bridge;
- a Python adapter plugin that implements the VidyaGym runtime interfaces and communicates with the
  game-side component.

Large integrations are separate Python distributions, for example `vidyagym-minecraft`. They register
through Python entry points:

```toml
[project.entry-points."vidyagym.adapters"]
minecraft = "vidyagym_minecraft.plugin:MinecraftPlugin"
```

One Game Adapter supports multiple Task Recipes. Adding a new Minecraft task should not require rewriting
the Fabric bridge unless the task needs a genuinely missing capability.

### 2.3 VidyaGym runtime: no LLM

`vidyagym.make()`, training, evaluation, replay, and qualification of an existing bundle use deterministic
runtime code only. They never invoke Claude, resolve skills, or perform modding research.

## 3. Core ownership model

The core package owns:

- public schemas for Game Recipes, Task Recipes, capabilities, evidence, events, bundles, and profiles;
- backend-neutral runtime protocols;
- adapter plugin discovery and compatibility negotiation;
- the strict step transaction;
- Gymnasium first and PettingZoo later;
- process supervision, transport, tracing, and crash recovery;
- qualification and adapter conformance tests;
- Builder workspace and experiment records;
- the `vidyagym` CLI;
- VidyaGym-authored skills and curated vendored resources.

A generated adapter plugin owns:

- supported game/build detection;
- game-side mod/bridge source and build instructions;
- launch and connection logic;
- clock/barrier, actuator, sensors, event source, and reset strategy implementations;
- game-specific profiles;
- adapter-specific qualification factories;
- installation, removal, safety, and distribution constraints.

A Task Recipe owns:

- initial-state family and checkpoint recipe;
- policy-visible goal;
- observation and action profiles;
- training reward;
- success and terminal failure semantics;
- horizon and truncation policy;
- independent benchmark evaluator;
- task-specific qualification thresholds.

An Environment Bundle pins the resolved adapter, task, contracts, tests, evidence, game hashes, and
provenance. It ships no retail executable, asset, save, savestate, or decompiled source.

## 4. Repository and package layout

Move to a `src` layout while implementing the first milestone:

```text
vidyagym/
├── pyproject.toml
├── src/vidyagym/
│   ├── __init__.py
│   ├── api.py                         # make(), inspect(), public types
│   ├── registry.py                    # adapter entry-point discovery
│   ├── schemas/
│   │   ├── recipe.py
│   │   ├── task.py
│   │   ├── capability.py
│   │   ├── evidence.py
│   │   ├── event.py
│   │   └── bundle.py
│   ├── runtime/
│   │   ├── driver.py
│   │   ├── clock.py
│   │   ├── actuator.py
│   │   ├── sensor.py
│   │   ├── events.py
│   │   ├── reset.py
│   │   ├── evaluator.py
│   │   ├── transport.py
│   │   ├── supervisor.py
│   │   ├── trajectory.py
│   │   └── env.py
│   ├── qualification/
│   │   ├── contracts.py
│   │   ├── synchronization.py
│   │   ├── reset.py
│   │   ├── reward.py
│   │   ├── failures.py
│   │   └── report.py
│   ├── builder/
│   │   ├── workspace.py
│   │   ├── stages.py
│   │   ├── experiments.py
│   │   ├── approvals.py
│   │   ├── scaffold.py
│   │   └── package.py
│   ├── adapters/
│   │   └── dummy/
│   ├── cli/
│   ├── skills/
│   └── vendor/universal_modder/
├── tests/
│   ├── schemas/
│   ├── runtime/
│   ├── qualification/
│   ├── builder/
│   └── acceptance/
└── docs/
```

The skills, their references, and the vendored resource pack are package data in the PyPI wheel. Their
version therefore matches the CLI and SDK version that they describe.

## 5. Canonical runtime contracts

The implementation must settle the conflicting synchronous and asynchronous sketches in the design docs.
The public low-level adapter protocols are asynchronous because process launch, IPC, game stepping, reset,
and capture are inherently cancellable I/O operations. The Gymnasium façade provides synchronous
`reset()` and `step()` through a dedicated runtime thread or portal.

The canonical ownership boundaries are:

```python
class AdapterPlugin(Protocol):
    descriptor: AdapterDescriptor
    def detect(self, install: InstallInventory) -> DetectionResult: ...
    def create(self, bundle: ResolvedBundle) -> BackendDriver: ...
    def qualification(self) -> list[QualificationFactory]: ...

class BackendDriver(Protocol):
    capabilities: CapabilitySet
    async def launch(self, config: LaunchConfig) -> Session: ...
    async def health(self) -> Health: ...
    async def close(self) -> None: ...

class Clock(Protocol):
    mode: ClockMode
    async def barrier(self) -> TickToken: ...
    async def advance(self, ticks: int) -> TickReceipt: ...

class Actuator(Protocol):
    space: gym.Space
    async def stage(self, action: Action) -> ActionReceipt: ...

class Sensor(Protocol):
    space: gym.Space
    visibility: Visibility
    async def capture(self, receipt: TickReceipt) -> ObservationPart: ...

class EventSource(Protocol):
    async def drain(self, after_seq: int, through_tick: int) -> list[GameEvent]: ...

class ResetStrategy(Protocol):
    async def reset(self, seed: int | None, task: TaskSpec) -> ResetReceipt: ...
    async def verify(self, expected: StateFingerprint) -> VerificationResult: ...

class TaskEvaluator(Protocol):
    def begin(self, task: TaskSpec, initial: StateView) -> None: ...
    def evaluate(self, transition: TransitionView) -> Evaluation: ...
```

The runtime owns the transaction:

1. validate and stage an action;
2. advance the declared number of ticks;
3. receive a tick receipt;
4. capture every sensor against that receipt;
5. drain exactly the events in the transition interval;
6. evaluate reward and task termination;
7. append the transition to the trace;
8. return the Gymnasium five-tuple.

An adapter must not implement its own alternative `gym.Env` semantics. It supplies components; VidyaGym
supplies the façade.

## 6. Builder UX: Claude drives deterministic tools

VidyaGym should work like universal-modder at the agent boundary: Claude receives skills and invokes a
normal CLI. VidyaGym adds strict workspace state and evidence gates that universal-modder does not need.

The user installs the library and its Claude Code skills:

```bash
uv tool install vidyagym
vidyagym skills install --claude-code
```

The user then gives Claude a normal request. Claude's entry-point skill invokes commands such as:

```text
vidyagym doctor
vidyagym build init --request "<natural language request>"
vidyagym build inspect <build-id> --install auto
vidyagym build status <build-id>
vidyagym build route propose <build-id> <route.yaml>
vidyagym build scaffold adapter <build-id>
vidyagym experiment propose <build-id> <experiment.yaml>
vidyagym experiment run <build-id> <experiment-id>
vidyagym qualify workspace <build-id>
vidyagym bundle pack <build-id>
vidyagym adapters install <bundle-or-wheel>
vidyagym run <game>/<task> --episodes 3 --render
```

These commands do not contain an LLM. They validate schemas, record state, enforce approvals, run bounded
experiments, and produce machine-readable output for Claude.

### 6.1 Workspace state machine

Every build lives under:

```text
.vidyagym/workspaces/<build-id>/
├── request.yaml
├── inventory/
├── route/
├── hypotheses/
├── experiments/
├── generated/
│   ├── adapter-package/
│   ├── game-bridge/
│   └── tasks/
├── qualification/
├── approvals.jsonl
├── transcript.jsonl
└── result.yaml
```

The deterministic stages are:

```text
intake
→ inventory
→ route-selected
→ vertical-slice
→ signals-characterized
→ step-qualified
→ reset-qualified
→ task-qualified
→ bundle-ready
→ promoted
```

`vidyagym build status` tells Claude which evidence is missing and which command can advance the build.
Claude may edit generated code freely, but it cannot write the qualification records that advance a gate.

### 6.2 Approvals

The CLI requires a recorded human approval before:

- modifying a game installation rather than an isolated profile;
- installing a loader or native component;
- injecting a DLL or writing process memory;
- driving attended global keyboard or mouse input;
- patching an executable;
- publishing a bundle or dataset.

Claude can propose an operation but cannot approve it. Safe read-only inspection, isolated source builds,
tests, and local IPC do not need repeated approval.

## 7. VidyaGym-authored skills

The skills are a product surface and must be implemented and tested like code. They should be concise,
stage-specific, and refer to CLI contracts rather than rely on Claude remembering the documentation.

### 7.1 Entry-point skill: `build-learning-environment`

This skill triggers on requests such as:

- "I installed Minecraft; make a cool learning environment."
- "Turn this game into a Gymnasium environment."
- "Make an RL task for this boss fight."

It teaches Claude to:

1. run `doctor`, initialize a build, and inspect status;
2. keep the user's vague intent while choosing a bounded first task autonomously;
3. load only the route-specific supporting skills and references;
4. build the thinnest real-game vertical slice before adding task complexity;
5. use experiments and evidence levels for semantic claims;
6. stop as `needs-review` or `unsupported` rather than fabricate success;
7. finish by installing the generated plugin and demonstrating `vidyagym.make()`.

### 7.2 Supporting skills

Implement:

- `inspect-game-and-select-route` — installed-game inventory, ecosystem research, capability/risk scoring;
- `build-game-bridge` — mod/plugin bridge structure, local transport, game-thread tick barrier, event
  ledger, action application, and protocol negotiation;
- `discover-game-signals` — paired experiments, memory/reflection candidates, E0–E5 evidence;
- `construct-and-verify-reset` — checkpoints, fixture constructors, leaked-state probes, fingerprints;
- `design-task-and-reward` — task contract, event-sourced reward, shadow evaluator, exploit tests;
- `author-adapter-plugin` — generated package layout, entry point, profiles, compatibility metadata;
- `qualify-environment` — conformance, synchronization, reset, determinism, oracle, reward, and crash tests;
- `package-environment-bundle` — provenance, content scan, local installation, and clean-room reproduction.

### 7.3 Use of universal-modder

VidyaGym's skills selectively reference the vendored materials:

- `um/scan.py`, engine playbooks, and `game-recon` for inspection and route selection;
- `reverse-engineering` for reflected fields, decompilation facts, memory work, and file formats;
- `game-automation` and `um/win.py` for bounded real-game interaction on Windows;
- `backup.py` for save protection;
- `publish.py` temporarily for content/decompiler/secret scanning until absorbed by `bundle check`;
- the Terraria `AgentBridge.cs` as a reference and an explicit off-by-one warning;
- field notes as untrusted prior art that must be requalified.

Do not expose universal-modder's top-level mod workflow as VidyaGym's workflow. Do not load asset
generation, showcase-video, social publishing, or field-note PR behavior.

## 8. Generated adapter SDK

`vidyagym build scaffold adapter` creates a separate package:

```text
vidyagym-minecraft/
├── pyproject.toml
├── src/vidyagym_minecraft/
│   ├── plugin.py
│   ├── descriptor.py
│   ├── driver.py
│   ├── clock.py
│   ├── actuator.py
│   ├── sensors.py
│   ├── events.py
│   ├── reset.py
│   ├── transport.py
│   └── qualification.py
├── bridge/
│   └── fabric/
├── recipes/
│   ├── game.yaml
│   └── tasks/
├── tests/
├── EVIDENCE.md
└── README.md
```

The generated package declares:

- core protocol compatibility;
- supported game build hashes and loader versions;
- detection rules;
- supplied capabilities and action/observation profiles;
- required tools and permissions;
- qualification factories;
- distribution constraints;
- removal instructions.

Plugin import and discovery must be side-effect free. Detecting or loading metadata cannot launch a game,
inspect unrelated processes, modify files, or resolve Builder resources.

## 9. Implementation milestones

### Milestone 0 — Align the specification

Deliver:

- this canonical implementation plan;
- one canonical async runtime contract reflected in `SYSTEM_DESIGN.md` and `LIBRARY_DESIGN.md`;
- vendored universal-modder behavior reflected throughout the docs;
- Claude Code plus VidyaGym skills as the primary Builder UX;
- NitroGen treated as a policy/action-space precedent and optional approximate Tier-0 technique, not a
  dependency or the first implementation milestone.

Exit when no current document describes fetching universal-modder into a runtime cache or requires a
generic agent-backend abstraction for the first release.

### Milestone 1 — Executable core and plugin SDK

Build:

- `src/vidyagym` package;
- Pydantic v2 schemas and generated JSON Schema;
- deterministic recipe resolution;
- adapter entry-point registry;
- canonical runtime interfaces and Gymnasium façade;
- deterministic dummy adapter with pixels, semantic state, events, snapshots, and injected faults;
- trace and evidence writers;
- Typer CLI skeleton;
- public adapter scaffold;
- conformance and qualification helpers.

CLI delivered:

```text
vidyagym doctor
vidyagym adapters list
vidyagym recipes validate
vidyagym run dummy/counter
vidyagym qualify adapter dummy
vidyagym bundle show <path>
```

Exit criteria:

- `gymnasium.utils.env_checker.check_env` passes;
- identical seed and actions produce identical semantic traces;
- online and replayed event rewards match;
- stale-frame, off-by-one-action, reset-leak, duplicate-event, timeout, and crash faults all fail the
  appropriate qualification;
- generated plugin metadata loads without game-specific dependencies installed;
- no LLM or skill package is imported by the runtime path.

### Milestone 2 — Deterministic Builder tools and first-party skills

Build:

- workspace state machine and immutable experiment records;
- approval ledger and policy checks;
- `inspect`, `build`, `experiment`, `qualify workspace`, `bundle pack`, and `skills install` commands;
- the eight VidyaGym skills in section 7;
- wrapper APIs around the selected vendored scanner, backup, knowledge, and content-check functionality;
- local plugin installation from a generated wheel or bundle;
- a scripted acceptance fixture where Claude builds a second dummy adapter from the SDK.

Exit criteria:

- Claude Code can start with only a natural-language request and discover the entry-point skill;
- after context loss, a fresh Claude session resumes from `build status` without repeating experiments;
- Claude cannot promote a deliberately broken adapter by editing workspace files;
- risky operations stop at a human approval record;
- a generated adapter wheel installs and appears in `vidyagym adapters list`;
- `vidyagym.make()` runs it after Claude exits.

### Milestone 3 — Minecraft one-prompt acceptance

Do not hand-author a permanent Minecraft adapter in core. Run Claude Code in a clean acceptance workspace
with:

- VidyaGym installed from its wheel;
- VidyaGym skills installed;
- an owned Minecraft Java installation on macOS;
- no preinstalled VidyaGym Minecraft adapter;
- no Minecraft-specific prompt beyond the user's sentence.

Claude should discover Fabric and MCio, qualify their current compatibility, and choose between:

- adapting MCio directly behind the VidyaGym protocols;
- generating a small companion Fabric mod for missing events/reset behavior;
- generating a fresh bridge only if evidence shows MCio cannot satisfy the task.

The first autonomous task should be bounded but interesting. The reference acceptance task is
`tree-to-crafting-table-v1`:

- isolated fixture world with one nearby tree and controlled spawn;
- physical keyboard/mouse actions;
- RGB plus structured-visible player, raycast, inventory, and nearby-block observations;
- `BlockBroken`, `ItemPickup`, `ItemCrafted`, `Death`, and timeout events;
- sparse success for possessing a crafting table, with capped event shaping;
- verified fixture reset;
- independent final-inventory shadow evaluator.

Exit criteria:

- the only initial user instruction is the one-sentence request;
- Claude asks only for unavoidable approval or authentication, not architecture choices;
- the generated game-side mod and adapter plugin live outside VidyaGym core;
- action and observation tick IDs match;
- reward replays exactly from the event trace;
- at least 100 fixture resets pass at the declared threshold for the first slice, with the path to 1,000
  before public release;
- a forced Minecraft or bridge crash becomes a typed truncation and leaves no successful partial step;
- the generated plugin installs locally;
- a new Python process creates the environment with `vidyagym.make()`;
- a second Claude session can add a new Task Recipe without modifying the bridge when capabilities suffice;
- the bundle contains no Minecraft assets, saves, world data, or decompiled source.

### Milestone 4 — Prove generality across routes

Use the same skills and SDK, not game-specific core code, to produce:

1. a Stable-Retro or MAME adapter, proving emulator memory discovery and savestate reset;
2. a Terraria/tModLoader or comparable managed-game adapter, proving Claude-generated game-thread bridge
   code;
3. a pixel/gamepad fallback on Windows or Linux/Proton, proving approximate timing is reported honestly.

Exit when three generated adapters across three routes pass the same core qualification and are usable
through the same `vidyagym.make()` API.

### Milestone 5 — Distribution and scale

After local bundles are trustworthy:

- publish the core and skills to PyPI;
- publish independently maintained adapter packages to PyPI where appropriate;
- add Hugging Face bundle/model/dataset integration;
- publish only adapter code, recipes, manifests, tests, and permitted traces;
- keep retail-derived checkpoints and saves local;
- add local asynchronous process pools and shared-memory frames;
- add signed bundle manifests and reproducibility attestations.

## 10. Example Claude Code trajectory

This is the expected control flow for the acceptance prompt. Exact prose may differ; the artifacts and
gates may not.

### 10.1 User request

```text
User:
I installed Minecraft on my Mac. Make a cool learning environment.
```

Claude recognizes `build-learning-environment` from its skill description and follows it without asking
the user to choose MCio, Fabric, an observation profile, or a task.

### 10.2 Intake and inventory

```text
Claude:
$ vidyagym doctor --json
$ vidyagym build init \
    --request "I installed Minecraft on my Mac. Make a cool learning environment." \
    --json
created build 01K...; stage=intake

$ vidyagym build inspect 01K... --install auto --json
```

The CLI records:

```yaml
game: minecraft-java
platform: macos-arm64
owned_install: present
offline_capable: true
installed_versions: [...]
lab_profile_required: true
```

Claude searches vendored prior art and current primary sources, then writes a route proposal:

```text
$ vidyagym kb search "minecraft fabric synchronous tick mcio" --json
$ vidyagym build route propose 01K... route.yaml
route accepted for experimentation: fabric-mcio
capability target: exact tick barrier, semantic events, fixture reset
```

### 10.3 Vertical slice

Claude scaffolds a separate plugin package:

```text
$ vidyagym build scaffold adapter 01K... \
    --distribution vidyagym-minecraft \
    --entry-point minecraft
```

Claude then:

1. creates an isolated Minecraft profile;
2. pins Minecraft, Fabric loader, Fabric API, MCio, Java, and adapter versions;
3. implements the Python `MinecraftPlugin` and component adapters;
4. adds a companion Fabric module only for capabilities MCio lacks;
5. proposes a bounded launch/connect/observe/act/reset experiment.

If installing Fabric into the isolated profile requires approval:

```text
$ vidyagym experiment run 01K... install-fabric-mcio
blocked: approval required (install isolated game loader)
```

Claude presents that single approval to the user. After approval, it continues automatically.

The first trace must show:

```text
epoch 1 tick 1040: grounded=true inventory={}
stage action: attack raycast=oak_log for 1 tick
epoch 1 tick 1041: BlockBroken(minecraft:oak_log)
reset fixture
epoch 2 tick 1040: grounded=true inventory={} oak_log=present
```

If the action appears at tick 1042, pixels are stale, or the tree does not return after reset, Claude fixes
the bridge or reset recipe and reruns the experiment. It does not weaken the claimed capability.

### 10.4 Task generation

Once the adapter capabilities are proven, Claude creates:

```text
generated/tasks/tree-to-crafting-table-v1/
├── task.yaml
├── reward.yaml
├── reset.yaml
├── evaluator/
└── tests/
```

The training reward consumes bridge events. The benchmark evaluator independently inspects final inventory
state. Claude runs no-op, random, scripted failure, scripted success, duplicate-event, stale-event, and
reset-leak probes.

### 10.5 Qualification and packaging

```text
$ vidyagym qualify workspace 01K... --json
status: passed
capabilities:
  clock: exact_tick_barrier
  reset: fixture_restore
  events: lossless_for_declared_task_events
tests:
  api: passed
  synchronization: passed
  reset: passed
  reward_replay: passed
  shadow_evaluator: passed
  crash_recovery: passed

$ vidyagym bundle pack 01K...
$ vidyagym adapters install .vidyagym/workspaces/01K.../result/vidyagym_minecraft-*.whl
$ vidyagym run minecraft/tree-to-crafting-table-v1 --episodes 3 --render
```

Qualification records are produced by the qualification runner, not authored by Claude. Packaging fails if
the output contains game files, world saves, secrets, decompiled source, unsupported absolute paths, or
unresolved critical evidence.

### 10.6 Handoff

Claude's final response should be short and user-facing:

```text
Created and qualified Minecraft task `tree-to-crafting-table-v1`.

Run:
    vidyagym run minecraft/tree-to-crafting-table-v1 --render

Python:
    env = vidyagym.make("minecraft", task="tree-to-crafting-table-v1")

The adapter uses an isolated Fabric profile and does not modify your normal worlds.
Qualification passed for tick synchronization, task reset, reward replay, and crash truncation.
```

Claude exits. The user can train with the installed adapter and bundle indefinitely without an LLM.

## 11. Testing the skills themselves

Unit tests cannot prove that a skill guides Claude successfully. Add repeatable Builder evaluations:

- run Claude Code in a fresh temporary repository with a fixed request;
- provide only the installed VidyaGym package, skills, declared game installation, and allowed network;
- record all CLI calls, edits, approvals, experiments, and final artifacts;
- score stage completion, human interventions, invalid claims, repeated experiments, qualification result,
  package cleanliness, and whether `vidyagym.make()` works in a fresh process;
- keep failed trajectories as regression fixtures for the skills;
- test context loss by terminating Claude after the vertical slice and resuming with a new session;
- test unsupported targets and verify Claude returns `unsupported` rather than bypassing safety;
- run held-out task creation on a qualified adapter to separate task-generation quality from modding.

The Minecraft acceptance run is not complete because Claude wrote plausible code. It is complete only when
the real game runs through the installed plugin and the independent qualification runner passes.

## 12. Release gates

### `0.1` — Core and adapter SDK

Dummy adapter, schemas, registry, runtime, qualification, scaffold, and `vidyagym.make()`.

### `0.2` — Claude-guided Builder

Workspace CLI, approvals, VidyaGym skills, resumability, and a Claude-generated held-out dummy adapter.

### `0.3` — Minecraft from one prompt

The macOS Minecraft acceptance trajectory in section 10 passes from a clean environment.

### `0.4` — Multiple integration routes

At least three qualified, agent-generated adapters across mod-loader, emulator, and pixel/native routes.

### `1.0` — Stable plugin SDK

Stable core protocols, compatibility policy, public conformance suite, PyPI distribution, bundle
distribution, and reproducible benchmark runs.

## 13. Stop and pivot conditions

Narrow the project if:

- Claude's skills reduce typing but not the total human engineering or validation burden;
- generated adapters cannot satisfy qualification without game-specific core changes;
- synchronization cannot be measured for a route;
- reset reliability is too low for the intended task;
- semantics remain ambiguous after bounded experiments;
- patch churn makes maintenance impractical;
- legal or distribution constraints prevent reproducible bring-your-own-game bundles;
- a game is better served by demonstrations, offline RL, or evaluation-only use.

Valid outcomes include `pixel-only`, `evaluation-only`, `needs-review`, and `unsupported`. A one-prompt UX
does not justify hiding uncertainty or fabricating capability.
