# Research Roadmap

This document describes the longer research sequence and evaluation questions. For the concrete package
build order, public APIs, first 90 days, release gates, and per-phase acceptance criteria, see
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## 1. Program strategy

Build the smallest architecture that can support multiple fundamentally different backends. Avoid spending
the first year on a universal scanner while having no qualified environment.

The proposed sequence is:

1. contract and bundle format;
2. emulator integration;
3. modern mod-loader integration;
4. recomp/source backend;
5. native commercial-game backend;
6. agentic route and signal discovery;
7. large-scale training and benchmark release.

## Phase 0: Specification and reference harness

### Deliverables

- `vidyagym-protocol` schemas and conformance tests;
- `BackendDriver`, `Clock`, `Actuator`, `Sensor`, `EventSource`, `CheckpointStore`, and `TaskEvaluator`
  interfaces;
- Gymnasium and PettingZoo wrappers;
- Environment Bundle manifest and content digest;
- reward DSL and isolated evaluator;
- append-only trajectory format;
- capability benchmark tool;
- process supervisor and local authenticated transport.

### Reference dummy backend

Create a deterministic toy game with:

- pixels and semantic state;
- continuous and discrete actions;
- events;
- snapshot reset;
- controllable nondeterminism;
- intentional stale-frame and reward bugs.

The test suite must detect those bugs before touching a real game.

### Tier-0 runtime decision

Audit and prototype against NVIDIA
[NitroGen's universal simulator](https://github.com/MineDojo/NitroGen) before implementing new Windows
capture, gamepad, and clock-control code. Wrap its mechanical `step`/pause surface behind VidyaGym's
`BackendDriver`, `Clock`, `Sensor`, and `Actuator`; retain separate VidyaGym plugins for reset, semantic
state, tasks, rewards, and qualification.

### Exit criteria

- Gymnasium `check_env` and PettingZoo parallel/AEC tests pass.
- Terminated/truncated and final-observation semantics are correct.
- Same seed/action trace reproduces exactly.
- Reward replay from the event log matches online reward.
- Supervisor recovers from forced process and bridge crashes.

## Phase 1: Stable-Retro/MAME integration builder

### Goal

Prove that an agent can create a new integration where the backend API is known but game memory semantics
are not.

### Work

- adapter for Stable-Retro integration data;
- adapter for MAME Lua frame/memory/input API;
- memory differential search workflow;
- menu/start-state recorder;
- savestate recipe manager;
- candidate reward and termination generator;
- visual plus RAM oracle comparison.

### Evaluation

Use several games with different genres and hide their existing community integrations from the agent when
measuring discovery. Compare generated RAM maps and rewards to known integrations.

Metrics:

- field discovery precision/recall;
- false terminal/reward rate;
- time and experiments to E3 evidence;
- reset reliability;
- deterministic trace match;
- human correction count.

### Exit criteria

At least three new or independently reconstructed game integrations pass qualification without manual
offset coding.

## Phase 2: Minecraft/Fabric backend

### Goal

Prove engine-semantic observations, event rewards, task initialization, multi-agent support, and modern
crash recovery.

### Work

- MCio/mcio_ctrl capability and conformance audit;
- VidyaGym protocol adapter over MCio's tick-synchronous Fabric/ZeroMQ bridge;
- generated Fabric bridge changes where MCio lacks required capabilities;
- version/mapping resolver;
- server/client tick barrier;
- physical and semantic action profiles;
- observation sensors;
- event ledger;
- fixture-world/checkpoint reset;
- warm server pool;
- Gymnasium and PettingZoo adapters;
- task definitions for navigation, crafting, building, combat, and cooperation.

### Baselines

- Malmo;
- MineRL;
- MineStudio;
- CraftGround where task support overlaps.

### Exit criteria

- exact event accounting;
- >99.9% reset verification over 1,000 episodes for bounded fixtures;
- held-out seed tasks;
- multi-agent simultaneous stepping;
- crash recovery without corrupting trajectories;
- training result reproduces across two hosts.

## Phase 3: Skate 3 backend upgrade study

### Goal

Demonstrate one task contract across a black-box emulator, static recompilation, and approximate
reimplementation.

### Work

1. RPCS3:
   - virtual controller;
   - pixel capture;
   - memory discovery;
   - checkpoint/savestate;
   - timing characterization.
2. Skate 3 Recomp:
   - native bridge at update boundary;
   - event hooks;
   - exact action/tick protocol;
   - fast reset.
3. Rust skating engine:
   - same observation/action/event schemas;
   - trace replay and parity metrics;
   - domain randomization around measured model error.

### Research questions

- How much does synchronization improve sample efficiency?
- Which policies transfer from Rust to recomp/RPCS3?
- Does original-game anchoring improve policy ranking correlation?
- What discrepancies matter behaviorally?

### Exit criteria

- at least one trick/line task trains faster in alternate backend and transfers to original/recomp;
- full differential evidence report;
- no backend-specific hidden reward dependency.

## Phase 4: IW4x offline multi-agent backend

### Goal

Prove local shooter tasks, scripted-opponent curricula, and structured-visible versus privileged profiles.

### Work

- C++/GSC bridge;
- local dedicated match launcher;
- stable actor IDs and visibility filtering;
- controller/mouse action injection;
- damage/kill/objective event ledger;
- scenario reset;
- Bot Warfare baseline and curriculum;
- PettingZoo team/deathmatch tasks.

### Exit criteria

- no official service/public server connectivity;
- reproducible local matches under pinned version;
- reward events reconcile with match state;
- policies evaluated against held-out Bot Warfare configurations and maps;
- privileged-state policies compared fairly to visible-state policies.

## Phase 5: Elden Ring target environment

### Goal

Test the architecture against an expensive native offline commercial game.

### Work

- EldenGym/Siphon capability and conformance audit;
- strict executable/signature pinning and fail-closed structural checks;
- ModEngine2/EMEVD scenario layer for authoritative initialization and readiness;
- native bridge extensions where required;
- bounded lab arena or encounter;
- full controller actions;
- player/enemy/event telemetry;
- lab-save and in-game reset strategies;
- warm process pool;
- shadow replay/state evaluator;
- imitation/offline dataset capture.

### Training strategy

Do not begin with online PPO from pixels. Use:

1. human or scripted demonstrations;
2. imitation/pretraining;
3. cheaper approximate combat simulator;
4. offline RL from captured trajectories;
5. limited online fine-tuning/evaluation in Elden Ring.

### Exit criteria

- 100-reset leak-state suite passes defined tolerances;
- process and save isolation;
- task reward agrees with shadow evaluator;
- a pretrained policy improves under a compute-bounded fine-tuning run;
- all supported game hashes and native signatures are pinned.

## Phase 6: Builder agent

### Goal

Automate the engineering workflow without weakening evidence requirements.

### Agent roles

- recon agent;
- route planner;
- adapter coder;
- experiment designer;
- memory/signal analyst;
- task/reward designer;
- adversarial validator;
- packager.

These may be one model with role-separated context, but acceptance is performed by deterministic tooling and
human gates.

### Builder skills/playbooks

- engine and loader routes;
- emulator APIs;
- game-thread bridge patterns;
- memory differential experiments;
- input/tick synchronization;
- reset construction;
- reward DSL;
- oracle/differential testing;
- distribution scanning.

### Exit criteria

- agent reproduces known integrations from only game/task input;
- measured reduction in human engineering time;
- no increased false-confidence rate;
- failures correctly end as unsupported or human-review rather than fabricated success.

## Phase 7: Benchmark and training platform

### Benchmark tracks

1. **Human-interface:** RGB/audio + physical controls.
2. **Structured-visible:** semantic state equivalent to player-visible information.
3. **Privileged-control:** full state for algorithm and curriculum research.
4. **Cross-backend transfer:** train approximate/recomp, test original.
5. **Builder generation:** create an environment for an unseen supported game.

### Reporting standard

- exact environment digest;
- game and adapter hashes;
- observation/action profile;
- frameskip and tick rate;
- reset distribution;
- deterministic/stochastic mode;
- privileged information;
- environment and policy throughput;
- crash/truncation rate;
- all training compute;
- final evaluation on immutable shadow criteria.

## 2. Repository layout for an implementation

```text
vidyagym/
├── protocol/
├── runtime/
│   ├── supervisor/
│   ├── transport/
│   ├── reward/
│   └── recording/
├── wrappers/
│   ├── gymnasium/
│   └── pettingzoo/
├── backends/
│   ├── stable_retro/
│   ├── mame/
│   ├── minecraft_fabric/
│   ├── rpcs3/
│   ├── skate3recomp/
│   ├── iw4x/
│   └── modengine2/
├── builder/
│   ├── recon/
│   ├── planning/
│   ├── discovery/
│   ├── generation/
│   └── qualification/
├── tasks/
├── tests/
└── docs/
```

Keep game-specific adapters as separately versioned packages when their toolchains or licenses differ.

## 3. Prioritized first 90 days

### Days 1–30

- protocol and bundle schema;
- deterministic dummy backend;
- NitroGen universal-simulator audit and Tier-0 adapter spike;
- Gymnasium wrapper;
- event reward DSL;
- trajectory/evidence format;
- process supervisor;
- conformance suite.

### Days 31–60

- Stable-Retro backend;
- one known and one newly integrated game;
- savestate/reset qualification;
- memory discovery notebook/tool;
- asynchronous process pool;
- first complete bundle.

### Days 61–90

- Fabric bridge skeleton;
- one bounded Minecraft task;
- structured event ledger;
- fixture reset;
- PettingZoo extension design;
- compare against MineStudio/MineRL;
- publish an internal technical report with failure cases.

Do not add Elden Ring or native injection until the conformance and safety model has survived emulator and
Minecraft backends.

## 4. Risks and kill criteria

### Risk: wrapper breadth without semantic quality

Kill or narrow the project if generated environments cannot pass independent reward/reset tests without
game-by-game human reverse engineering.

### Risk: throughput makes online RL impractical

Pivot to imitation, offline RL, model-based training, approximate backends, and evaluation-only adapters.

### Risk: patches break every integration

Require symbolic resolution, automated requalification, and a maintained support matrix. Drop unsupported
versions rather than silently degrading.

### Risk: legal/distribution burden dominates

Focus on official APIs, open engines, community-sanctioned loaders, local generation, and user-owned-file
converters.

### Risk: policies exploit alternate backends

Increase original-game anchoring and treat the alternate backend as a learned/approximate simulator with
uncertainty, not ground truth.

## 5. Success criterion

The first compelling demonstration is not “the agent wrapped 100 games.” It is:

> For three games using three different integration routes, a user gives a task description and an owned
> install; the Builder produces a reviewed bundle whose action timing, observations, reset, reward, and
> benchmark success are independently tested; a standard learner trains without game-specific trainer
> code; and the full result reproduces from the bundle plus the user's own game files.

