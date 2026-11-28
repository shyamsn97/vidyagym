# Case Studies: Skate 3, MW2, Minecraft, and Elden Ring

## Reading the feasibility ratings

- **Prototype:** a useful environment can be built with available tools.
- **Training:** reset, synchronization, and throughput support meaningful RL.
- **Benchmark:** semantics and reproducibility can support comparisons across research groups.
- **Scale:** many parallel/faster-than-real-time instances are practical.

The ratings assume legally owned game files, offline operation, and no redistribution of retail content.

---

## 1. Skate 3

### 1.1 Available routes

#### Route A: RPCS3 composite adapter

[RPCS3](https://github.com/RPCS3/rpcs3) runs the PS3 release and supports memory access through PINE.
[mcp-pine](https://github.com/dmang-dev/mcp-pine) demonstrates agent-friendly reads/writes and metadata.
[PS3Sharp](https://github.com/score3229/PS3Sharp) can attach to RPCS3 and read/write typed values, vectors,
and pointers across platforms. RPCS3 also has screenshots, pause/resume, and savestate shortcuts, but the
PINE protocol itself is not a complete controller/screenshot/step API.

The environment therefore needs:

- PINE or PS3Sharp for PPU memory;
- ViGEm/virtual gamepad or emulator input API for both sticks, triggers, and buttons;
- RPCS3/window capture for RGB;
- emulator pause/savestate integration;
- a measured real-time or pause-poll frame barrier.

This is enough to discover and expose:

- player/skater transform and velocity;
- board transform;
- grounded, airborne, bail, and respawn state;
- current trick identifier and trick phase;
- score/combo/multiplier;
- stance and manual/grind state;
- challenge or checkpoint state.

Memory discovery should use repeated controlled captures: stand still, push, ollie, rotate one stick,
land, bail, and restore. Candidate fields must survive new sessions and different maps.

#### Route B: Xbox 360 static recompilation

[Skate 3 Recomp](https://github.com/mchughalex/skate3recomp) is an unofficial native recompilation built
with a Skate-specific ReXGlue fork. It requires files from the user's legally obtained Xbox 360 copy and
does not include retail game data. Its native renderer and runtime make it a better engineering substrate
than an external emulator:

- direct hooks at translated game functions;
- native controller injection;
- exact tick observation;
- snapshot support can be added at a known boundary;
- headless rendering and time scaling may be implementable;
- native symbols and generated code can support stable event hooks.

Static recompilation does not automatically make state deterministic or redistribution uncomplicated.
Game data remains user supplied, and generated/recompiled retail code requires careful project-specific
legal review.

#### Route C: Rust/Bevy skating engine

[SK8-ENGINE/skate-3-rust-engine](https://github.com/SK8-ENGINE/skate-3-rust-engine) is a Rust/Bevy skating
project based on Skate 3 reverse-engineering research, with skating, tricks, grinds, off-board movement,
maps, and a mod SDK. It has the highest potential throughput and easiest source-level interface, but its
physics/gameplay parity is incomplete.

It should be treated as an approximate training simulator anchored to the original:

1. record state/action traces in RPCS3 or the recomp;
2. replay them in the Rust engine;
3. compare pose, velocity, board contact, trick transitions, and outcomes;
4. train mostly in Rust;
5. evaluate and periodically fine-tune against the original/recomp.

### 1.2 Proposed environment

```yaml
id: Skate3-LandTrick-v1
observations:
  human: [rgb]
  structured_visible:
    - skater.pose
    - skater.linear_velocity
    - skater.angular_velocity
    - board.relative_pose
    - contact.grounded
    - contact.grind
    - trick.phase
    - trick.combo
  task: [target_trick, target_zone_relative]
actions:
  left_stick: box[-1, 1]^2
  right_stick: box[-1, 1]^2
  triggers: box[0, 1]^2
  buttons: multibinary
reward_events:
  - trick_started
  - trick_component
  - trick_landed
  - target_zone_entered
  - bail
reset: marked approach checkpoint
```

Reward should emphasize task completion:

- positive for landing the requested trick;
- optional potential difference toward target takeoff/landing zone;
- negative for bail;
- small time cost;
- no direct reward for mutable displayed score unless score semantics are independently validated.

### 1.3 Validation

- Same checkpoint/action trace against RPCS3, recomp, and Rust engine.
- Ensure reward occurs on landing/commit, not merely initiating an animation.
- Perturb height and rotation so partial tricks do not pass.
- Verify reset clears combo, animation, contact, and latched input.
- Hold identical action sequences under injected timing jitter to measure robustness.

### 1.4 Feasibility

- RPCS3: **Prototype high; Training medium; Benchmark low-medium; Scale low.**
- Static recomp: **Prototype high; Training high; Benchmark medium-high after validation; Scale medium.**
- Rust engine: **Prototype high; Training/Scale high; benchmark fidelity low-medium until differential
  parity is demonstrated.**

Recommended path: build schemas and tasks first on RPCS3, then implement the same protocol in Skate 3
Recomp; use the Rust engine as an accelerated model only after trace validation.

---

## 2. Call of Duty: Modern Warfare 2

“MW2” is ambiguous. The 2009 IW4 game and the 2022 game have completely different feasibility and safety.

### 2.1 MW2 (2009): IW4x route

[IW4x](https://github.com/iw4x/iw4x-client) is a source-available custom client requiring a Steam
installation of MW2 (2009). It supports dedicated servers and modding. For offline/private training it
offers several useful surfaces:

- engine-side C++ hooks;
- GSC scripting;
- DVARs;
- local dedicated matches;
- known entities, teams, objectives, kills, score, and spawn lifecycle;
- controllable bots and repeatable maps.

[Bot Warfare](https://github.com/ineedbots/iw4x_bot_warfare) is a GSC mod with native engine input,
waypoint graphs, objectives, difficulty, weapons, killstreaks, and offline bot play. It is not RL, but it
provides:

- opponent curriculum;
- scripted baseline policies;
- map waypoint data;
- examples of player command injection;
- match/task reset logic.

[iw4x-toolkit](https://github.com/back1ply/iw4x-toolkit) adds agent-oriented IWD, GSC, DVAR, and symbol
tools. These are useful Builder inputs, not the runtime itself.

### 2.2 MW2 (2009): IW4L route

[IW4L](https://github.com/vladtrc/iw4L) is a Rust runtime that reads user-owned MW2 data. Public reporting
and its repository describe it as the basis for MW2/Minecraft/Skate mashups. A source-level runtime is the
better learning backend if its gameplay subset covers the task:

- direct ECS/world observations;
- controllable game tick;
- native event stream;
- isolated level loading;
- potential headless mode;
- easier multi-instance execution.

As with any reimplementation, train/evaluate split matters. A policy can learn IW4L-specific collision,
timing, or AI behavior. Differential traces against IW4x/original IW4 are required.

### 2.3 Proposed offline environment

Start with local combat/objective micro-scenarios, not the campaign:

```yaml
id: IW4x-ArenaDuel-v1
actors: [learner, scripted_opponent]
observations:
  rgb: optional
  proprio: [pose, velocity, view_angles, health, ammo, weapon, stance]
  visible_entities: [relative_pose, team, visible, last_seen_age]
  objective: [type, relative_pose, progress, time_remaining]
actions:
  move: box[-1, 1]^2
  look: box[-1, 1]^2
  buttons: [fire, ads, reload, jump, crouch, sprint, use, weapon_switch]
events: [shot, hit, damage, kill, death, objective_progress, objective_complete]
reset: local match/scenario restart
```

Do not expose omniscient enemy positions in the standard benchmark. Engine-side visibility or line-of-sight
checks can produce structured *visible* entity observations; privileged state may be a separate training
profile.

### 2.4 MW2 (2022) and current online titles

Modern Call of Duty multiplayer uses Ricochet and is not an acceptable injection/memory-instrumentation
target. Do not attach debuggers, scan memory, inject a bridge, automate public matches, or attempt to
disable protection.

An officially offline campaign with a publisher-supported mod surface would be a separate question, but no
comparable open community route was established in this research. The Builder should return “unsupported
with current safe routes,” not fall back to evasion.

### 2.5 Feasibility

- IW4x local/offline: **Prototype high; Training medium-high; Benchmark medium; Scale medium.**
- IW4L: **Training and Scale potentially high; fidelity-dependent.**
- MW2 (2022) multiplayer: **out of scope.**

---

## 3. Minecraft Java

### 3.1 Why Minecraft is the ideal first modern adapter

Minecraft has:

- official obfuscation mappings;
- Fabric/NeoForge loaders;
- Mixin bytecode hooks;
- readable generated sources through Loom;
- deterministic world seeds, commands, and server lifecycle;
- rich game events, registries, entities, inventory, recipes, and scoreboards;
- headless/dedicated server paths;
- multiple mature AI interfaces.

[Malmo](https://github.com/microsoft/malmo) pioneered mission XML, observations, rewards, commands, and
multi-agent experiments. [MineRL](https://github.com/minerllabs/minerl) added standardized tasks, datasets,
and near-human action spaces. [MineStudio](https://github.com/CraftJarvis/MineStudio) integrates the full
agent lifecycle with customizable simulator callbacks and distributed crash recovery.

Most importantly, [MCio](https://github.com/twoturtles/MCio) and its
[Gymnasium controller](https://github.com/twoturtles/mcio_ctrl) already implement a Fabric/ZeroMQ bridge
with RGB and structured state, headless operation, reconnect support, and a synchronous mode that waits for
an action, advances exactly one Minecraft tick, returns an observation, and pauses again. This is the
strongest current implementation base; the Builder should qualify and extend it before generating a new
bridge from scratch.

### 3.2 Proposed MCio/Fabric extension

The Builder should first adapt MCio to the VidyaGym protocol, then generate version-specific Fabric changes
where capabilities are missing:

- server tick hook and pause/advance gate in an integrated or dedicated test server;
- packet/local IPC bridge;
- action injection at the same layer as client inputs;
- observation sensors using game-owned APIs;
- event callbacks for damage, death, crafting, block changes, pickups, advancements, chat, and score;
- task initializer using commands and direct server APIs;
- chunk/world fixture cloning for fast reset;
- per-agent IDs and PettingZoo support.

### 3.3 Observation profiles

**Human profile**

- rendered RGB;
- audio/subtitles if desired;
- GUI state;
- keyboard/mouse-equivalent actions.

**Structured-visible profile**

- player pose and velocity;
- raycast target;
- inventory/hotbar;
- nearby entities with line-of-sight;
- local voxel tensor around the player;
- biome/time/weather;
- task instruction.

**Privileged profile**

- full nearby entity state;
- hidden containers;
- navigation/path data;
- exact recipe or objective internals.

MineRL's evolution toward pixels and near-human actions is a reminder that semantic convenience changes the
research question. Profiles make that change explicit.

### 3.4 Reset

Options:

1. keep immutable region templates and clone chunks/region files into per-instance worlds;
2. generate small deterministic worlds from seed and run setup commands;
3. snapshot task-relevant entities, blocks, inventory, scoreboard, time, weather, and RNG where possible;
4. run a pool of warm servers and rotate instances while one resets.

Reset verification must catch:

- leftover dropped items/entities;
- scheduled block ticks;
- redstone state;
- furnace/crop timers;
- mob targets;
- scoreboard/advancement state;
- loaded chunks and random tick differences.

### 3.5 Proposed tasks

- obtain/craft item with sparse and event-shaped rewards;
- navigation to landmark under held-out seeds;
- build structure validated by block predicates and equivalence transforms;
- combat arena;
- cooperative construction or resource allocation via PettingZoo;
- open-ended language instruction with task-owned executable verifier.

### 3.6 Feasibility

**Prototype, Training, Benchmark: high. Scale: medium-high**, limited mainly by Java/render/server cost.
MCio reports faster-than-real-time synchronous stepping; CraftGround can provide a faster modern-Minecraft
path for compatible tasks, while [Craftium](https://github.com/mikelma/craftium) provides a
source-controlled Minecraft-like Luanti substrate when exact Minecraft fidelity is unnecessary.

Recommended first modern-game vertical slice.

---

## 4. Elden Ring

### 4.1 Existing end-to-end route: EldenGym

[EldenGym](https://github.com/dhmnr/eldengym) already implements a Gymnasium environment with RGB,
structured, or combined observations; discrete, multibinary, and continuous actions; configurable rewards;
and boss scenarios. Its Siphon C++/gRPC backend performs pattern scans and pointer-chain memory access,
input injection, and screen capture.

Its implemented reset path backs up/restores a save, exits to the title screen, re-enters the game,
teleports to a boss fog wall, and performs scripted inputs. That proves end-to-end feasibility, but it is
slow and brittle, and the project's version-specific TOML memory configuration needs strict executable
hashes and structural checks.

Use offline mode only. [ModEngine2](https://github.com/soulsmods/ModEngine2) loads file replacements and
external DLL mods while launching Elden Ring with EAC disabled for offline modding. Smithbox and WitchyBND
cover params, maps, and containers; DarkScript3/EMEVD can create more authoritative arena initialization
and readiness flags.

The proposed hardening path is to extend EldenGym/Siphon and add a ModEngine2-loaded bridge or EMEVD
scenario layer that can:

- hook the main update boundary;
- read game-owned world/player/enemy structures;
- capture event flags and damage/death changes;
- apply virtual pad state;
- expose task setup and checkpoint teleport through known offline mod mechanisms;
- communicate only over an authenticated local pipe.

This resembles native mod development, not generic Gym wrapping. Game updates can break signatures and
structures, so every supported build needs qualification.

### 4.2 What to expose

Potential structured-visible state:

- player pose, velocity, stamina, HP/FP, animation state;
- equipped items/spells and selected slots;
- locked target relative pose;
- nearby visible enemy relative pose, health, animation/action state;
- projectile and hazard summaries;
- arena bounds and task target;
- event flags relevant to the isolated encounter.

Actions:

- full controller axes/triggers/buttons;
- optional macro actions only as a separate abstraction profile.

Events:

- damage dealt/taken;
- posture break;
- hit/guard/parry/roll outcomes;
- enemy/player death;
- item/spell use;
- arena entry/exit;
- encounter phase transition.

Exact names and structures are game-version-specific hypotheses until validated against traces.

### 4.3 Reset challenge

Elden Ring is not designed for millisecond episodic reset. Options include:

- dedicated lab save copied before process launch;
- in-memory/task-specific state reset through the bridge;
- grace-site/arena reload;
- boss resurrection and state repair;
- process pool with warm instances.

Naively writing HP and position is not a reset. AI blackboards, animation, projectiles, event flags,
physics, RNG, aggro, inventory consumption, and world state can leak between episodes.

A trustworthy first task should use a bounded custom arena or repeatable enemy encounter with a carefully
constructed lab save and strong post-reset fingerprint.

### 4.4 Reward

Avoid “damage dealt only,” which teaches unsafe trading or exploit loops. A combat task might report:

- terminal win/loss as primary return;
- potential-based change in opponent versus player effective health;
- penalties for healing/resource use if task-appropriate;
- optional behavior metrics (parry, hit avoidance, time) logged separately from reward.

Benchmark score should use win rate, resources remaining, and held-out encounter conditions through a
shadow evaluator.

### 4.5 Feasibility

- **Prototype:** high because EldenGym already demonstrates the full loop.
- **Training:** medium for fine-tuning/evaluation; low for sample-hungry RL.
- **Benchmark:** medium after strict build pinning and reset qualification.
- **Scale:** low due to process/GPU cost, store launch, reset, and nondeterminism.

Best role: high-value target environment for evaluation, imitation data, offline RL, or final-stage
fine-tuning after pretraining in a cheaper combat simulator.

### 4.6 The “Minecraft inside Elden Ring” claim

September 2026 coverage reports a creator showing Minecraft-like systems inside Elden Ring, but no public
source, download, named framework, or independently verified technical account was located. Claims of all
items, redstone, Creative Mode, and Mac operation should not be used as architecture evidence. The public
evidence supports “a video demonstration exists,” not a reusable integration route.

This contrasts with the MW2/Skate/Minecraft mashup, where public repositories identify IW4L,
MinecraftOSS, and the Skate Rust engine. The design should distinguish inspectable implementations from
viral demonstrations.

---

## 5. Cross-case conclusion

These games validate the capability ladder:

- Minecraft: loader/mod bridge.
- IW4x: game scripting plus native client hooks.
- Skate 3: emulator memory upgraded to recomp/source-level integration.
- Elden Ring: expensive native offline bridge.

One universal Python API is plausible. One universal implementation technique is not. The Builder is a
planner and validator over multiple backend families.

