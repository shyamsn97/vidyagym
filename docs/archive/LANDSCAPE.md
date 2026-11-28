# Landscape: Games as Learning Environments

## 1. The landscape is split by control surface

Projects that look similar at the Python API can have radically different semantics. The useful taxonomy is
not “supports Gym” but **where the environment gets control and truth**.

## 2. Pixels and human input

### OpenAI Universe

[Universe](https://github.com/openai/universe) put applications behind VNC and exposed pixels, keyboard,
and mouse through Gym. It demonstrated the breadth of the human-interface approach: no game source or bot
API was required, and more than a thousand environments could be packaged.

It also demonstrated the failure mode. The project was deprecated in favor of Retro; its games were
asynchronous, real-time-only, latency-sensitive, and often used fragile screen detection for state and
reward. The environment *looked* standard at the client while violating the tight action/transition/
observation loop assumed by most RL algorithms.

Lesson for VidyaGym:

- keep screen/input as a compatibility floor;
- label timing as approximate;
- use it for demos, imitation, evaluation, and bootstrap data;
- do not call it equivalent to an emulator or game-side step barrier.

### NVIDIA NitroGen

[NitroGen](https://github.com/MineDojo/NitroGen) is NVIDIA's 2026 open foundation model for generalist
gaming agents. The model maps raw frames to a unified Xbox-style gamepad action space and was behavior-
cloned from roughly 40,000 hours across more than 1,000 games. The associated **universal simulator** wraps
Windows commercial games with a Gymnasium interface and intercepts the game's use of the system clock to
pause and advance frame-by-frame without modifying game code.

The released runtime uses Windows process/window discovery, DX capture, virtual gamepad output, and a
speed/clock-control dependency. It can attach to a user-owned game by executable name and is a strong
Tier-0 precedent for a pixels-and-input bridge with clock control.

Its scope must not be overstated:

- the current `game_gym` primarily supplies `step`/pause mechanics;
- it does not distribute games or environments;
- it does not generically create reset/checkpoint logic;
- it does not infer semantic observations, rewards, or terminal conditions;
- the paper's 30 tasks across 10 games use task-specific start/goal setup and human success evaluation;
- clock interception works only when the title's relevant physics/interactions use the intercepted system
  clock, and frequent pause/resume can affect some engines.

Therefore NitroGen substantially reduces the work for a broad pixel/gamepad backend, but it does not replace
VidyaGym's Builder, task, reward, reset, and evidence layers. It should be audited as the default Windows
Tier-0 backend before building a new one.

### Visual game-agent benchmarks

Visual benchmarks preserve the player-facing interface and are valuable tests of general perception and
control. They do not solve task reset, exact reward, or throughput. VideoGameBench is discussed in the
workspace's broader [environment survey](../LLM_GENERATED_LEARNING_ENVIRONMENTS_SURVEY.md).

## 3. Emulator-integrated environments

### Arcade Learning Environment

[ALE](https://github.com/Farama-Foundation/Arcade-Learning-Environment) established a strong model:
emulator-owned stepping, legal actions, game score, lives, modes, and deterministic state. Its revised
evaluation protocol introduced sticky actions to prevent open-loop memorization
([Machado et al., 2018](https://jair.org/index.php/jair/article/view/11182)).

Reusable lessons:

- frame skip is part of the environment definition;
- determinism needs an explicit stochastic evaluation protocol;
- modes and difficulty affect identity;
- episode semantics cannot be left to wrappers.

### Gym Retro and Stable-Retro

[OpenAI Retro](https://github.com/openai/retro) generalized the ALE pattern through libretro cores.
[Stable-Retro](https://github.com/Farama-Foundation/stable-retro) is the maintained Gymnasium-oriented fork.
Each game integration contains:

- accepted ROM hashes;
- memory-variable definitions;
- starting savestates;
- reward scenarios;
- terminal conditions.

This is the closest direct precedent for VidyaGym's Environment Bundle. Its limitation is platform scope:
libretro is excellent for classic systems but does not itself solve modern native games, rich semantic
events, or engine loaders.

### MAME

MAME's [Lua interface](https://docs.mamedev.org/luascript/index.html) exposes memory and registers, frame
callbacks, screen state, session control, and I/O ports.
[MAMEToolkit](https://github.com/M-J-Murray/MAMEToolkit) wraps frame data, selected memory values, and
actions for learning. The difficult game-specific work remains finding stable memory semantics and handling
menus.

MAME is an ideal Builder target because the backend API is reusable while each game's signal map is an
agent-discovery task.

### Dolphin

Community integrations such as
[dolphin-lua-core](https://github.com/TASLabz/dolphin-lua-core) expose memory, controller input, savestates,
and frame callbacks. [Wii-RL](https://github.com/VIPTankz/Wii-RL) demonstrates parallel emulator instances
for Mario Kart Wii. [Slippi AI](https://github.com/vladfi1/slippi-ai) shows a stronger game-specific route:
structured replay data, direct Dolphin control, imitation pretraining, and self-play RL.

Lesson: generic emulator instrumentation is the bootstrap; a game-specific structured protocol can become
the durable high-performance adapter.

### RPCS3 and PCSX2

PINE provides memory access and status queries. RPCS3 includes the
[PINE server](https://github.com/RPCS3/rpcs3/blob/master/3rdparty/pine/pine_server.h), and
[mcp-pine](https://github.com/dmang-dev/mcp-pine) packages memory exploration for agents. Current PINE
surfaces do not provide a complete RL loop: controller input, screenshots, exact step/pause, and savestate
control vary or require external mechanisms.

This means RPCS3 is a useful discovery and prototype backend, but VidyaGym needs a composite driver:

- PINE or process memory for telemetry;
- virtual controller for input;
- GPU/window capture for pixels;
- emulator shortcut/internal API for pause and savestate;
- measured, not assumed, synchronization.

## 4. Game-native research environments

### ViZDoom

[ViZDoom](https://github.com/Farama-Foundation/ViZDoom) is a model for what a commercial-game-style
environment should become when engine access is available:

- configurable buttons and delta controls;
- pixel, depth, automap, label, and semantic buffers;
- named game variables;
- episode timeout;
- native action/frame advance;
- reward terms and scenario scripts;
- synchronous and asynchronous modes;
- multiplayer support.

Its [Gymnasium environments](https://vizdoom.farama.org/environments/default/) sit on a much richer native
API. VidyaGym should similarly retain a backend-neutral low-level API rather than forcing all functionality
through the least common Gym interface.

### DeepMind Lab

[DeepMind Lab](https://github.com/google-deepmind/lab) uses the Quake III engine to expose rich 3D tasks,
procedural levels, observations, and Lua scenario logic. It shows the value of moving task construction into
a scriptable game-side layer.

### NetHack Learning Environment

[NLE](https://github.com/facebookresearch/nle) exposes both terminal rendering and structured game state
from an open game engine. It demonstrates why direct engine integration supports reproducible long-horizon
tasks that pixels alone would make unnecessarily difficult.

### Procgen, Griddly, OpenSpiel, Melting Pot

These systems are not wrappers around arbitrary retail games, but they contribute design patterns:

- [Procgen](https://github.com/openai/procgen) — train/test level distributions and generalization;
- [Griddly](https://github.com/Bam4d/Griddly) — declarative game/task definitions and fast vectorized
  execution;
- [OpenSpiel](https://github.com/google-deepmind/open_spiel) — explicit game state and multi-agent/turn
  semantics;
- [Melting Pot](https://github.com/google-deepmind/meltingpot) — scenario/substrate separation and
  multi-agent social evaluation.

VidyaGym task packages should distinguish a reusable game substrate from checkpoints, goals, rewards, and
evaluation populations.

## 5. Engine-native learning bridges

### Unity ML-Agents

[Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents) groups agents by behavior, specifies
observation/action schemas, batches decisions, distinguishes decision from terminal steps, and supports
side channels for environment-level state. Its Python low-level API is a better internal model than a
single-agent Gym wrapper.

Transferable ideas:

- stable agent IDs independent of batch order;
- multiple observations per agent;
- continuous and multi-discrete actions;
- action masks;
- interrupted terminal steps;
- side channels for configuration rather than policy observations.

### Unreal Learning Agents

Unreal's
[Learning Agents](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Plugins/LearningAgents)
separates agent management, observation/action interactor, policy, training environment, rewards, and
completions. It is primarily intended for projects whose Unreal source is available. For a packaged retail
game, a mod loader or native hook would need to recreate a subset of this interface.

### Godot RL Agents

[Godot RL Agents](https://github.com/edbeeching/godot_rl_agents) exposes `get_obs`, `get_reward`,
`get_action_space`, `set_action`, done/reset flags, sensors, and wrappers for several trainers. It is a
compact template for generated adapter code when a recovered/open Godot project is available.

## 6. Minecraft interfaces

Minecraft is the most mature example of turning a moddable commercial game into an agent platform.

### Project Malmo

[Malmo](https://github.com/microsoft/malmo) added a Minecraft mod, mission specifications, observations,
rewards, commands, and multi-agent experimentation. `MalmoEnv` provides a Gym-like direct Java/Python
interface.

### MineRL

[MineRL](https://github.com/minerllabs/minerl) standardized tasks, datasets, action spaces, and pixel
observations. Version changes deliberately moved toward near-human GUI/mouse actions, illustrating that
action abstraction is a research choice, not only engineering.

### MineStudio

[MineStudio](https://github.com/CraftJarvis/MineStudio) integrates simulator, data, models, offline
pretraining, online training, inference, and benchmarks. Its simulator adds callbacks for reward,
initialization, recording, and faster reset; its distributed layer adds crash recovery and parallel
inference.

### MCio

[MCio](https://github.com/twoturtles/MCio) with
[mcio_ctrl](https://github.com/twoturtles/mcio_ctrl) is the closest existing match to VidyaGym's desired
real-Minecraft runtime. It uses a Fabric mod and ZeroMQ, exposes RGB plus structured state through
Gymnasium, supports headless GPU operation, and can reconnect without restarting Minecraft. Its
synchronous mode pauses for an action, advances exactly one game tick, emits an observation, and pauses
again; the project reports faster-than-real-time operation. This should be the first implementation base
evaluated before writing a new Fabric bridge.

### CraftGround and performance alternatives

[CraftGround](https://github.com/yhs0602/CraftGround) targets a lighter, faster interface. Benchmarks report
tradeoffs between throughput and Malmo's richer mission/multi-agent features. This is representative of a
general rule: bypassing abstraction can improve frames per second while reducing features and validation.

Lesson: VidyaGym needs separate capability and throughput profiles; one scalar “best backend” is not useful.

### Craftium

[Craftium](https://github.com/mikelma/craftium) uses the open-source Luanti/Minetest engine rather than
Minecraft Java. It supports Gymnasium and PettingZoo, synchronization, soft resets, and high throughput.
It is a strong source-controlled training surrogate when Minecraft-like mechanics are sufficient, but it
must not be presented as exact Minecraft behavior.

## 7. Mod-loader and reverse-engineering surfaces

Game modding frameworks are potential environment backends:

- Unity Mono: BepInEx + Harmony, UnityExplorer.
- Unity IL2CPP: BepInEx IL2CPP/MelonLoader, Cpp2IL/Il2CppDumper.
- Unreal: UE4SS reflection/hooks, game-specific SDK dumps.
- .NET/XNA: official/community loaders, Harmony/MonoMod.
- Java/Minecraft: Fabric/NeoForge + Mixin + official/Yarn mappings.
- Source: server plugins, VScript, GSC-like game scripting where available.
- Bethesda: script extenders and native plugin frameworks.
- FromSoftware: offline ModEngine2/me3, Smithbox data tooling, game-specific native hooks.
- RE Engine: REFramework Lua/native APIs.

[universal-modder](https://github.com/rehan-remade/universal-modder) catalogs these routes and correctly
prefers a current community loader over raw process injection.

For learning environments, the loader is only the entry point. The generated bridge still needs:

- main-thread-safe action application;
- post-update observation capture;
- task reset;
- event semantics;
- background/full-speed settings;
- local authenticated transport;
- schema and version negotiation.

The reference Terraria `AgentBridge.cs` in universal-modder is especially relevant: it queues socket
requests, handles them on the game thread after update, exposes menus as structured options, emits world
state, and applies controls every frame. It is a promising prototype, but a training-grade version also
needs episode epochs, tick receipts, typed schemas, shared-memory frames, reward events, reset verification,
and robust crash handling. Its current `step` handler sets controls and immediately observes after the
current update, while `SetControls` applies those controls on later frames. Without client compensation,
the reply is pre-transition state—exactly the kind of action/state off-by-one that a tick receipt and
conformance trace must detect.

## 8. Recompilations and reimplementations

Static recompilation and clean/open reimplementation can turn an expensive black-box game into an
instrumentable runtime:

- [N64Recomp](https://github.com/N64Recomp/N64Recomp) and game-specific recomp projects;
- [Skate 3 Recomp](https://github.com/mchughalex/skate3recomp);
- [IW4L](https://github.com/vladtrc/iw4L), a Rust MW2 runtime;
- [skate-3-rust-engine](https://github.com/SK8-ENGINE/skate-3-rust-engine);
- open source engine ports that load user-owned data.

Advantages:

- direct source-level state and events;
- custom clock and headless mode;
- deterministic snapshots;
- profiling and optimization;
- in-process vectorization may become possible;
- task fixtures can be constructed instead of loaded through menus.

Risks:

- incomplete parity;
- version and asset-conversion complexity;
- translated/recompiled code has more nuanced redistribution risk than a clean-room engine;
- policies may exploit divergences from the retail game;
- the original game must remain the oracle.

A backend upgrade from emulator to recomp should retain identical task/event schemas and run differential
action traces against the original.

## 9. Runtime scaling

[EnvPool](https://github.com/sail-sg/envpool) shows a high-throughput asynchronous pattern: actions enter a
lock-free queue, worker threads step environments, and completed state fills preallocated batch buffers.
Retail games will not reach EnvPool's Atari/MuJoCo throughput, but its send/receive semantics prevent slow
instances from serializing the pool.

[Sample Factory](https://www.samplefactory.dev/) demonstrates actor/inference/learner separation,
double-buffered sampling, and the throughput versus policy-lag tradeoff. A game-process pool needs the same
metrics plus launch/reset/crash costs.

Throughput classes should be reported separately:

- simulation ticks per wall-clock second;
- policy observations per second after frame skip;
- reset latency;
- startup latency;
- parallel instances per host/GPU;
- useful transitions per dollar;
- crash/recovery rate.

## 10. What no existing project fully provides

No located system combines all of:

1. arbitrary installed-game recon;
2. automated route selection across screen, emulator, loader, native, and recomp backends;
3. agent-assisted signal discovery;
4. a backend-neutral synchronized step protocol;
5. generated tasks/rewards with independent validation;
6. measured reset and determinism;
7. safe owned-file packaging;
8. capability-aware vector supervision;
9. automatic migration/requalification after game patches.

That conjunction is the design opportunity. The novelty is the evidence-gated Builder and bundle contract,
not merely another `gym.Env` base class.

