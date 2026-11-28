# Sources and Resource Catalog

Links favor primary repositories, official documentation, and papers. Accessed during research on
September 30, 2026.

## 1. Primary precedent

### universal-modder

- [Repository](https://github.com/rehan-remade/universal-modder)
- Key local paths after inspection:
  - `skills/mod-any-game/SKILL.md` — end-to-end recon, route, lab, source-of-truth, validation, packaging.
  - `skills/game-recon/SKILL.md` — engine/protection/loader discovery.
  - `skills/reverse-engineering/SKILL.md` — managed/native/data/live tooling and oracle traces.
  - `skills/game-automation/SKILL.md` — launch, pixels, input, scripted scenes, in-game bridge.
  - `examples/terraria-tmodloader/reference/AgentBridge.cs` — main-thread JSON bridge.
  - `um/scan.py` — bounded install scanner and route knowledge.
  - `skills/mod-any-game/references/safety.md` — offline, ownership, and distribution rules.

The repository is MIT licensed. Its strongest transferable contribution is workflow and safety
codification, not a universal technical mod API.

## 2. Environment APIs

- [Gymnasium Env API](https://gymnasium.farama.org/api/env/) — reset/step contract, seed behavior,
  terminated versus truncated.
- [Gymnasium terminated/truncated rationale](https://farama.org/Gymnasium-Terminated-Truncated-Step-API)
  — why terminal MDP states must differ from time/infrastructure truncation.
- [Gymnasium vector environments](https://gymnasium.farama.org/main/api/vector/) — batched environments
  and autoreset/final-observation semantics.
- [PettingZoo](https://pettingzoo.farama.org/) — standard multi-agent API.
- [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/) — simultaneous actions and
  observations with per-agent dictionaries.
- [dm_env](https://github.com/google-deepmind/dm_env) — alternative environment contract with explicit
  timestep/discount.

## 3. Classic game and emulator environments

### ALE and Retro

- [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment)
- [Revisiting ALE](https://jair.org/index.php/jair/article/view/11182) — evaluation protocol, modes, and
  sticky actions.
- [Stable-Retro](https://github.com/Farama-Foundation/stable-retro) — maintained Retro fork.
- [Stable-Retro documentation](https://stable-retro.farama.org/)
- [OpenAI Retro](https://github.com/openai/retro) — archived/maintenance predecessor.

### Arbitrary pixels/input precedent

- [OpenAI Universe](https://github.com/openai/universe) — deprecated VNC-based arbitrary application
  wrapper.
- [Universe announcement](https://openai.com/index/universe/) — architecture and intended breadth.
- [Universe starter agent](https://github.com/openai/universe-starter-agent) — real-time latency problem.
- [NVIDIA NitroGen](https://github.com/MineDojo/NitroGen) — generalist pixel-to-gamepad model and Windows
  universal game wrapper.
- [NitroGen paper](https://arxiv.org/abs/2601.02427) — system-clock interception, unified spaces, and
  30-task/10-game evaluation suite.
- [NitroGen NVIDIA project page](https://research.nvidia.com/labs/lpr/publication/magne2026nitrogenopenfoundationmodel/)
- [NitroGen model](https://huggingface.co/nvidia/NitroGen)
- [NitroGen action-labeled dataset](https://huggingface.co/datasets/nvidia/NitroGen)

### MAME

- [MAME Lua scripting](https://docs.mamedev.org/luascript/index.html)
- [MAME Lua memory API](https://docs.mamedev.org/luascript/ref-mem.html)
- [MAME Lua input API](https://docs.mamedev.org/luascript/ref-input.html)
- [MAMEToolkit](https://github.com/M-J-Murray/MAMEToolkit) — Python wrapper with frame, RAM, and actions.
- [ArcadeAI](https://github.com/PlummersSoftwareLLC/ArcadeAI) — Lua/Python TCP loop and structured Tempest
  state.

### Dolphin

- [dolphin-lua-core](https://github.com/TASLabz/dolphin-lua-core) — memory, input, savestates, frame
  callbacks.
- [DolphinEzAI](https://github.com/HugoM25/DolphinEzAI) — generic Python-oriented Dolphin bridge.
- [Wii-RL](https://github.com/VIPTankz/Wii-RL) — Mario Kart Wii RL with parallel instances.
- [Slippi AI](https://github.com/vladfi1/slippi-ai) — Melee imitation and self-play RL.
- [Project Slippi Dolphin](https://github.com/project-slippi/dolphin) — replay/savestate-enabled fork.

### RPCS3/PCSX2

- [RPCS3](https://github.com/RPCS3/rpcs3)
- [RPCS3 Skate 3 page](https://wiki.rpcs3.net/index.php?title=Skate_3) — compatibility/settings/patches.
- [RPCS3 PINE server source](https://github.com/RPCS3/rpcs3/blob/master/3rdparty/pine/pine_server.h)
- [RPCS3 keyboard shortcuts](https://wiki.rpcs3.net/index.php?title=Help:Keyboard_Shortcuts) — pause,
  screenshot, capture, save/load state.
- [mcp-pine](https://github.com/dmang-dev/mcp-pine) — agent-facing PINE memory tooling and documented
  limitations.
- [PS3Sharp](https://github.com/score3229/PS3Sharp) — typed RPCS3/PS3 memory access.

## 4. Native/open game learning platforms

- [ViZDoom](https://github.com/Farama-Foundation/ViZDoom)
- [ViZDoom environments](https://vizdoom.farama.org/environments/default/)
- [ViZDoom low-level game API](https://vizdoom.farama.org/main/api/python/doom_game/)
- [DeepMind Lab](https://github.com/google-deepmind/lab)
- [NetHack Learning Environment](https://github.com/facebookresearch/nle)
- [OpenSpiel](https://github.com/google-deepmind/open_spiel)
- [Melting Pot](https://github.com/google-deepmind/meltingpot)
- [Procgen](https://github.com/openai/procgen)
- [Griddly](https://github.com/Bam4d/Griddly)
- [TextWorld](https://github.com/microsoft/TextWorld)

## 5. Engine-native learning

### Unity

- [Unity ML-Agents repository](https://github.com/Unity-Technologies/ml-agents)
- [Python low-level API](https://docs.unity3d.com/Packages/com.unity.ml-agents@4.1/manual/Python-LLAPI-Documentation.html)
- [Custom side channels](https://docs.unity3d.com/Packages/com.unity.ml-agents@4.1/manual/Custom-SideChannels.html)

### Unreal

- [Unreal Learning Agents API](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Plugins/LearningAgents)
- [Learning Agents Interactor](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Plugins/LearningAgents/ULearningAgentsInteractor)
- [Learning Agents PPO Trainer](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Plugins/LearningAgentsTraining/ULearningAgentsPPOTrainer)

### Godot

- [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents)
- [Custom environment guide](https://github.com/edbeeching/godot_rl_agents/blob/main/docs/CUSTOM_ENV.md)
- [Example environments](https://github.com/edbeeching/godot_rl_agents_examples)

## 6. Minecraft

- [Project Malmo](https://github.com/microsoft/malmo)
- [MineRL](https://github.com/minerllabs/minerl)
- [MineRL interface comparison](https://github.com/minerllabs/minerl/blob/dev/docs/source/notes/interfaces.rst)
- [MineStudio](https://github.com/CraftJarvis/MineStudio)
- [MineStudio paper](https://arxiv.org/abs/2412.18293)
- [MineStudio simulator](https://craftjarvis.github.io/MineStudio/simulator/index.html)
- [MCio Fabric bridge](https://github.com/twoturtles/MCio)
- [MCio Gymnasium controller](https://github.com/twoturtles/mcio_ctrl)
- [CraftGround](https://github.com/yhs0602/CraftGround)
- [Minecraft simulator benchmark](https://github.com/yhs0602/minecraft-simulator-benchmark)
- [Craftium](https://github.com/mikelma/craftium) — Luanti-based Gymnasium/PettingZoo voxel environments.
- [Fabric](https://fabricmc.net/)
- [Fabric example mod](https://github.com/FabricMC/fabric-example-mod)
- [NeoForge](https://neoforged.net/)
- [Mojang mappings background](https://fabricmc.net/wiki/tutorial:mappings)

## 7. Skate 3

- [Skate 3 Recomp](https://github.com/mchughalex/skate3recomp) — ReXGlue static recompilation requiring
  user-owned files.
- [Skate 3 Recomp releases](https://github.com/mchughalex/skate3recomp/releases)
- [Skate 3 Rust engine](https://github.com/SK8-ENGINE/skate-3-rust-engine) — Rust/Bevy reverse-engineering
  project and mod SDK.
- [Skate 3 texture tools](https://github.com/Shellywell123/Skate-3-Texture-Tools)
- [PS3Sharp](https://github.com/score3229/PS3Sharp)
- [QTS3native](https://github.com/l-S4M-l/QTS3native) — Skate 3/RPCS3 process-memory and AOB-scanning
  proof of concept.
- [CH3AT](https://github.com/ckosmic/CH3AT) — Skate 3 BLUS/BLES memory tooling.
- [RPCS3 Skate 3 wiki](https://wiki.rpcs3.net/index.php?title=Skate_3)

An unrelated search result for `THPS3-QB-Extension` concerns Tony Hawk's Pro Skater 3, not EA Skate 3; it
must not be used as Skate 3 evidence.

## 8. MW2 (2009)

- [IW4x client](https://github.com/iw4x/iw4x-client) — source-available custom client requiring an owned
  Steam installation.
- [IW4x documentation](https://docs.iw4x.io/)
- [IW4x Bot Warfare](https://github.com/ineedbots/iw4x_bot_warfare)
- [IW4x toolkit](https://github.com/back1ply/iw4x-toolkit)
- [IW4L](https://github.com/vladtrc/iw4L) — Rust IW4 runtime.
- [IW4L/Skate/Minecraft mashup coverage](https://www.makeuseof.com/rust-game-mashup-brings-mw2-gunplay-into-minecraft-while-doing-skate-3-tricks/)
- [Activision security and enforcement policy](https://support.activision.com/articles/call-of-duty-security-and-enforcement-policy)
  — reason to exclude runtime instrumentation of MWII (2022).

Secondary coverage is used only to locate and contextualize public implementations; architecture claims
should be verified against repositories.

## 9. Elden Ring / FromSoftware

- [ModEngine2](https://github.com/soulsmods/ModEngine2)
- [ModEngine2 Elden Ring configuration](https://github.com/soulsmods/ModEngine2/blob/4f701ccd/installer/dist/config_eldenring.toml)
- [EldenGym](https://github.com/dhmnr/eldengym)
- [EldenGym documentation](https://eldengym.dhmnr.sh/)
- [EldenGym architecture](https://eldengym.dhmnr.sh/development/architecture/)
- [Smithbox](https://github.com/vawser/Smithbox)
- [WitchyBND](https://github.com/ividyon/WitchyBND)
- [DarkScript3](https://github.com/AinTunez/DarkScript3) — EMEVD event script tooling.
- [Seamless modding guide](https://ersc-docs.github.io/seamless-modding/) — useful for ModEngine2 external
  DLL/file-loading behavior, not an RL interface.

### Unverified viral demonstration

- [Minecraft-in-Elden-Ring coverage](https://www.dexerto.com/minecraft/modder-recreates-all-of-minecraft-inside-elden-ring-with-1600-items-and-working-redstone-3413457/)
- [Critical summary of public evidence](https://heldgames.com/guides/minecraft-inside-other-games-trend)

No public code, download, framework description, or independent verification was located. It is evidence
of a claimed demonstration, not a reusable technical route.

## 10. Modding and instrumentation frameworks

- [BepInEx](https://github.com/BepInEx/BepInEx)
- [Harmony](https://github.com/pardeike/Harmony)
- [UE4SS](https://github.com/UE4SS-RE/RE-UE4SS)
- [REFramework](https://github.com/praydog/REFramework)
- [N64Recomp](https://github.com/N64Recomp/N64Recomp)
- [Frida](https://frida.re/)
- [Ghidra](https://github.com/NationalSecurityAgency/ghidra)
- [RenderDoc](https://github.com/baldurk/renderdoc)

These are route components. Their existence does not establish safe support for a particular game or
version.

## 11. Runtime scaling

- [EnvPool](https://github.com/sail-sg/envpool)
- [EnvPool paper](https://arxiv.org/abs/2206.10558)
- [EnvPool Python interface](https://envpool.readthedocs.io/en/stable/content/python_interface.html)
- [Sample Factory](https://github.com/alex-petrenko/sample-factory)
- [Sample Factory sync/async documentation](https://www.samplefactory.dev/07-advanced-topics/sync-async/)
- [Sample Factory configuration](https://www.samplefactory.dev/02-configuration/configuration/)

## 12. Reward and generated-environment research

- [Eureka](https://arxiv.org/abs/2310.12931) — LLM-generated reward programs optimized through policy
  training.
- [Text2Reward](https://arxiv.org/abs/2309.11489) — language-to-reward code.
- [DrEureka](https://arxiv.org/abs/2406.01967) — reward plus domain randomization.
- [OMNI-EPIC](https://arxiv.org/abs/2405.15568) — executable embodied task/environment generation.
- [EnvHarness](https://arxiv.org/abs/2608.19880) — policy-conditioned wrappers preserving the original
  verifier.
- [SPADE](https://arxiv.org/abs/2608.19197) and
  [EvoEnv](https://arxiv.org/abs/2605.14392) — executable environment synthesis.
- [Workspace literature survey](../LLM_GENERATED_LEARNING_ENVIRONMENTS_SURVEY.md) — broader synthesis
  through September 17, 2026.

## 13. Resource selection rules

When implementing:

1. Prefer official docs and current repositories over tutorials.
2. Pin a commit/tag and supported game hash.
3. Confirm license and redistribution terms.
4. Treat search snippets and secondary articles as leads, not specifications.
5. Verify all game-specific offsets, symbols, and behaviors experimentally.
6. Keep unsupported and unverified claims clearly labeled.

