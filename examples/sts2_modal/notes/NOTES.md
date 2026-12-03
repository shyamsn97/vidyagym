# Build Notes (sts2 boss environment)

## Route chosen
Game = Slay the Spire 2 v0.114.0, Godot 4.5.1 mono + .NET 9 (data_sts2_linuxbsd_x86_64/sts2.dll).
Route 1: the game's own mod loader (mods/<id>/<id>.dll + <id>.json). Bridge = C# mod with Harmony,
TCP JSON bridge on VIDYAGYM_BRIDGE_PORT (default 7791), actions via bridge (turn-based: input.mode bridge,
timing until: ready), reset builds a run (Player.CreateForNewRun, RunState.CreateForNewRun,
RunManager.EnterRoomDebug with a boss EncounterModel) from options: character, encounter, act, deck,
relics, potions, potion_slots, max_hp, hp, ascension, seed, fast_mode.
Python (tasks.py) is meant to draw the random boss/deck from the seed and expose all of it as task_kwargs.

## What exists
- vidyagym-sts2/bridge/: C# sources (src/), csproj, build.sh, mod manifest. `vidyagym install` builds and places it (OK).
  Sources were adapted from a pre-existing vidyagym_sts2 mod found in the game's mods/ dir (decompiled with ilspycmd 9.1
  under DOTNET_ROLL_FORWARD=Major); 10 decompiler artifacts fixed by hand. Unverified live.
- decompiled game: notes/decomp, decompiled old mod: notes/oldmod.
- 12 boss encounters in game (RoomType.Boss): AeonglassBoss CeremonialBeastBoss KaiserCrabBoss KnowledgeDemonBoss
  LagavulinMatriarchBoss QueenBoss SoulFyshBoss TestSubjectBoss TheInsatiableBoss TheKinBoss VantomBoss WaterfallGiantBoss.

## Launch failure (blocking)
1. `vidyagym host launch sts2` (native-steam, Vulkan): godot.log stops after
   "Vulkan 1.4.357 - Forward+ - Using Device #0: NVIDIA L4"; RES constant, CPU ~0-40%, no mod-loader log lines, no bridge socket for >3 min.
2. `vidyagym host launch sts2 --via native -- --rendering-driver opengl3` (llvmpipe): log stops after the OpenGL line,
   X screenshot (DISPLAY=:99) = completely black 1920x1080 "Godot" window, log not growing >60s, CPU 0-20%.
Treated as hung per anti-stall rule; stopped with `vidyagym host stop --all`. No further launch attempts (one fallback used).
Untested hypotheses for whoever continues: `-- --nomods` to see if boot completes without the mod loader;
the settings.save mod-consent flag (ModSettings.PlayerAgreedToModLoading) is false on first run, so mods would be
Disabled until set (set from a launch script, with the settings dir in settings_dirs); first-run profile/steam init stall.

## Not done
plugin.py/tasks.py are still the scaffold (TODO), no catalog, no live bridge check, no timing calibration, no baseline policy.

## VidyaGym issues
none observed.

## Repair session (launch fixed)
Root causes of the boot hang, all fixed in bridge/launch.sh (launch command in vidyagym.yaml):
1. FMOD blocks forever without a Pulse/ALSA device on this headless host -> PULSE_SERVER=unix:/nonexistent makes it fail fast.
2. Mods stay Disabled until settings.save mod_settings.mods_enabled=true (user consent) -> launch.sh patches it (settings dir is in settings_dirs, snapshot-restored).
3. Needs native-steam (SteamAppId) - Steamworks otherwise fails.
4. Bridge opened its socket during boot and reset collided with the intro -> bridge now waits for NGame.MainMenu before listening.
Result: BRIDGE OK, start frame verified (Necrobinder vs Soul Fysh, player turn 1), baseline policies/baseline.py wins seed 13
(`vidyagym play sts2/boss --policy policies/baseline.py:make_policy --episodes 4 --seed 10`: 1/4 wins), TRACES OK. step_hz calibrated 4.
Default task is hp_scale=2.0; everything else configurable through task_kwargs (see tasks.Boss docstring).
