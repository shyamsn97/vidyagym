# Case studies

Each section below gives the route, the pipeline, and the facts that took time to find.

## Terraria: homing missiles, a tactical nuke, new enemies, a boss

**Route: loader API (tModLoader).** Terraria is a .NET (XNA/FNA) game, and tModLoader is the official
community loader. It is a free Steam app, id 1281930. Content is written in C# as subclasses: `ModItem`,
`ModProjectile`, `ModNPC`, `ModSystem`, `ModPlayer`, `ModCommand`.

**Pipeline**
1. Recon: `um scan terraria` → XNA/FNA .NET, no anti-cheat, known route tModLoader.
2. Source of truth: decompile `Terraria.exe` with `ilspycmd` into `~/terraria-decomp`, outside git. Read
   vanilla AI there (e.g. `NPC.AI_004` for the Eye of Cthulhu, `aiStyle` numbers). tModLoader's own
   decompiled base (1.4.4.9) was diffed against vanilla 1.4.5.8 to confirm the logic matched. The only
   differences were refactors.
3. Lab: tModLoader launched with `-tmlsavedirectory C:\dev\tModLoader\lab` so the user's real characters and
   worlds are never touched. A lab character is created in code if missing. `-skipselect Char:World` jumps
   straight into a world.
4. Content: weapons as `ModItem` + `ModProjectile`, enemies as `ModNPC` with custom `AI()`, a boss with two
   phases, a boss bar, music and loot. A scripted showcase `ModSystem` spawns waves and runs the camera.
5. Verify: the game's `client.log`, screenshots of the window, and a deterministic scripted scene.
6. Showcase: recorded from inside the mod (ffmpeg gfxcapture of its own window, with process-loopback audio),
   muxed with QPC timestamps, then cut to about 30 s.

**Facts that cost time**
- NPC frame height comes from `texture height / Main.npcFrameCount`, so any consistent frame size works.
  Vertical strips are the convention.
- **Sprite orientation:**
  - items point right;
  - NPC sprites face left, and the engine flips them;
  - a projectile's rotation 0 means pointing right, unless you draw it yourself in `PreDraw`.
- Vanilla "fighter" AI (aiStyle 3) flees in daylight. A daytime walker enemy needed custom AI.
- `Main.instance.InactiveSleepTime = TimeSpan.Zero` keeps the game at full speed when its window isn't
  focused, which matters for automated takes.
- **Recording:** don't read the back buffer from inside the game. FNA3D's D3D11 `ReadBackbuffer` leaked a
  full-size staging texture per call, 17 GB in one take. Capture the window from outside instead: ffmpeg
  `gfxcapture=hwnd=...`.
- FAudio talks to WASAPI directly, so `SDL_AUDIODRIVER` tricks do nothing. Use process-loopback capture of
  the game's PID (`um/ps1/ProcLoopback.ps1`).
- **Stopping ffmpeg:** never block the game's main thread while ffmpeg stops. gfxcapture stalls on a frozen
  window and never reads the 'q'. Send 'q', then wait off-thread.
- Write `.mkv` while recording: it survives a kill, where an mp4 would lose its index.
- Explosive takes crater the showcase world. Restore the pristine copy before each take (`um backup`).
- tModLoader refuses to start unless the free tModLoader app is in the Steam library. Install it; never
  patch the check.
- A float-exact port of game logic (for a simulator) must use float32 constants: `0.2f` isn't `0.2`.
- **Process safety:** never `pkill -f <pattern>` from an agent shell. The pattern matches the agent's own
  command line and kills it. Kill by exact PID.

## Minecraft inside GTA V: a passthrough mashup

**Route: passthrough.** Real Minecraft Java 26.3 (a Fabric mod) runs next to GTA V story mode (a
ScriptHookV ASI + ReShade add-on). They exchange camera, ground, input and events over a local WebSocket, and
Minecraft's colour + depth frames over shared memory. The depth-tested composite happens in GTA's frame.
Code: `examples/minecraft-gta5-passthrough`.

**Facts that cost time** (the full list, with causes and fixes, is in
`knowledge/games/gta-v/minecraft-passthrough.md`):
- **Minecraft 26.3's GL backend:** it leaves the read buffer at `GL_NONE` after a depth readback. Colour
  readbacks fail until it's restored.
- **ReShade:** it must load through GTA's ASI loader, because the system `dxgi.dll` wins over a proxy.
- **Blocks one frame ahead:** the script reads the camera for the frame being prepared, so re-project
  Minecraft to the previous pose.
- **Timing:** everything is timed with the same high-resolution clock on both sides (Java `nanoTime` = QPC);
  `GetTickCount` judders.
- **Guns vs weapons:** host-game guns on a guest avatar looked wrong. Guest weapons with host-game effects
  (arrows → GTA bullets, fireworks → GTA explosions) worked.
- **The human at the keyboard:** never focus GTA's landing page while they're typing. Keystrokes there
  nearly started GTA Online with a modified game. ScriptHookV blocked it.

## What the 2026 AI mashup wave added

These projects appeared on X in September 2026: skateboarding in MW2, Minecraft inside Skyrim, Elden Ring
and Mario 64, Black Ops 2 inside Minecraft, a Majora's Mask recomp extended by Opus. See the
**mashup-mods** skill.
- **The biggest ones are reimplementations, not injection hacks.**
  - IW4L is a Rust MW2 runtime that reads the user's own MW2 files.
  - The Skate 3 Rust engine was built against a static recomp as its oracle.
  - Minecraft comes from a Rust rewrite.

  The fusion then happens in one process. Nothing from the original games is committed.
- **"Passthrough" mods** run both games at once, with a mod in each that talks over local IPC. The guest's
  geometry goes into the host's renderer; collisions go back to the guest.
- **Long agent runs survive through:**
  - hard oracles: scripted game runs with screenshots and dumps, byte-matching, build-and-verify;
  - an on-disk journal;
  - bounded attempts (circuit breakers);
  - a human for playtesting.
