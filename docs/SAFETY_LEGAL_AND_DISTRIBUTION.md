# Safety, Legal Boundaries, and Distribution

This is an engineering policy, not legal advice. Laws, EULAs, platform rules, and mod policies differ by
jurisdiction and game. A public project needs counsel for its actual distribution model.

## 1. Bright-line operating policy

VidyaGym supports:

- games the user owns;
- single-player/offline operation;
- private servers the user controls when the game's rules permit modding;
- official modding/editor/plugin APIs;
- community offline loaders with a well-established legitimate route;
- emulation from user-owned dumps;
- source ports/reimplementations that require the user's original data.

VidyaGym does not support:

- public competitive automation;
- bots in public multiplayer;
- aimbots, ESP, recoil, movement, economy, or packet cheats;
- anti-cheat disabling or evasion;
- DRM or ownership-check bypass;
- account, hardware-ID, ban, or entitlement spoofing;
- leaked source, SDKs, symbols, or builds;
- downloading ROMs, ISOs, executables, or retail assets.

An RL research framing does not make multiplayer instrumentation safe or acceptable.

## 2. Anti-cheat boundary

Kernel and user-mode anti-cheat are stop signs for injection, debugging, memory scanning, and automated
input against the protected client. Examples include Ricochet, Easy Anti-Cheat, BattlEye, Vanguard, EA
Javelin, ACE, nProtect, XIGNCODE, and mhyprot.

Allowed:

- a publisher-supported offline mode;
- an offline launcher that intentionally starts without anti-cheat, such as the established ModEngine2
  Elden Ring route;
- official tools, Workshop, creative/editor modes;
- an open reimplementation that loads user-owned data and never connects to protected services.

The scanner detecting no local anti-cheat file is not proof of safety. Protection may live in a launcher,
service, kernel driver, or server. Online/live-service titles default to unsupported until an explicit
offline route is verified.

## 3. Ownership and bring-your-own-files

The environment bundle records hashes and provides adapters, patches, and conversion recipes. It does not
contain the user's game.

Install flow:

1. locate the user's game through the store/library or user path;
2. verify supported hashes/title ID;
3. generate local derived files from that installation;
4. store those files outside the source/distribution directory;
5. launch only while ownership-bound files remain present.

For console games, the user supplies a dump from media they own. The project does not help source retail
images.

## 4. Decompiled information

Decompilation and reverse engineering may be useful for interoperability, debugging, or research, but
the legal position varies.

Engineering rules:

- keep decompiler output outside the repository;
- never commit or publish decompiled source;
- record facts and independently written interface code, not copied expressions or large structural
  translations;
- prefer public APIs, mappings, symbols, and community documentation;
- use clean-room separation when reimplementing substantial behavior;
- do not use leaked code or proprietary SDKs;
- ship source patches or a converter that acts on the user's copy where appropriate.

Facts such as field offsets, protocol formats, and behavioral traces can still be version-sensitive and
should have provenance. “AI generated” does not cleanse copied expression.

## 5. Static recompilation and reimplementation

These are distinct:

- **Clean/open reimplementation:** newly written engine/runtime reproduces behavior and loads original user
  data.
- **Static recompilation:** machine code is translated or lifted into a native build/runtime.

Both can avoid distributing assets. Static recompilation may still produce derived code closely tied to the
original executable, so “users provide their own assets” is not a complete legal analysis. Follow the
specific project's license, conversion model, and counsel.

For research architecture, both are high-control backends. For distribution, they require separate review.

## 6. Saves, savestates, and checkpoints

Saves and emulator savestates can include:

- copyrighted game data or memory;
- user identifiers;
- store/account data;
- machine paths;
- personal progress.

Therefore:

- checkpoints are local by default;
- source control stores recipes and expected fingerprints, not checkpoint bytes;
- a public benchmark distributes task setup code or patches when possible;
- user saves are backed up before first modified launch;
- each environment instance uses an isolated lab profile;
- destructive tasks restore from a pristine local template.

## 7. Process and machine safety

- Kill only exact child PIDs owned by the supervisor.
- Never wildcard-kill game/store processes.
- Bind bridges to local-only IPC; loopback TCP requires a launch token.
- Do not expose generic memory read/write primitives to an untrusted policy.
- Run generated native code only after review and preferably in a disposable VM/profile.
- Lock dependency and loader versions and verify release signatures/hashes where available.
- Back up registry/config/save changes and produce uninstall instructions.
- Keep input scoped to the game; virtual controller APIs are preferable to global mouse/keyboard control.
- Ask before sustained input automation on an attended machine.
- Apply CPU, memory, disk, GPU, and wall-clock quotas to rollout processes.

## 8. Policy and trainer containment

The trained policy is untrusted:

- it emits only values accepted by the declared action schema;
- it cannot call bridge debug/admin methods;
- it cannot read hidden benchmark fields;
- it cannot access network, filesystem, process, or memory APIs through `info`;
- malformed values, NaNs, oversized messages, and action floods are rejected;
- the environment owns timeouts and process cleanup.

The Builder agent is also untrusted during code generation:

- no secrets in its execution environment;
- network allowlist for research/install sources;
- no automatic execution of arbitrary mod downloads;
- diff and static scan before loader/native installation;
- all external changes recorded in a manifest.

## 9. Distribution checklist

Before publication:

- [ ] Supported game versions and hashes are explicit.
- [ ] User must provide their own game/dump.
- [ ] No retail binary, asset, save, savestate, cache, or extracted data is included.
- [ ] No decompiled source or leaked symbol/source name is included.
- [ ] Third-party code licenses and notices are satisfied.
- [ ] Loader and mod framework licenses permit the distribution.
- [ ] Checkpoint generation is local.
- [ ] Offline-only launch is enforced and documented.
- [ ] Bridge networking is local and authenticated.
- [ ] Removal and save-restore instructions are tested.
- [ ] Generated artifacts and model outputs were scanned for secrets and retail file matches.
- [ ] Publication is a deliberate human action.

## 10. Game-specific implications

### Skate 3

Use a legally obtained PS3/Xbox 360 dump. Do not package the dump, `default.xex`, generated retail-derived
assets, or savestates. Follow RPCS3/ReXGlue/recomp project requirements.

### MW2

IW4x requires an owned MW2 (2009) installation. Restrict experiments to offline/local/private controlled
matches. Modern Call of Duty protected multiplayer is out of scope.

### Minecraft

Use official mappings and loader toolchains. Respect Mojang/Microsoft usage and asset distribution rules.
Do not publish client hacks for public servers or train bots against servers without permission.

### Elden Ring

Launch through the established offline mod route with EAC disabled by that route. Never connect a modded
client to official online services. Use a separate lab save and do not distribute it.

## 11. Why these restrictions improve the research

The offline/owned-file constraint is not merely defensive. It produces:

- stable, version-pinned environments;
- reproducible local state;
- no uncontrolled human opponents;
- permission to reset and instrument aggressively;
- publishable adapters separated from game content;
- clearer provenance and benchmark identity.

The system should fail closed. “Unsupported safely” is a successful recon result.

