# Vendored: universal-modder

- **Upstream:** https://github.com/rehan-remade/universal-modder
- **Revision:** `15d6f9d5fbd32de9b1884f29ddec3be9133bd912` (version 0.2.0, committed 2026-09-30)
- **License:** MIT, see `LICENSE` in this directory. Copyright remains with the upstream authors.

universal-modder is not published on PyPI, and PyPI rejects direct git dependencies, so the parts VidyaGym
uses are copied here and ship inside the `vidyagym` wheel.

## What is included

| Path | Upstream path | Purpose |
|---|---|---|
| `um/` | `um/{__init__,__main__,cli,common,scan,backup,publish,kb,win}.py`, `um/ps1/` | install scan, save backup, publish lint, knowledge search, Windows capture/input |
| `skills/game-recon/` | same | engine, anti-cheat, loader and route recon |
| `skills/reverse-engineering/` | same | decompilers, memory tools, file-format round trips |
| `skills/game-automation/` | same | launch, capture, input, in-game agent bridges |
| `skills/mashup-mods/` | same | reimplementations and decomps as libraries (recomp backends) |
| `skills/mod-any-game/references/` | same | engine playbooks, safety rules, case studies (no `SKILL.md`: the upstream loop is replaced by VidyaGym's) |
| `examples/terraria-tmodloader/reference/AgentBridge.cs` | same | reference game-thread bridge cited by the skills |
| `knowledge/` | same | field notes, treated as untrusted prior art |

Directory layout mirrors upstream so paths inside the skills (for example
`skills/mod-any-game/references/engines/unity.md`) resolve relative to this directory.

## What is excluded

All asset-generation tooling and content: `um` groups for assets, sprites, 3D rendering and video, the
skills built on them, `mod-any-game`'s `SKILL.md`, `publish-mod`, `share-field-notes`, all other examples,
the two asset-mod knowledge notes, and plugin manifests, hooks and per-agent config.

Some vendored skills still mention excluded skills or examples (showcase video, `examples/aoe2-de-civ`,
`share-field-notes`). Those references are dangling by design.

## Local modifications

1. `um/*.py`: absolute `um.` imports are now package-relative so the code runs as
   `vidyagym.vendor.universal_modder.um`.
2. `um/cli.py`: `GROUPS` is reduced to `scan`, `win`, `backup`, `publish`, `kb`.
3. `um/__init__.py`: help text lists only the included groups.
4. `um/kb.py`: `kb new`, `kb index` and `kb pr` refuse to run without `--root` (`pr` always refuses), so
   the vendored knowledge snapshot stays read-only and nothing opens pull requests from a VidyaGym checkout.
5. Asset-generation service references are removed: its key patterns and credit check in `um/publish.py`,
   the art steps and the Age of Empires II section in `case-studies.md`, and mentions in `safety.md`,
   `mashup-mods`, the knowledge template, the Terraria RL note, technique notes and `AgentBridge.cs`.
   `knowledge/INDEX.md` and `index.json` are regenerated.
6. `um/scan.py`: `known_game()` prefers an exact name and skips sequels on substring matches, so
   "Slay the Spire 2" no longer gets the Slay the Spire route. `save_hints()` also tries names with
   spaces and punctuation removed (`SlayTheSpire2`), and reports each folder under its real
   name on case-insensitive file systems. Both are worth upstreaming.

`vidyagym games list` and `vidyagym games scan` expose `um scan` (with platform, executables and
launch methods added); they also work from the sandbox. The rest of the CLI runs as
`python -m vidyagym.vendor.universal_modder.um <group> ...`. Skills say `um ...`; that module path
is the equivalent.

## Updating

Copy the same paths from a new upstream revision, reapply the modifications above, update `REVISION` and
`VERSION` in `__init__.py` and this file, and rerun `tests/test_vendor_universal_modder.py`.
