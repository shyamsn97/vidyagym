---
name: vidyagym-extend-environment
description: Make a new VidyaGym environment from an existing package by copying it and changing whatever the new environment needs (task, rules, actions, observations, bridge). Use when the user asks for a new task, variant, or rule change in a game that already has a vidyagym-<id>/ package (e.g. "in Minecraft, make the agent cross the course using only a mace").
---

# Extend an environment

Copy the package, then change anything in the copy. The source package is never edited, so it
keeps working exactly as it was qualified.

## 1. Copy

```bash
vidyagym package check vidyagym-minecraft           # the source should print OK
vidyagym new minecraft-mace --from vidyagym-minecraft
#   /workspace/vidyagym-minecraft-mace
#   still named after the source (rename so both can be installed):
#     bridge/launch.py:19
#     vidyagym.yaml:16
```

This copies the source, without build outputs or evidence, to `vidyagym-<new-id>/`. It renames
the id, the Python module, the entry point, and the port, and regenerates the docs. It also copies
`.vidyagym/NOTES.md`, so read it first: it holds what the source build learned.

## 2. Rename game-side names

Change every place listed under "still named after the source" so the two packages don't share
an install: the artifact name, the `install` destination, private instance or save folders in
the launch script, and the bridge's mod or plugin id if the game requires ids to be unique.
Then search the bridge for anything else derived from the old id.

## 3. Change what the new environment needs

Everything is yours to change in the copy: `tasks.py`, the spaces and `NOOP_ACTION` in
`plugin.py`, the bridge, the task ids in `vidyagym.yaml`. Remove what doesn't belong; don't keep
the source's behavior around behind flags. Python stays the source of truth: new task data
(inventory, rules, layout) goes in `reset_options` and the bridge builds it
(`vidyagym-design-task-and-reward`).

```python
class MaceParkour:
    id = "mace-parkour"
    max_steps = 600

    def __init__(self, charges: int = 16):
        self.charges = charges

    def reset_options(self, seed=None):
        self.course = make_course(seed or 0)
        return {
            "course": asdict(self.course),
            "inventory": [
                {"slot": 0, "item": "minecraft:wind_charge", "count": self.charges},
                {"slot": 1, "item": "minecraft:mace"},
            ],
        }
```

A control that doesn't exist in this environment, such as walking in a mace-only task, is
removed from `ACTION_SPACE` and from the bridge, not disabled.

## 4. Build, play, qualify

```bash
vidyagym install vidyagym-minecraft-mace --json
vidyagym bridge check minecraft-mace
vidyagym frames minecraft-mace/mace-parkour --out frames
```

Play every task in a session and qualify it (`vidyagym-qualify-environment`), writing
`evidence/qualification/<task>.json`. Record a trace, then run `pytest`, `vidyagym docs .`, and
`vidyagym package check .`, which must print `OK`.

Never edit the source package or hand-edit `evidence/`.
