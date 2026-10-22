"""`vidyagym new`: scaffold the canonical environment package layout."""

from __future__ import annotations

import json
import os
from pathlib import Path

from vidyagym import __version__
from vidyagym.package.loader import module_name
from vidyagym.package.manifest import MANIFEST_NAME

MANIFEST = """\
# vidyagym.yaml: read by `vidyagym install`, the launcher, and make(). Schema: `vidyagym schema`.
id: {id}
display_name: {display_name}
# What the game binary is (windows | macos | linux | any); picks native, CrossOver, or Proton.
platform: {platform}
# Host tools checked by install, e.g. ["java>=21"].
requires: []
# Candidate game install dirs, first existing wins; ~ and $VARS expand.
game_dir: {game_dir}
# Builds the bridge, run in this directory, e.g. ["./gradlew", "build"].
# build: []
# Copies the built artifact into game_dir, e.g. {{from: bridge/build/libs/*.jar, to: mods/}}.
# install: {{}}
# Starts game + bridge, run in this directory. Expands {{port}}, {{game_dir}}, {{python}}.
# launch: []
port: {port}
ready_timeout_s: 180
tasks:
  {task}: TODO one-line description of the task.
# Known limitations, shown in README.md and INSTALLATION.md.
notes: []
# Extra "symptom": "fix" entries for INSTALLATION.md.
troubleshooting: {{}}
"""

PYPROJECT = """\
[project]
name = "vidyagym-{id}"
version = "0.1.0"
description = "VidyaGym environment package for {display_name}"
requires-python = ">=3.11"
dependencies = ["vidyagym>={vidyagym_version}"]

[project.entry-points."vidyagym.adapters"]
{id} = "{module}.plugin:plugin"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/{module}"]

[tool.pytest.ini_options]
markers = ["live: needs the real game (run with -m live)"]
addopts = "-m 'not live'"
pythonpath = ["src"]
"""

PLUGIN = '''\
"""Spaces and plugin for the {id} environment."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from vidyagym import SimplePlugin

from .tasks import TASKS

MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"

# Standard observation: "pixels" (RGB frame from the bridge) + "state" (named game values).
OBSERVATION_SPACE = gym.spaces.Dict(
    {{
        "pixels": gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8),
        "state": gym.spaces.Dict(
            {{
                # TODO: the values the bridge sends in "state"
                "x": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32),
            }}
        ),
    }}
)

# TODO: the actions the bridge accepts
ACTION_SPACE = gym.spaces.Dict({{"move": gym.spaces.Discrete(3)}})
# The action that does nothing; qualification checks that doing nothing earns nothing.
NOOP_ACTION = {{"move": 0}}

plugin = SimplePlugin.from_manifest(
    MANIFEST,
    observation_space=OBSERVATION_SPACE,
    action_space=ACTION_SPACE,
    tasks=TASKS,
    noop_action=NOOP_ACTION,
)
'''

TASKS = '''\
"""Tasks: start conditions, reward, and termination. They never touch the game directly.

This file is the source of truth for task data: layouts, spawn, goal, and every parameter live
here and reach the bridge through `reset_options`. The bridge builds what it is sent.
"""

import random
from dataclasses import asdict, dataclass
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition


@dataclass(frozen=True)
class Course:
    # TODO: everything the bridge needs to build the start state
    spawn: tuple[float, float, float]
    goal: tuple[float, float, float]
    blocks: list[tuple[int, int, int, str]]  # x, y, z, block id


def make_course(seed: int, length: int) -> Course:
    """Deterministic per seed. TODO: generate the real layout."""

    rng = random.Random(seed)
    x, blocks = 0, []
    while x < length:
        blocks += [(x + k, 0, 0, "floor") for k in range(rng.randint(2, 4))]
        x = blocks[-1][0] + 1 + rng.randint(1, 2)
    end = blocks[-1][0]
    return Course(spawn=(0.5, 1.0, 0.5), goal=(end + 0.5, 1.0, 0.5), blocks=blocks)


class {task_class}:
    id = "{task}"
    max_steps = 1000

    def __init__(self, length: int = 40):
        # Task parameters; variants are new TASKS entries, users pass `task_kwargs` to make().
        self.length = length

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        # The full spec of the start state, sent to the bridge's reset command.
        self.course = make_course(seed or 0, self.length)
        return {{"course": asdict(self.course)}}

    def begin(self, initial: ResetResult) -> None:
        self.best_x = float(initial.observation["state"]["x"])

    def describe(self, state: Any) -> str:
        # The text observation: what a player needs to decide, in printable ASCII.
        x = float(state["x"])
        return f"You are at x={{x:.1f}}. The goal is {{self.course.goal[0] - x:.1f}} ahead."

    def evaluate(self, transition: Transition) -> TaskResult:
        x = float(transition.observation["state"]["x"])
        gained = max(0.0, x - self.best_x)
        self.best_x = max(self.best_x, x)
        kinds = {{event.kind for event in transition.events}}
        success = "goal_reached" in kinds  # TODO: real event names from the bridge
        failed = "failed" in kinds
        x0, x1 = self.course.spawn[0], self.course.goal[0]
        fraction = (x - x0) / (x1 - x0)
        return TaskResult(
            reward_terms={{
                "progress": gained,
                "success": 10.0 if success else 0.0,
                "failure": -1.0 if failed else 0.0,
            }},
            terminated=success or failed,
            reason="success" if success else ("failure" if failed else None),
            metrics={{"x": x}},
            # Optional: fraction of the way to success, reported in info["progress"].
            progress=1.0 if success else min(max(fraction, 0.0), 0.99),
            success=success,
        )


TASKS = {{"{task}": {task_class}}}
'''

TEST_TASKS = '''\
"""Offline task tests: replay recorded traces (no game needed)."""

from pathlib import Path

import pytest

from vidyagym.package.traces import replay
from {module}.plugin import OBSERVATION_SPACE
from {module}.tasks import TASKS

TRACES = sorted((Path(__file__).parents[1] / "evidence" / "traces").glob("*.jsonl"))


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_tasks_construct(task_id):
    task = TASKS[task_id]()
    assert task.id == task_id
    assert task.max_steps is None or task.max_steps > 0


@pytest.mark.parametrize("trace", TRACES, ids=[t.name for t in TRACES])
@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_trace_replay_is_stable(task_id, trace):
    first = replay(TASKS[task_id](), trace, OBSERVATION_SPACE)
    second = replay(TASKS[task_id](), trace, OBSERVATION_SPACE)
    assert [r.reward for r in first] == [r.reward for r in second]
'''

TEST_LIVE = '''\
"""Live tests against the real game through the bridge (`pytest -m live`)."""

import pytest

import vidyagym
from vidyagym.qualification import qualify

pytestmark = pytest.mark.live


def test_rollout():
    env = vidyagym.make("{id}/{task}")
    try:
        observation, info = env.reset(seed=0)
        assert observation in env.observation_space
        for _ in range(20):
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            assert observation in env.observation_space
            if terminated or truncated:
                break
    finally:
        env.close()


def test_qualifies():
    report = qualify("{id}/{task}")
    assert report.passed, report.model_dump()
'''

BRIDGE_README = """\
# Bridge

Game-side source for the {id} environment: a mod, plugin, script, or helper process that speaks
the VidyaGym bridge protocol (see `PROTOCOL.md`, or run `vidyagym bridge spec`).

Only source goes here. Build outputs, game files, and downloaded dependencies are gitignored.
"""

GITIGNORE = """\
.vidyagym/
build/
run/
.gradle/
bin/
obj/
*.log
__pycache__/
*.egg-info/
.venv/
"""


def _class_name(task: str) -> str:
    return (
        "".join(part.capitalize() for part in task.replace("-", "_").split("_"))
        or "Task"
    )


def portable_path(path: str) -> str:
    """`/Users/me/Games/X` -> `~/Games/X`, so manifests carry no personal absolute paths."""

    home = str(Path.home())
    expanded = os.path.expanduser(path)
    if expanded == home or expanded.startswith(home + os.sep):
        return "~" + expanded[len(home) :]
    return path


def scaffold(
    adapter_id: str,
    directory: str | Path,
    *,
    platform: str = "any",
    port: int = 7777,
    task: str = "main",
    display_name: str | None = None,
    game_dir: str | None = None,
    force: bool = False,
) -> list[Path]:
    root = Path(directory).expanduser().resolve()
    if (root / MANIFEST_NAME).exists() and not force:
        raise FileExistsError(f"{root / MANIFEST_NAME} already exists")
    module = module_name(adapter_id)
    values = {
        "id": adapter_id,
        "display_name": display_name or adapter_id,
        "game_dir": json.dumps([portable_path(game_dir)] if game_dir else []),
        "platform": platform,
        "port": port,
        "task": task,
        "task_class": _class_name(task),
        "module": module,
        "vidyagym_version": __version__,
    }
    from vidyagym.bridge import __file__ as bridge_init

    files = {
        MANIFEST_NAME: MANIFEST.format(**values),
        "pyproject.toml": PYPROJECT.format(**values),
        ".gitignore": GITIGNORE,
        f"src/{module}/__init__.py": f'"""VidyaGym environment package for {adapter_id}."""\n',
        f"src/{module}/plugin.py": PLUGIN.format(**values),
        f"src/{module}/tasks.py": TASKS.format(**values),
        "tests/test_tasks.py": TEST_TASKS.format(**values),
        "tests/test_live.py": TEST_LIVE.format(**values),
        "bridge/README.md": BRIDGE_README.format(**values),
        "bridge/PROTOCOL.md": (Path(bridge_init).parent / "PROTOCOL.md").read_text(
            encoding="utf-8"
        ),
        "evidence/traces/.gitkeep": "",
        ".vidyagym/NOTES.md": "# Build notes\n\nWorking notes and experiments. Never packaged.\n",
    }
    written = []
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(path)
    from vidyagym.package.docs import write_docs

    written += write_docs(root)
    return written
