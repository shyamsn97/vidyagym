"""Offline task tests: replay recorded traces (no game needed)."""

from pathlib import Path

import pytest

from vidyagym.gym.traces import replay
from vidyagym_minecraft.plugin import OBSERVATION_SPACE
from vidyagym_minecraft.tasks import TASKS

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


# Configuration: everything is a Parkour(...) argument and reaches the bridge through reset_options.

import math

from vidyagym import ResetResult, Transition
from vidyagym.schemas import GameEvent
from vidyagym_minecraft.tasks import Parkour


def _state(x, y, z, on_ground=1, health=20.0):
    return {"x": x, "y": y, "z": z, "vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw": -90.0,
            "pitch": 20.0, "on_ground": on_ground, "sprinting": 0, "health": health}


def _begin(task, seed=0):
    task.reset_options(seed)
    sx, sy, sz = task.course.spawn
    task.begin(ResetResult(observation={"state": _state(sx, sy, sz)}))
    return task


def test_layout_is_seeded():
    a, b = Parkour().reset_options(1), Parkour().reset_options(1)
    assert a == b
    assert Parkour().reset_options(2)["course"] != a["course"]
    fixed = Parkour(randomize=False, layout_seed=7)
    assert fixed.reset_options(1) == fixed.reset_options(2)


def test_kwargs_reach_the_spec():
    task = Parkour(platforms=4, block=["oak_planks", "glass"], goal_block="diamond_block",
                   effects={"jump_boost": 2}, time=18000, weather="thunder", fall_damage=True,
                   fov=90, hide_hud=True, render_distance=4, yaw=-45, pitch=0, origin=(100, 64, -50))
    spec = task.reset_options(3)
    assert len(task.course.platforms) == 5
    assert {b[3] for b in spec["course"]["blocks"]} <= {
        "minecraft:lime_concrete", "minecraft:oak_planks", "minecraft:glass", "minecraft:diamond_block"}
    assert spec["course"]["blocks"][0][:3] == [100, 64, -50]
    assert spec["course"]["yaw"] == -45 and spec["course"]["pitch"] == 0
    assert spec["player"]["effects"] == {"minecraft:jump_boost": 2}
    assert spec["world"] == {"time": 18000, "weather": "thunder", "fall_damage": True}
    assert spec["client"] == {"fov": 90, "hide_hud": True, "render_distance": 4}


def test_custom_course():
    course = {"platforms": [
        {"x": 0, "y": 80, "z": 0, "width": 2, "depth": 2, "block": "minecraft:stone"},
        {"x": 4, "y": 80, "z": 0, "width": 2, "depth": 2, "block": "minecraft:gold_block"},
    ]}
    task = Parkour(course=course)
    spec = task.reset_options(5)
    assert spec["course"]["spawn"] == [1.0, 81.0, 1.0]
    assert len(spec["course"]["blocks"]) == 8


def test_jumps_fit_max_jump():
    for seed in range(50):
        task = Parkour(platforms=12, gap=(1, 5), drift=(-2, 2), rise=(-1, 1))
        task.reset_options(seed)
        for a, b in zip(task.course.platforms, task.course.platforms[1:]):
            dx = b.x - (a.x + a.width)
            lateral = max(0, b.z - (a.z + a.depth), a.z - (b.z + b.depth))
            assert math.hypot(dx, lateral) + max(b.y - a.y, 0) <= task.layout["max_jump"] or dx == 1


def test_reward_progress_success_and_fall():
    task = _begin(Parkour(rewards={"progress": 10.0, "success": 5.0, "fall": -2.0, "step": -0.01}))
    sx, sy, sz = task.course.spawn
    still = task.evaluate(Transition(observation={"state": _state(sx, sy, sz)}))
    assert still.reward == -0.01 and not still.terminated
    gx, gz = task.course.goal.center
    win = task.evaluate(Transition(observation={"state": _state(gx, task.course.goal.top, gz)}))
    assert win.success and win.terminated and win.reward_terms["success"] == 5.0
    assert win.reward_terms["progress"] > 9.0

    task = _begin(Parkour(fall_depth=2.0))
    fell = task.evaluate(Transition(observation={"state": _state(sx + 3, task.lowest - 2.5, sz, on_ground=0)}))
    assert fell.terminated and fell.reason == "fell" and fell.reward_terms["progress"] == 0.0

    task = _begin(Parkour())
    died = task.evaluate(Transition(observation={"state": _state(sx, sy, sz)},
                                    events=(GameEvent(seq=0, kind="died"),)))
    assert died.terminated and not died.success
