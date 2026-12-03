"""Offline task tests: replay recorded traces (no game needed)."""

from pathlib import Path

import pytest

from vidyagym.gym.traces import replay
from vidyagym_vampire_survivors.plugin import OBSERVATION_SPACE
from vidyagym_vampire_survivors.tasks import TASKS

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
