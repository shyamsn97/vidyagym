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


class TemplateTask:
    id = "template-task"
    max_steps = 1000

    def __init__(self, length: int = 40):
        # Task parameters; variants are new TASKS entries, users pass `task_kwargs` to make().
        self.length = length

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        # The full spec of the start state, sent to the bridge's reset command.
        self.course = make_course(seed or 0, self.length)
        return {"course": asdict(self.course)}

    def begin(self, initial: ResetResult) -> None:
        self.best_x = float(initial.observation["state"]["x"])

    def describe(self, state: Any) -> str:
        # The text observation: what a player needs to decide, in printable ASCII.
        x = float(state["x"])
        return f"You are at x={x:.1f}. The goal is {self.course.goal[0] - x:.1f} ahead."

    def evaluate(self, transition: Transition) -> TaskResult:
        x = float(transition.observation["state"]["x"])
        gained = max(0.0, x - self.best_x)
        self.best_x = max(self.best_x, x)
        kinds = {event.kind for event in transition.events}
        success = "goal_reached" in kinds  # TODO: real event names from the bridge
        failed = "failed" in kinds
        x0, x1 = self.course.spawn[0], self.course.goal[0]
        fraction = (x - x0) / (x1 - x0)
        return TaskResult(
            reward_terms={
                "progress": gained,
                "success": 10.0 if success else 0.0,
                "failure": -1.0 if failed else 0.0,
            },
            terminated=success or failed,
            reason="success" if success else ("failure" if failed else None),
            metrics={"x": x},
            # Optional: fraction of the way to success, reported in info["progress"].
            progress=1.0 if success else min(max(fraction, 0.0), 0.99),
            success=success,
        )


TASKS = {"template-task": TemplateTask}
