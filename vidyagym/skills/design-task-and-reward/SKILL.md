---
name: vidyagym-design-task-and-reward
description: Design a VidyaGym task (start state, progress, success, failure, reward, horizon) in tasks.py. Use once the bridge exposes the signals and reset the task needs.
---

# Design a task and reward

A task is a class in `tasks.py` with `id`, `max_steps`, `reset_options(seed, start)`,
`begin(initial)`, and `evaluate(transition) -> TaskResult`. The same id and a one-line
description go under `tasks:` in `vidyagym.yaml`. Tasks never talk to the game; they read
`transition.observation["state"]` and `transition.events`.

## Choose the task

For a vague request, pick something bounded, visually obvious, resettable, and checkable from
game signals: reach a goal, survive N seconds, collect K items, clear a course. Put the start
state and any randomization in `reset_options` (deterministic per seed).

## Python is the source of truth

Every piece of task data lives in `tasks.py`: the layout, spawn, goal, obstacles, sizes, and
difficulty. `reset_options` sends all of it to the bridge, which builds what it is sent and holds
no task constants of its own. Progress and reward read the same object that was sent, so they
can never disagree with the world. Never write a layout, goal, or task parameter in bridge code;
if the bridge needs it, it belongs in the spec.

```python
@dataclass(frozen=True)
class Course:
    spawn: tuple[float, float, float]
    goal: tuple[float, float, float]
    blocks: list[tuple[int, int, int, str]]  # x, y, z, block id


def make_course(seed: int, platforms: int, gaps: tuple[int, int]) -> Course:
    rng = random.Random(seed)
    ...  # deterministic per seed


class Parkour:
    id = "parkour"
    max_steps = 400

    def __init__(self, platforms: int = 9, gaps: tuple[int, int] = (1, 3)):
        self.platforms, self.gaps = platforms, gaps

    def reset_options(self, seed=None, start=0.0):
        self.course = make_course(seed or 0, self.platforms, self.gaps)
        x0, x1 = self.course.spawn[0], self.course.goal[0]
        return {"course": asdict(self.course), "start_x": x0 + start * (x1 - x0)}

    def evaluate(self, transition):
        x = float(transition.observation["state"]["x"])
        x0, x1 = self.course.spawn[0], self.course.goal[0]
        progress = (x - x0) / (x1 - x0)  # the same course the bridge built
        ...
```

Parameters go on `__init__`, so variants need no game-side change:

```python
tasks={"parkour": Parkour, "parkour-hard": lambda: Parkour(platforms=15, gaps=(2, 4))}
```

Users can also pass them: `vidyagym.make("<id>/parkour", task_kwargs={"gaps": (2, 4)})`. Vary
the layout with the seed whenever the game allows it; `qualify` checks that different specs build
different worlds (`spec_drives_world`).

## Progress, success, and start

Every task reports these; `vidyagym qualify` uses them to check the task without solving it.

- **`progress`** in `TaskResult`: how far the episode is toward success, from 0.0 to 1.0. It is
  1.0 exactly when the task succeeds and below 1.0 otherwise. Compute it from the finest
  continuous quantity the game has (distance along the path to the goal, health removed, time
  survived), never from counted milestones (platforms, checkpoints, rooms) when a continuous one
  exists. If the bridge doesn't expose one, add it there first (`vidyagym-discover-game-signals`).
- **`success`** in `TaskResult`: true on the step the task is won.
- **`start`** in `reset_options(seed, start=0.0)`: begin the episode at that progress point, as if
  it had been played there (same position, a plausible velocity, the rest of the course
  unchanged). `start=0.0` is the real task.

## Reward

Dense and honest: an agent should be paid as it makes progress, and only for progress. Build it
from progress so density follows from progress resolution:

1. A `progress` term every step: the increase in best-so-far progress times a scale (for example
   `10 * max(0, progress - best)`). Moving back and forth earns nothing.
2. Terminal success and failure from game events. Success must out-earn anything a failed
   episode can collect.
3. Small time or resource costs, never a positive reward for merely surviving (unless surviving is
   the task).

Return named `reward_terms`; the env sums them and reports them in `info`. Set `terminated` for
success or failure with a `reason`; leave time limits to `max_steps` (truncation).

## Checking it

Never write a solver, a scripted controller, or per-task movement probes, and never reshape the
course until something beats it. `vidyagym qualify` checks the task itself (see
`vidyagym-qualify-environment`): doing nothing earns nothing, the reward is dense and tracks
progress, success out-earns failure, random play doesn't win too often, and every stretch of the
task is crossed by search or random play. When a check fails, fix the reward, the progress
measure, the start option, or the course at the place it names.

Record a short random trace (`vidyagym record <id>/<task> --out evidence/traces/random.jsonl`) so
`pytest` can replay the task offline.
