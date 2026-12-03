---
name: vidyagym-design-task-and-reward
description: Design a VidyaGym task (start state, progress, success, failure, reward, horizon) in tasks.py. Use once the bridge exposes the signals and reset the task needs.
---

# Design a task and reward

A task is a class in `tasks.py` with `id`, `max_steps`, `reset_options(seed)`, `begin(initial)`,
`describe(state) -> str`, and `evaluate(transition) -> TaskResult`. The same id and a one-line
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

    def reset_options(self, seed=None):
        self.course = make_course(seed or 0, self.platforms, self.gaps)
        return {"course": asdict(self.course)}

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

## Text observation

`describe(state)` turns the state into the `text` observation, next to the `pixels` frame. Say
what a player needs to act: where they are, what is ahead, how far the goal is. It is what a
text/VLM policy (like `--policy jev`) or human debugger reads, so if you can't act from it,
it's not enough.

```python
    def describe(self, state):
        x = float(state["x"])
        ahead = [g for g in self.course.gaps if g.x > x]
        gap = f"next gap {ahead[0].x - x:.0f} blocks ahead, {ahead[0].width} wide" if ahead else "no gaps left"
        return f"x={x:.1f}, {'on ground' if state['on_ground'] else 'airborne'}; {gap}; goal {self.course.goal[0] - x:.0f} ahead"
```

It must change when the state changes (`text_follows_state`) and stay under 4096 printable
characters.

## Progress and success

- **`progress`** in `TaskResult` (optional): how far the episode is toward success, from 0.0 to
  1.0, reported in `info`. Compute it from the finest continuous quantity the game has (distance
  along the path to the goal, health removed, time survived), never from counted milestones when
  a continuous one exists. If the bridge doesn't expose one, add it there first
  (`vidyagym-discover-game-signals`).
- **`success`** in `TaskResult`: true on the step the task is won.

## One step, one decision

In a turn-based or animated game, a step is one decision (play these cards, buy that item), not
one frame: set `timing: {until: ready}` in `vidyagym.yaml` so a step returns once the game
accepts input again. Reward then lands on the step that earned it.

Real-time games keep the default `until: period`: the game runs on while the agent thinks, and a
step lasts `1 / step_hz` seconds. The observation a step returns was read during that period, so
it shows the effect of the *previous* action; the action you pass starts the next period. Compute
reward from the events and state the step returns, never from the action passed to it. Choose
`step_hz` from how fast the game needs decisions (10 Hz is the default), not from the frame rate.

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

## Start-state verification (`start_matches`)

Implement `start_matches(state) -> bool | str` on every task so cold-boot unready states (main
menu, dead player, 0 spawned entities, wrong map/level) fail `reset` immediately with an
actionable reason instead of silently passing `reset` and failing 5 minutes later in validity
rollouts. Both `vidyagym qualify` (`reset` check) and `vidyagym trace verify` call
`start_matches(state)`.

## Checking it

Run `vidyagym qualify` (see `vidyagym-qualify-environment`): doing nothing earns nothing, and
random play sees finite varying rewards with **at least some positive reward** (negative
costs/penalties alone fail `random_signal`). Do NOT hand-code a winning policy or play by hand —
real RL/VLA training evaluates solvability. When a check fails, fix the reward, `start_matches`,
`describe`, or reset at the place it names.

Record a short random trace (`vidyagym record <id>/<task> --out evidence/traces/random.jsonl`) so
`pytest` can replay the task offline.
