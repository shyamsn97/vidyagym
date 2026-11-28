"""Tasks: start conditions, reward, and termination. They never touch the game directly.

This file is the source of truth for task data. Every number that shapes an episode (the course
layout, block types, spawn, player effects, world and client settings, the reward and the
termination rules) is a `Parkour(...)` argument, so all of it can be changed from Python:

    vidyagym.make("minecraft/parkour", task_kwargs={"platforms": 12, "gap": (2, 3),
                  "effects": {"jump_boost": 1}, "time": 18000, "fall_damage": True})

The bridge builds exactly what `reset_options` sends and holds no task constants of its own.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

Range = tuple[int, int]

# Facing +x (east) in Minecraft yaw (0 = south/+z, -90 = east/+x).
EAST = -90.0


@dataclass(frozen=True)
class Platform:
    """A flat rectangle of blocks; (x, y, z) is its minimum corner, y the block layer."""

    x: int
    y: int
    z: int
    width: int  # along x
    depth: int  # along z
    block: str

    @property
    def top(self) -> float:
        """Feet height of a player standing on it."""
        return self.y + 1.0

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.z + self.depth / 2)

    def under(self, x: float, z: float, margin: float = 0.3) -> bool:
        """True if a player at (x, z) is supported by this platform (player half-width 0.3)."""
        return (
            self.x - margin <= x <= self.x + self.width + margin
            and self.z - margin <= z <= self.z + self.depth + margin
        )

    def blocks(self) -> list[tuple[int, int, int, str]]:
        return [
            (self.x + i, self.y, self.z + k, self.block)
            for i in range(self.width)
            for k in range(self.depth)
        ]


@dataclass(frozen=True)
class Course:
    """platforms[0] is the start, platforms[-1] the goal."""

    platforms: tuple[Platform, ...]
    spawn: tuple[float, float, float]
    yaw: float = EAST
    pitch: float = 20.0

    @property
    def start(self) -> Platform:
        return self.platforms[0]

    @property
    def goal(self) -> Platform:
        return self.platforms[-1]

    def blocks(self) -> list[tuple[int, int, int, str]]:
        return [b for p in self.platforms for b in p.blocks()]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Course":
        """A custom course: {"platforms": [{x, y, z, width, depth, block}, ...], "spawn"?: [x, y, z], ...}."""

        platforms = tuple(
            Platform(**p) if isinstance(p, Mapping) else Platform(*p) for p in data["platforms"]
        )
        if len(platforms) < 2:
            raise ValueError("a course needs a start and a goal platform")
        start = platforms[0]
        spawn = tuple(data.get("spawn") or (start.center[0], start.top, start.center[1]))
        return cls(platforms, spawn, float(data.get("yaw", EAST)), float(data.get("pitch", 20.0)))


def _pick(rng: random.Random, value: str | Sequence[str]) -> str:
    return value if isinstance(value, str) else rng.choice(list(value))


def _block_id(name: str) -> str:
    return name if ":" in name else f"minecraft:{name}"


def make_course(
    seed: int,
    *,
    platforms: int,
    gap: Range,
    rise: Range,
    drift: Range,
    size: Range,
    start_size: int,
    goal_size: int,
    block: str | Sequence[str],
    start_block: str,
    goal_block: str,
    origin: tuple[int, int, int],
    max_jump: float,
    pitch: float,
) -> Course:
    """A course of `platforms` jumps along +x from a start pad to a goal pad, deterministic per seed.

    Each jump clears `gap` air blocks along x, changes height by `rise` and shifts sideways by
    `drift` blocks. A jump is shortened until its edge-to-edge distance plus any climb fits in
    `max_jump` blocks (a sprint jump on flat ground clears about 4).
    """

    rng = random.Random(seed)
    ox, oy, oz = origin
    pads = [Platform(ox, oy, oz, start_size, start_size, _block_id(start_block))]
    for i in range(platforms):
        last = pads[-1]
        last_mid_z = last.z + last.depth // 2
        side = goal_size if i == platforms - 1 else rng.randint(*size)
        dy = rng.randint(*rise)
        dz = rng.randint(*drift)
        dx = rng.randint(*gap)
        z = last_mid_z - side // 2 + dz
        # Edge-to-edge sideways distance between the two footprints (0 if they overlap in z).
        lateral = max(0, z - (last.z + last.depth), last.z - (z + side))
        while dx > 1 and math.hypot(dx, lateral) + max(dy, 0) > max_jump:
            dx -= 1
        if math.hypot(dx, lateral) + max(dy, 0) > max_jump:
            dy = min(dy, 0)
        chosen = goal_block if i == platforms - 1 else _pick(rng, block)
        pads.append(Platform(last.x + last.width + dx, last.y + dy, z, side, side, _block_id(chosen)))
    start = pads[0]
    spawn = (start.center[0], start.top, start.center[1])
    return Course(tuple(pads), spawn, EAST, pitch)


@dataclass
class Rewards:
    progress: float = 10.0  # paid in total for going from the start to the goal (best-so-far)
    success: float = 10.0  # on reaching the goal
    fall: float = -1.0  # on falling off the course or dying
    platform: float = 0.0  # each time the player first lands on a new platform
    step: float = 0.0  # every step (use a small negative number for a time cost)


class Parkour:
    """Jump across floating platforms from the start pad to the goal pad.

    Every argument is configurable through `make(..., task_kwargs={...})`. Course: `platforms`,
    `gap`, `rise`, `drift`, `size`, `start_size`, `goal_size`, `block` (one id or a list to pick
    from), `start_block`, `goal_block`, `origin`, `max_jump`, `randomize`/`layout_seed`, or a
    whole custom `course`. Player: `gamemode`, `health`, `food`, `effects` ({"jump_boost": 1}).
    World: `time`, `weather`, `fall_damage`. Camera/client: `yaw`, `pitch`, `fov`, `hide_hud`,
    `render_distance`. Episode: `max_steps`, `fall_depth`, `rewards` (see `Rewards`).
    """

    id = "parkour"
    max_steps = 600

    def __init__(
        self,
        *,
        # Course layout.
        platforms: int = 8,
        gap: Range = (1, 3),
        rise: Range = (-1, 1),
        drift: Range = (-1, 1),
        size: Range = (1, 3),
        start_size: int = 3,
        goal_size: int = 3,
        block: str | Sequence[str] = "minecraft:stone",
        start_block: str = "minecraft:lime_concrete",
        goal_block: str = "minecraft:gold_block",
        origin: tuple[int, int, int] = (0, 100, 0),
        max_jump: float = 4.0,
        randomize: bool = True,
        layout_seed: int = 0,
        course: Course | Mapping[str, Any] | None = None,
        # Player.
        gamemode: str = "adventure",
        health: float = 20.0,
        food: int = 20,
        effects: Mapping[str, int] | None = None,
        # World.
        time: int = 6000,
        weather: str = "clear",
        fall_damage: bool = False,
        # Camera and client.
        yaw: float | None = None,
        pitch: float = 20.0,
        fov: int = 70,
        hide_hud: bool = False,
        render_distance: int = 8,
        # Episode.
        max_steps: int = 600,
        fall_depth: float = 3.0,
        rewards: Rewards | Mapping[str, float] | None = None,
    ):
        if platforms < 1:
            raise ValueError("platforms must be at least 1")
        for name, value in {"gap": gap, "rise": rise, "drift": drift, "size": size}.items():
            if len(value) != 2 or value[0] > value[1]:
                raise ValueError(f"{name} must be a (min, max) pair, got {value!r}")
        if gap[0] < 0 or size[0] < 1 or start_size < 1 or goal_size < 1:
            raise ValueError("gaps must be >= 0 and platform sizes >= 1")
        if weather not in ("clear", "rain", "thunder"):
            raise ValueError("weather must be clear, rain or thunder")
        self.layout = dict(
            platforms=int(platforms),
            gap=tuple(gap),
            rise=tuple(rise),
            drift=tuple(drift),
            size=tuple(size),
            start_size=int(start_size),
            goal_size=int(goal_size),
            block=block,
            start_block=start_block,
            goal_block=goal_block,
            origin=tuple(int(v) for v in origin),
            max_jump=float(max_jump),
            pitch=float(pitch),
        )
        self.randomize, self.layout_seed = randomize, layout_seed
        self.custom = course if isinstance(course, Course) or course is None else Course.from_dict(course)
        self.yaw = yaw
        self.player = {
            "gamemode": gamemode,
            "health": float(health),
            "food": int(food),
            "effects": {_block_id(k): int(v) for k, v in (effects or {}).items()},
        }
        self.world = {"time": int(time), "weather": weather, "fall_damage": bool(fall_damage)}
        self.client = {"fov": int(fov), "hide_hud": bool(hide_hud), "render_distance": int(render_distance)}
        self.max_steps = int(max_steps)
        self.fall_depth = float(fall_depth)
        self.rewards = rewards if isinstance(rewards, Rewards) else Rewards(**(rewards or {}))
        self.course = self._course(0)

    # ------------------------------------------------------------------ start state

    def _course(self, seed: int | None) -> Course:
        if self.custom is not None:
            course = self.custom
        else:
            course = make_course(
                (seed or 0) if self.randomize else self.layout_seed, **self.layout
            )
        if self.yaw is not None:
            course = Course(course.platforms, course.spawn, float(self.yaw), course.pitch)
        return course

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        """The full spec of the start state, sent to the bridge's reset command."""

        self.course = self._course(seed)
        self._path = self._polyline(self.course)
        return {
            "course": {
                "blocks": [list(b) for b in self.course.blocks()],
                "spawn": list(self.course.spawn),
                "yaw": self.course.yaw,
                "pitch": self.course.pitch,
            },
            "player": dict(self.player, effects=dict(self.player["effects"])),
            "world": dict(self.world),
            "client": dict(self.client),
        }

    def start_matches(self, state: Mapping[str, Any]) -> bool | str:
        sx, sy, sz = self.course.spawn
        dx, dz = float(state["x"]) - sx, float(state["z"]) - sz
        if math.hypot(dx, dz) > 0.05:
            return f"player at ({state['x']:.2f}, {state['z']:.2f}), spawn is ({sx}, {sz})"
        if not int(state["on_ground"]):
            return "player is not standing on the start platform"
        return True

    def begin(self, initial: ResetResult) -> None:
        if not hasattr(self, "_path"):
            self._path = self._polyline(self.course)
        state = initial.observation["state"]
        self.best = self._progress(state)
        self.reached = {0}

    # ------------------------------------------------------------------ progress

    @staticmethod
    def _polyline(course: Course) -> list[tuple[float, float, float]]:
        """Platform centres from start to goal, with the cumulative path length at each."""

        points, length = [], 0.0
        for i, p in enumerate(course.platforms):
            cx, cz = p.center
            if points:
                px, pz, _ = points[-1]
                length += math.hypot(cx - px, cz - pz)
            points.append((cx, cz, length))
        return points

    def _progress(self, state: Mapping[str, Any]) -> float:
        """Fraction of the start-to-goal path covered at the player's closest point on it."""

        x, z = float(state["x"]), float(state["z"])
        path = self._path
        total = path[-1][2] or 1.0
        best_d, best_s = math.inf, 0.0
        for (ax, az, sa), (bx, bz, sb) in zip(path, path[1:]):
            vx, vz = bx - ax, bz - az
            seg = vx * vx + vz * vz
            t = 0.0 if seg == 0 else min(1.0, max(0.0, ((x - ax) * vx + (z - az) * vz) / seg))
            d = math.hypot(x - (ax + t * vx), z - (az + t * vz))
            if d < best_d:
                best_d, best_s = d, sa + t * (sb - sa)
        return min(1.0, max(0.0, best_s / total))

    def _platform_under(self, state: Mapping[str, Any]) -> int | None:
        if not int(state["on_ground"]):
            return None
        x, y, z = float(state["x"]), float(state["y"]), float(state["z"])
        for i, p in enumerate(self.course.platforms):
            if abs(y - p.top) < 0.05 and p.under(x, z):
                return i
        return None

    @property
    def lowest(self) -> float:
        return min(p.top for p in self.course.platforms)

    @property
    def floor(self) -> float:
        """Below this height the player has fallen off the course."""
        return self.lowest - self.fall_depth

    # ------------------------------------------------------------------ text

    def describe(self, state: Mapping[str, Any]) -> str:
        x, y, z = float(state["x"]), float(state["y"]), float(state["z"])
        n = len(self.course.platforms) - 1
        on = self._platform_under(state)
        reached = max(getattr(self, "reached", {0}))
        where = f"on platform {on}/{n}" if on is not None else ("airborne" if y >= self.floor else "falling")
        target = self.course.platforms[min(reached + 1, n)]
        tx, tz = target.center
        heading = (float(state["yaw"]) % 360 + 360) % 360
        return (
            f"Parkour: {where}, best platform {reached}/{n}. Position x={x:.1f} y={y:.1f} z={z:.1f}, "
            f"facing yaw {heading:.0f} (270 = +x, toward the goal), pitch {float(state['pitch']):.0f}. "
            f"Next platform {target.width}x{target.depth} ({target.block.split(':')[-1]}) centre is "
            f"{tx - x:+.1f} along x, {tz - z:+.1f} along z, {target.top - y:+.0f} up. "
            f"Goal {self.course.goal.block.split(':')[-1]} pad is {self.course.goal.center[0] - x:+.1f} along x. "
            f"Falling below y={self.floor:.0f} ends the episode. "
            f"{'Sprinting. ' if int(state['sprinting']) else ''}Health {float(state['health']):.0f}."
        )

    # ------------------------------------------------------------------ reward

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kinds = {event.kind for event in transition.events}
        y = float(state["y"])

        # Drifting forward while falling below the course is not progress.
        progress = self._progress(state) if y >= self.lowest - 1.0 else self.best
        gained = max(0.0, progress - self.best)
        self.best = max(self.best, progress)

        on = self._platform_under(state)
        new_platform = on is not None and on not in self.reached
        if on is not None:
            self.reached.add(on)
        n = len(self.course.platforms) - 1
        success = on == n
        failed = not success and (y < self.floor or "died" in kinds or float(state["health"]) <= 0)
        return TaskResult(
            reward_terms={
                "progress": self.rewards.progress * gained,
                "platform": self.rewards.platform if new_platform else 0.0,
                "success": self.rewards.success if success else 0.0,
                "fall": self.rewards.fall if failed else 0.0,
                "step": self.rewards.step,
            },
            terminated=success or failed,
            reason="success" if success else ("fell" if failed else None),
            metrics={"x": float(state["x"]), "y": y, "best_platform": float(max(self.reached))},
            progress=1.0 if success else min(self.best, 0.99),
            success=success,
        )


TASKS = {"parkour": Parkour}
