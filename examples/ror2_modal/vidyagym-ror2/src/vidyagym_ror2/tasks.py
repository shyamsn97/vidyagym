"""Tasks for Risk of Rain 2. Task data lives here and reaches the bridge via reset_options."""

from typing import Any

from vidyagym import ResetResult, TaskResult, Transition


class Survive:
    """Kill every enemy spawned around the player before dying (default combat/survival task)."""

    id = "survive"
    max_steps = 600

    def __init__(
        self,
        stage: str = "golemplains",
        survivor: str = "CommandoBody",
        difficulty: str = "Normal",
        enemy: str = "LemurianMaster",
        n_enemies: int = 4,
        min_dist: float = 12.0,
        max_dist: float = 22.0,
        items: dict[str, int] | None = None,
        equipment: str = "",
        kill_reward: float = 1.0,
        win_bonus: float = 2.0,
        shaping_scale: float = 0.1,
        shaping_cap: float = 0.5,
        damage_ref: float = 600.0,
    ):
        self.stage, self.survivor, self.difficulty = stage, survivor, difficulty
        self.enemy, self.n_enemies = enemy, n_enemies
        self.min_dist, self.max_dist = min_dist, max_dist
        self.items, self.equipment = dict(items or {}), equipment
        self.kill_reward, self.win_bonus = kill_reward, win_bonus
        self.shaping_scale, self.shaping_cap, self.damage_ref = shaping_scale, shaping_cap, damage_ref
        self._shaped = 0.0
        self._seen_kills = 0

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "survivor": self.survivor,
            "difficulty": self.difficulty,
            "enemies": [
                {
                    "master": self.enemy,
                    "count": self.n_enemies,
                    "min_dist": self.min_dist,
                    "max_dist": self.max_dist,
                }
            ],
            "items": self.items,
            "equipment": self.equipment,
            "director": False,
            "clear_enemies": True,
            "money": 0,
            "spawn_yaw": 0.0,
            "settle_s": 1.5,
        }

    def start_matches(self, state: Any) -> bool:
        return (
            float(state["alive"]) > 0.5
            and float(state["health"]) > 0
            and float(state["max_health"]) > 0
            and int(round(float(state["enemies"]))) == self.n_enemies
            and float(state["kills"]) == 0
        )

    def begin(self, initial: ResetResult) -> None:
        self._shaped = 0.0
        self._seen_kills = 0

    def describe(self, state: Any) -> str:
        return (
            f"You are at ({float(state['x']):.0f},{float(state['z']):.0f}) facing yaw "
            f"{float(state['yaw']):.0f} pitch {float(state['pitch']):.0f}. Health "
            f"{float(state['health']):.0f}/{float(state['max_health']):.0f}. "
            f"{int(float(state['enemies']))} enemies left, nearest {float(state['nearest_enemy']):.0f} m. "
            f"Kills {int(float(state['kills']))}, damage dealt {float(state['damage_dealt']):.0f}, "
            f"time {float(state['run_time']):.0f}s."
        )

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kills = damage = 0.0
        died = False
        for ev in transition.events:
            if ev.kind == "kill":
                kills += 1
            elif ev.kind == "damage":
                damage += float((ev.payload or {}).get("amount", 0.0))
            elif ev.kind == "death":
                died = True
        self._seen_kills += int(kills)
        cleared = int(round(float(state["enemies"]))) == 0 and self._seen_kills >= 1
        success = cleared and not died
        failed = died or float(state["alive"]) < 0.5
        shaping = min(self.shaping_scale * damage / self.damage_ref, max(0.0, self.shaping_cap - self._shaped))
        self._shaped += shaping
        return TaskResult(
            reward_terms={
                "kill": self.kill_reward * kills,
                "damage_progress": shaping,
                "win": self.win_bonus if success else 0.0,
            },
            terminated=success or failed,
            reason="success" if success else ("death" if failed else None),
            metrics={"kills": self._seen_kills, "health": float(state["health"])},
            progress=min(1.0, self._seen_kills / max(1, self.n_enemies)),
            success=success,
        )


TASKS = {"survive": Survive}
