"""Tasks: start conditions, reward, and termination. They never touch the game directly.

This file is the source of truth for task data: the stage, the character, the run modifiers and
how level-ups are chosen all live here and reach the bridge through `reset_options`. The bridge
starts exactly the run it is sent.
"""

from dataclasses import asdict, dataclass
from typing import Any

from vidyagym import ResetResult, TaskResult, Transition

# Fixed observation sizes: the k nearest enemies and experience gems, as [dx, dy, present] rows.
ENEMY_SLOTS = 16
GEM_SLOTS = 8
# Most level-up screens offer 3 or 4 choices; `pick` 1..MAX_CHOICES chooses one.
MAX_CHOICES = 4
# A stage without its own time limit is cleared at 30:00, as in the game.
DEFAULT_CLEAR_S = 1800.0
STEP_HZ = 8

# Friendly names for the game's internal stage ids (any StageType name also works, e.g. "LIBRARY").
STAGES = {
    "mad_forest": "FOREST",
    "inlaid_library": "LIBRARY",
    "dairy_plant": "WAREHOUSE",
    "gallo_tower": "TOWER",
    "cappella_magna": "CHAPEL",
    "il_molise": "MOLISE",
    "green_acres": "GREENACRES",
    "the_bone_zone": "BONEZONE",
    "moongolow": "MOONSPELL",
    "mt_moonspell": "MOONSPELL",
    "lake_foscari": "FOSCARI",
}
LEVELUP_POLICIES = ("agent", "first", "random")


@dataclass(frozen=True)
class Run:
    """Everything the bridge needs to start the run."""

    stage: str
    character: str
    hyper: bool
    hurry: bool
    inverse: bool
    limit_break: bool
    random_events: bool
    random_levels: bool
    arcanas: bool
    powerups: bool
    golden_eggs: bool
    levelup: str
    enemies: int = ENEMY_SLOTS
    gems: int = GEM_SLOTS


def stage_id(name: str) -> str:
    key = name.strip().lower().replace(" ", "_").replace("-", "_").replace(".", "")
    return STAGES.get(key, name.strip().upper())


def clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class SurviveStage:
    """Survive a Vampire Survivors stage until its clock reaches the clear time.

    Defaults to Mad Forest with Antonio and the game's own clear time (30:00). Every parameter is
    a task_kwarg, e.g. `vidyagym.make("vampire-survivors/survive_stage",
    task_kwargs={"stage": "inlaid_library", "character": "IMELDA", "clear_time_s": 600})`.

    stage: friendly name from STAGES or a StageType id ("FOREST", "LIBRARY", ...).
    character: a CharacterType id ("ANTONIO", "IMELDA", "PASQUALINA", "GENNARO", ...); it must
        be in the installed game (DLC characters need their DLC).
    clear_time_s: survive this many seconds of stage time to win; None uses the stage's own
        time limit (30:00 for Mad Forest).
    levelup: "agent" (the `pick` action chooses 1..4 on the level-up screen), "first", or
        "random" (seeded); with "first"/"random" the agent only moves.
    hyper, hurry, inverse, limit_break, random_events, random_levels, arcanas, golden_eggs: the
        stage-select toggles of the same name.
    powerups: keep the save's bought PowerUps (off by default, so runs do not depend on how much
        gold the save has spent).
    """

    id = "survive_stage"

    def __init__(
        self,
        stage: str = "mad_forest",
        character: str = "ANTONIO",
        clear_time_s: float | None = None,
        levelup: str = "agent",
        hyper: bool = False,
        hurry: bool = False,
        inverse: bool = False,
        limit_break: bool = False,
        random_events: bool = False,
        random_levels: bool = False,
        arcanas: bool = False,
        powerups: bool = False,
        golden_eggs: bool = False,
        survive_reward: float = 10.0,
        level_reward: float = 0.1,
        damage_penalty: float = 0.5,
        death_penalty: float = 5.0,
        clear_reward: float = 25.0,
    ):
        if levelup not in LEVELUP_POLICIES:
            raise ValueError(f"levelup must be one of {LEVELUP_POLICIES}, not {levelup!r}")
        self.run = Run(
            stage=stage_id(stage),
            character=character.strip().upper(),
            hyper=hyper,
            hurry=hurry,
            inverse=inverse,
            limit_break=limit_break,
            random_events=random_events,
            random_levels=random_levels,
            arcanas=arcanas,
            powerups=powerups,
            golden_eggs=golden_eggs,
            levelup=levelup,
        )
        self.clear_time_s = clear_time_s
        self.survive_reward = survive_reward
        self.level_reward = level_reward
        self.damage_penalty = damage_penalty
        self.death_penalty = death_penalty
        self.clear_reward = clear_reward
        # Stage time only advances while the game is unpaused; leave room for level-up screens.
        horizon = clear_time_s if clear_time_s is not None else DEFAULT_CLEAR_S
        self.max_steps = int(horizon * STEP_HZ * 1.25) + 300
        self.target = horizon

    def reset_options(self, seed: int | None = None) -> dict[str, Any]:
        return asdict(self.run)

    def begin(self, initial: ResetResult) -> None:
        state = initial.observation["state"]
        stage_limit = float(state["time_limit_s"]) or DEFAULT_CLEAR_S
        self.target = float(self.clear_time_s) if self.clear_time_s is not None else stage_limit
        self.best = 0.0
        self.level = float(state["level"])
        self.hp = float(state["hp"])
        self.done = False

    def describe(self, state: Any) -> str:
        survived = float(state["survived_s"])
        hp, max_hp = float(state["hp"]), max(float(state["max_hp"]), 1e-6)
        lines = [
            f"{self.run.character} on {self.run.stage}: {clock(survived)} survived of {clock(self.target)}.",
            f"HP {hp:.0f}/{max_hp:.0f}, level {float(state['level']):.0f} "
            f"({100 * float(state['xp_frac']):.0f}% to next), {float(state['kills']):.0f} kills, "
            f"{float(state['gold']):.0f} gold.",
        ]
        enemies = [row for row in state["enemies"] if row[2] > 0.5]
        if enemies:
            near = sum(1 for dx, dy, _ in enemies if (dx * dx + dy * dy) ** 0.5 < 1.0)
            dx, dy, _ = enemies[0]
            lines.append(
                f"{float(state['enemy_count']):.0f} enemies alive, {near} within 1 unit; "
                f"nearest at dx={dx:+.2f}, dy={dy:+.2f}."
            )
        else:
            lines.append("No enemies alive.")
        gems = [row for row in state["gems"] if row[2] > 0.5]
        if gems:
            dx, dy, _ = gems[0]
            lines.append(f"Nearest experience gem at dx={dx:+.2f}, dy={dy:+.2f}.")
        menu = int(state["menu"])
        if menu == 1:
            if self.run.levelup == "agent":
                lines.append(f"Level up! Choose with pick 1-{int(state['num_choices'])} (see choices).")
            else:
                lines.append("Level up screen (chosen automatically).")
        elif menu == 2:
            lines.append("A menu (chest or item) is open; the game is paused.")
        elif menu == 3:
            lines.append("Game over.")
        return " ".join(lines)

    def evaluate(self, transition: Transition) -> TaskResult:
        state = transition.observation["state"]
        kinds = {event.kind for event in transition.events}
        survived = float(state["survived_s"])
        level = float(state["level"])
        hp, max_hp = float(state["hp"]), max(float(state["max_hp"]), 1e-6)

        progress = min(max(survived / self.target, 0.0), 1.0)
        gained = max(0.0, progress - self.best)
        self.best = max(self.best, progress)
        levels = max(0.0, level - self.level)
        self.level = max(self.level, level)
        lost = max(0.0, self.hp - hp) / max_hp
        self.hp = hp

        died = "died" in kinds or int(state["menu"]) == 3
        success = not died and survived >= self.target
        failed = died and not success
        return TaskResult(
            reward_terms={
                "survive": self.survive_reward * gained,
                "level": self.level_reward * levels,
                "damage": -self.damage_penalty * lost,
                "death": -self.death_penalty if failed else 0.0,
                "clear": self.clear_reward if success else 0.0,
            },
            terminated=success or failed,
            reason="success" if success else ("died" if failed else None),
            metrics={
                "survived_s": survived,
                "level": level,
                "kills": float(state["kills"]),
                "hp": hp,
            },
            progress=1.0 if success else min(progress, 0.99),
            success=success,
        )


TASKS = {"survive_stage": SurviveStage}
