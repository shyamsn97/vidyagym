"""`vidyagym train` and `vidyagym train-eval` CLI commands (pure PyTorch BC + PPO)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from vidyagym.cli.common import JsonFlag, OptionList, emit, parse_options


def _parse_seeds(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def train_command(
    environment: Annotated[str, typer.Argument(help="adapter/task id (e.g. cs2/dust2_5v5).")],
    out: Annotated[Path, typer.Option("--out", help="Output directory for policy.pt & metrics.json.")] = Path("runs/smoke"),
    teacher: Annotated[str | None, typer.Option("--teacher", help="'auto', module:fn, or empty for PPO-only.")] = "auto",
    train_seeds: Annotated[str, typer.Option("--train-seeds")] = "1101,1102",
    ppo_seeds: Annotated[str, typer.Option("--ppo-seeds")] = "1201",
    val_seeds: Annotated[str, typer.Option("--val-seeds")] = "6101",
    eval_seeds: Annotated[str, typer.Option("--eval-seeds")] = "9101",
    bc_epochs: Annotated[int, typer.Option("--bc-epochs")] = 20,
    ppo_epochs: Annotated[int, typer.Option("--ppo-epochs")] = 4,
    speed: Annotated[float | None, typer.Option("--speed")] = None,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Train a shared PyTorch policy via BC + PPO and evaluate the reloaded checkpoint at 1x."""
    from vidyagym.train.ppo import train_smoke

    summary = train_smoke(
        environment,
        teacher=teacher or None,
        out_dir=out,
        train_seeds=_parse_seeds(train_seeds),
        ppo_seeds=_parse_seeds(ppo_seeds),
        val_seeds=_parse_seeds(val_seeds),
        eval_seeds=_parse_seeds(eval_seeds),
        bc_epochs=bc_epochs,
        ppo_epochs=ppo_epochs,
        speed=speed,
        options=parse_options(option),
    )
    lines = [
        f"environment: {summary['environment']}",
        f"checkpoint:  {summary['checkpoint']}",
        f"bc:          {summary['bc']}",
        f"ppo:         {summary['ppo']}",
        f"validation:  {summary['validation']}",
        f"eval (1x):   {summary['held_out_1x_eval']}",
    ]
    emit(summary, lines, as_json)


def train_eval(
    environment: Annotated[str, typer.Argument(help="adapter/task id.")],
    checkpoint: Annotated[Path, typer.Argument(help="Saved policy.pt checkpoint.")],
    seeds: Annotated[str, typer.Option("--seeds")] = "9101",
    stochastic: Annotated[bool, typer.Option("--stochastic")] = False,
    option: OptionList = None,
    as_json: JsonFlag = False,
) -> None:
    """Evaluate a saved PyTorch checkpoint on held-out seeds."""
    from vidyagym.gym.api import make
    from vidyagym.train.policy import VidyaPolicy
    from vidyagym.train.ppo import evaluate_policy

    env = make(environment, **parse_options(option))
    try:
        policy = VidyaPolicy.load(checkpoint)
        result = evaluate_policy(env, policy, seeds=_parse_seeds(seeds), deterministic=not stochastic)
    finally:
        env.close()
    emit(
        result,
        [f"eval {environment}: mean_return={result['mean_return']} wins={result['wins']}/{result['episodes']}"],
        as_json,
    )
