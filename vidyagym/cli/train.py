"""CLI commands for `vidyagym train`, `vidyagym train-status`, and `vidyagym train-eval`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from vidyagym.cli.common import JsonFlag, emit


def train_command(
    env: Annotated[str, typer.Argument(help="Environment id (`<game>/<task>`).")],
    steps: Annotated[
        int,
        typer.Option("--steps", "--total-timesteps", help="Total environment timesteps to train."),
    ] = 20_000,
    obs_mode: Annotated[
        str,
        typer.Option("--obs-mode", help="Observation mode: auto | state | pixels | both."),
    ] = "auto",
    include_text: Annotated[
        bool,
        typer.Option("--text/--no-text", help="Include hashed bag-of-ngrams text observations."),
    ] = False,
    arch: Annotated[
        str,
        typer.Option("--arch", help="Architecture preset: auto | state_mlp | nature_cnn | impala_cnn | recurrent_impala."),
    ] = "auto",
    arch_file: Annotated[
        Path | None,
        typer.Option("--arch-file", help="Path to a custom ModelSchema YAML file."),
    ] = None,
    algo: Annotated[
        str,
        typer.Option("--algo", help="Algorithm: auto | ppo | maskable_ppo | recurrent_ppo."),
    ] = "auto",
    num_envs: Annotated[
        int,
        typer.Option("--num-envs", "--n-envs", help="Number of parallel environments."),
    ] = 1,
    timescale: Annotated[
        str,
        typer.Option(
            "--timescale",
            help="Game speed multiplier: 'auto' (fastest safe speedup if supported) or a float (e.g. 1.0, 3.0).",
        ),
    ] = "auto",
    frame: Annotated[
        str | None,
        typer.Option("--frame", help="Pixel observation size, e.g. 128x128."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    device: Annotated[str, typer.Option("--device", help="PyTorch device: auto | cpu | cuda | mps.")] = "auto",
    eval_every: Annotated[int, typer.Option("--eval-every", help="Evaluate every N steps.")] = 4_000,
    eval_episodes: Annotated[int, typer.Option("--eval-episodes", help="Episodes per evaluation.")] = 3,
    baseline_episodes: Annotated[
        int,
        typer.Option("--baseline-episodes", help="Random baseline episodes before step 0."),
    ] = 3,
    teacher: Annotated[
        str | None,
        typer.Option(
            "--teacher",
            help="Scripted teacher for BC bootstrap: 'auto' (discover <pkg>.teacher) or module:fn.",
        ),
    ] = None,
    bc_episodes: Annotated[
        int | None,
        typer.Option("--bc-episodes", help="Teacher episodes to collect for BC (default 20 when --teacher is set)."),
    ] = None,
    bc_top_pct: Annotated[
        float,
        typer.Option("--bc-top-pct", help="Keep top fraction of teacher episodes by return for BC."),
    ] = 0.5,
    bc_epochs: Annotated[
        int,
        typer.Option("--bc-epochs", help="Behavioral Cloning supervised epochs."),
    ] = 10,
    bc_lr: Annotated[
        float,
        typer.Option("--bc-lr", help="Behavioral Cloning learning rate."),
    ] = 1e-3,
    critic_warmup_steps: Annotated[
        int | None,
        typer.Option("--critic-warmup-steps", help="Frozen-actor critic warmup steps before PPO."),
    ] = None,
    kl_coef: Annotated[
        float | None,
        typer.Option("--kl-coef", help="Forward-KL anchor coefficient toward BC policy during PPO."),
    ] = None,
    learning_rate: Annotated[
        float | None,
        typer.Option("--lr", "--learning-rate", help="Override PPO learning rate."),
    ] = None,
    n_steps: Annotated[
        int | None,
        typer.Option("--n-steps", help="Override PPO rollout length per update."),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", help="Override PPO minibatch size."),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for checkpoints & telemetry."),
    ] = Path("runs/vidyagym-ppo"),
    resume: Annotated[
        Path | None,
        typer.Option("--resume", help="Resume from a prior run directory or .zip checkpoint."),
    ] = None,
    as_json: JsonFlag = False,
) -> None:
    """Train a Stable-Baselines3 RL policy on a VidyaGym environment."""
    from vidyagym.train.runner import train

    status = train(
        env,
        total_timesteps=steps,
        obs_mode=obs_mode,
        include_text=include_text,
        arch=arch,
        arch_file=arch_file,
        algo=algo,
        num_envs=num_envs,
        timescale=timescale,
        frame=frame,
        seed=seed,
        device=device,
        eval_every=eval_every,
        eval_episodes=eval_episodes,
        baseline_episodes=baseline_episodes,
        teacher=teacher,
        bc_episodes=bc_episodes,
        bc_top_pct=bc_top_pct,
        bc_epochs=bc_epochs,
        bc_lr=bc_lr,
        critic_warmup_steps=critic_warmup_steps,
        kl_coef=kl_coef,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        out_dir=out,
        resume=resume,
        on_progress=(lambda m: None) if as_json else typer.echo,
    )
    emit(
        status,
        [
            f"state={status['state']} algo={status['algo']} steps={status['step']}/{status['total_steps']} "
            f"best_eval={status['best_eval_return']} random={status['random_mean_return']} "
            f"lift={status['lift_over_random']} out={out}"
        ],
        as_json,
    )
    if status.get("state") == "failed":
        raise typer.Exit(code=1)


def train_status(
    run_dir: Annotated[Path, typer.Argument(help="Training run directory containing status.json.")],
    as_json: JsonFlag = False,
) -> None:
    """Inspect live or completed `vidyagym train` telemetry."""
    from vidyagym.train.runner import read_status

    status = read_status(run_dir)
    emit(
        status,
        [
            f"{status.get('env_id')} [{status.get('state')}] "
            f"{status.get('step')}/{status.get('total_steps')} ({status.get('pct')}%) "
            f"fps={status.get('fps')} best={status.get('best_eval_return')} "
            f"random={status.get('random_mean_return')} lift={status.get('lift_over_random')}"
        ],
        as_json,
    )


def train_eval(
    model: Annotated[Path, typer.Argument(help="Path to saved SB3 .zip checkpoint.")],
    env: Annotated[str | None, typer.Option("--env", help="Environment id (inferred from vidyagym_meta.json if omitted).")] = None,
    episodes: Annotated[int, typer.Option("--episodes", help="Number of evaluation episodes.")] = 5,
    stochastic: Annotated[bool, typer.Option("--stochastic", help="Sample stochastic actions instead of deterministic.")] = False,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 0,
    device: Annotated[str, typer.Option("--device", help="PyTorch device.")] = "auto",
    timescale: Annotated[float, typer.Option("--timescale", help="Game speed multiplier (default 1.0 for 1x parity).")] = 1.0,
    as_json: JsonFlag = False,
) -> None:
    """Evaluate a saved SB3 checkpoint at 1x real-time parity."""
    from vidyagym.train.runner import eval_checkpoint

    res = eval_checkpoint(
        model,
        env_id=env,
        episodes=episodes,
        deterministic=not stochastic,
        seed=seed,
        device=device,
        timescale=timescale,
    )
    emit(
        res,
        [
            f"{res['env_id']} ({res['algo']}): mean_return={res['mean_return']} "
            f"win_rate={res['win_rate']} returns={res['returns']}"
        ],
        as_json,
    )


__all__ = ["train_command", "train_eval", "train_status"]
