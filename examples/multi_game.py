"""Every game environment on this machine: how each one runs here, then play them all.

For each installed environment this finds the game, reads the platform its binaries are built for,
and picks how to launch it on this host: native, or Proton for Windows games on Linux, with or
without Steam. Then it plays each one with random legal actions, one after another or all at once.

    python examples/multi_game.py                     # every environment this host can run
    python examples/multi_game.py sts2 cs2            # just these
    python examples/multi_game.py --plan              # show how each would run; launch nothing
    python examples/multi_game.py --parallel --steps 200 --episodes 2
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import vidyagym
from vidyagym.gym.policies import legal_policy
from vidyagym.gym.registry import descriptors
from vidyagym.gym.rollout import Rollout
from vidyagym.package.install import read_receipt
from vidyagym.package.package import Package
from vidyagym.paths import installs_dir
from vidyagym.runtime.launch.detect import detect_game, host_info
from vidyagym.runtime.launch.game import LaunchError
from vidyagym.runtime.launch.launchers import UnsupportedPlatform
from vidyagym.runtime.launch.methods import resolve


@dataclass
class Plan:
    id: str
    name: str
    task: str | None = None
    platform: str | None = None
    detected: str | None = None
    via: str | None = None
    launcher: str | None = None
    problem: str | None = None

    @property
    def runnable(self) -> bool:
        return self.problem is None


def environment_ids() -> list[str]:
    """Environments with an importable plugin, plus ones `vidyagym install` recorded."""

    ids = {d.id for d in descriptors() if d.id != "dummy"}
    ids |= {path.stem for path in installs_dir().glob("*.json")}
    return sorted(ids)


def plan(env_id: str, plugins: dict[str, object]) -> Plan:
    package = Package.installed(env_id)
    if package is None:
        return Plan(env_id, env_id, problem="no install receipt; run `vidyagym install <package>`")
    manifest = package.manifest
    found = Plan(env_id, manifest.display_name or env_id, platform=manifest.platform.value)
    found.task = next(iter(manifest.tasks), None)

    if env_id not in plugins:
        source = (read_receipt(env_id) or {}).get("source", "<package>")
        found.problem = f"Python package not installed here: uv pip install -e {source}"
        return found
    game_dir = package.game_dir()
    if game_dir is None:
        found.problem = "game not installed on this machine"
        return found
    found.detected = detect_game(game_dir)["platform"]

    try:
        choice = resolve(manifest)
    except (LaunchError, UnsupportedPlatform):
        try:
            choice = resolve(manifest, "auto")
        except (LaunchError, UnsupportedPlatform) as exc:
            found.problem = str(exc).splitlines()[0]
            return found
    found.via = choice.name
    found.launcher = choice.launcher.name if choice.launcher else "steam"
    return found


def show(plans: list[Plan]) -> None:
    host = host_info()
    print(f"Host: {host['os']} {host['os_version']} ({host['arch']})")
    for name, info in host["launchers"].items():
        print(f"  {name:10} {'yes' if info['available'] else 'no '}  {info['detail']}")
    print()
    for p in plans:
        built = p.platform or "?"
        if p.detected and p.detected != p.platform:
            built += f" (binaries look {p.detected})"
        how = f"{p.via} via {p.launcher}" if p.runnable else f"SKIP: {p.problem}"
        print(f"{p.id:16} {p.name[:24]:24} {built:10} -> {how}")
    print()


def play(p: Plan, episodes: int, steps: int) -> str:
    started = time.monotonic()
    env = vidyagym.make(p.id, task=p.task, via=p.via)
    try:
        policy = legal_policy(env, seed=0)
        rollout = Rollout(env)
        lines = []
        for seed in range(episodes):
            episode = rollout.run(lambda: policy(rollout.observation), seed=seed, cap=steps)
            lines.append(
                f"[{p.id}] episode {seed}: {episode.steps} steps, return {episode.ret:.3g}, "
                f"{episode.steps_per_s:.1f} steps/s, {episode.reason or 'step cap'}"
            )
    finally:
        env.close()
    lines.append(f"[{p.id}] done in {time.monotonic() - started:.0f}s ({p.via})")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ids", nargs="*", help="environment ids (default: all installed)")
    parser.add_argument("--plan", action="store_true", help="only show how each would run")
    parser.add_argument("--parallel", action="store_true", help="run every game at once")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50, help="step cap per episode")
    args = parser.parse_args()

    plugins = {d.id: d for d in descriptors()}
    plans = [plan(env_id, plugins) for env_id in args.ids or environment_ids()]
    show(plans)
    runnable = [p for p in plans if p.runnable]
    if args.plan or not runnable:
        return 0 if runnable else 1

    def attempt(p: Plan) -> tuple[Plan, str | None]:
        try:
            print(play(p, args.episodes, args.steps), flush=True)
            return p, None
        except Exception as exc:
            print(f"[{p.id}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            return p, str(exc)

    if args.parallel:
        with ThreadPoolExecutor(len(runnable)) as pool:
            results = list(pool.map(attempt, runnable))
    else:
        results = [attempt(p) for p in runnable]

    failed = [p.id for p, error in results if error]
    print(f"\n{len(results) - len(failed)}/{len(results)} games ran" + (
        f"; failed: {', '.join(failed)}" if failed else ""
    ))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
