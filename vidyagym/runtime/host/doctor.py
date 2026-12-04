"""Host readiness reported by `vidyagym doctor`."""

import platform
import shutil
import subprocess
import sys
from typing import Any

from .factory import host, in_sandbox


def _windows_runtime(host_os: str) -> dict[str, Any] | None:
    if host_os == "macos":
        return {
            "ready": False,
            "detail": "Windows games require a Windows host or Proton on Linux",
        }
    return {"ready": True, "detail": "native" if host_os == "windows" else "Proton"}


def readiness() -> dict[str, Any]:
    """This VidyaGym, its adapters, launchers, Docker, and Windows runtime."""

    from vidyagym._version import __version__
    from vidyagym.gym.registry import descriptors

    info = host().platform()
    docker_path = shutil.which("docker")
    docker_ok = bool(
        docker_path
        and subprocess.run([docker_path, "info"], capture_output=True).returncode == 0
    )
    return {
        "vidyagym": __version__,
        "python": platform.python_version(),
        "host_os": info["os"],
        "host_arch": info["arch"],
        "in_sandbox": in_sandbox(),
        "platform": platform.platform(),
        "adapters": [d.id for d in descriptors()],
        "launchers": info["launchers"],
        "windows_games": _windows_runtime(info["os"]),
        "docker": {
            "available": docker_ok,
            "detail": (
                "running"
                if docker_ok
                else ("not running" if docker_path else "not installed")
            ),
        },
        "ok": sys.version_info >= (3, 11),
    }


def format_readiness(result: dict[str, Any]) -> list[str]:
    """Format `readiness()` output for human display."""
    lines = [
        f"VidyaGym {result['vidyagym']} on {result['host_os']} (Python {result['python']})",
        f"Adapters: {', '.join(result['adapters']) or '(none)'}",
    ]
    for name, info in result["launchers"].items():
        lines.append(
            f"Launcher {name:9} {'yes' if info['available'] else 'no '}  {info['detail']}"
        )
    lines.append("PASS" if result["ok"] else "FAIL")
    return lines


def stop_instances(remote: Any, instance: str | None, all_: bool) -> Any:
    """Stop one instance or all matching instances on a host."""
    if not all_:
        if instance is None:
            running = [found["instance"] for found in remote.instances()["instances"]]
            if not running:
                return []
            if len(running) == 1:
                return remote.stop(running[0])
            raise ValueError(
                f"multiple instances running ({', '.join(running)}); pass an instance, or --all"
            )
        return remote.stop(instance)
    names = [
        found["instance"]
        for found in remote.instances()["instances"]
        if instance is None or found.get("package") == instance
    ]
    results = [remote.stop(name) for name in names]
    # Also reap any untracked orphan processes belonging to known game dirs (e.g. Wine
    # crash handlers or games that survived a killed launcher whose pidfile was removed).
    if hasattr(remote, "packages") and hasattr(remote, "package"):
        from vidyagym.runtime.launch import Game, stop_leftovers

        try:
            pkgs = remote.packages().get("packages", {})
        except Exception:
            pkgs = {}
        for pkg_id in pkgs:
            if instance is not None and pkg_id != instance:
                continue
            try:
                manifest = remote.package(pkg_id)
                game = Game(manifest.launch_spec())
                if game.game_dir is not None:
                    reaped = stop_leftovers(manifest.id, game_dir=game.game_dir)
                    if reaped:
                        results.append({"instance": pkg_id, "reaped_orphans": reaped})
            except Exception:
                continue
    return results

