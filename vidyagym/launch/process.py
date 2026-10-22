"""Start and stop a declared game, locally or through the host service."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from vidyagym.launch.launchers import select_launcher
from vidyagym.package.manifest import Manifest
from vidyagym.paths import logs_dir

HOST_URL_ENV = "VIDYAGYM_HOST_URL"
HOST_TOKEN_ENV = "VIDYAGYM_HOST_TOKEN"


class LaunchError(RuntimeError):
    pass


class GameHandle(Protocol):
    def alive(self) -> bool: ...

    def log_tail(self, lines: int = 40) -> str: ...

    def stop(self) -> None: ...


def expand_command(
    command: list[str], *, game_dir: Path | None, port: int
) -> list[str]:
    values = {
        "{port}": str(port),
        "{game_dir}": str(game_dir) if game_dir else "",
        "{python}": sys.executable,
    }
    expanded = []
    for part in command:
        if "{game_dir}" in part and game_dir is None:
            raise LaunchError(
                "launch command uses {game_dir} but the game directory was not found; "
                "run `vidyagym install` or pass --game-dir"
            )
        for key, value in values.items():
            part = part.replace(key, value)
        expanded.append(part)
    return expanded


def resolve_game_dir(manifest: Manifest) -> Path | None:
    from vidyagym.package.install import read_receipt

    receipt = read_receipt(manifest.id)
    if receipt and receipt.get("game_dir"):
        return Path(receipt["game_dir"])
    return manifest.find_game_dir()


class LocalGame:
    def __init__(self, process: subprocess.Popen, log_path: Path):
        self.process = process
        self.log_path = log_path
        self.pid = process.pid

    def alive(self) -> bool:
        return self.process.poll() is None

    def log_tail(self, lines: int = 40) -> str:
        return tail(self.log_path, lines)

    def stop(self, timeout: float = 10) -> None:
        if self.process.poll() is not None:
            return
        try:
            if sys.platform == "win32":
                self.process.terminate()
            else:
                os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(timeout=timeout)
        except (ProcessLookupError, PermissionError):
            return
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                self.process.kill()
            else:
                os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=timeout)


def tail(path: Path, lines: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def start_local(
    manifest: Manifest,
    *,
    port: int,
    game_dir: Path | None = None,
    launcher: str | None = None,
) -> LocalGame:
    if not manifest.launch:
        raise LaunchError(
            f"{manifest.id}: vidyagym.yaml has no launch command; start the game yourself"
        )
    game_dir = game_dir or resolve_game_dir(manifest)
    chosen = select_launcher(manifest.platform, override=launcher)
    ok, reason = chosen.available()
    if not ok:
        raise LaunchError(f"{chosen.name} launcher unavailable: {reason}")
    command = chosen.wrap(expand_command(manifest.launch, game_dir=game_dir, port=port))
    env = {
        **os.environ,
        **chosen.environment(manifest.id),
        "VIDYAGYM_BRIDGE_PORT": str(port),
    }
    if game_dir:
        env["VIDYAGYM_GAME_DIR"] = str(game_dir)
    log_path = logs_dir() / f"{manifest.id}-{port}-{int(time.time())}.log"
    log = log_path.open("wb")
    try:
        process = subprocess.Popen(
            command,
            cwd=manifest.root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=sys.platform != "win32",
        )
    except OSError as exc:
        raise LaunchError(f"could not start {command[0]!r}: {exc}") from exc
    finally:
        log.close()
    return LocalGame(process, log_path)


class RemoteGame:
    """A game started on the host by `vidyagym host serve`, seen from the builder sandbox."""

    def __init__(self, client: "HostClient", instance: str):
        self.client = client
        self.instance = instance

    def alive(self) -> bool:
        try:
            return bool(self.client.call("GET", f"/instances/{self.instance}")["alive"])
        except LaunchError:
            return False

    def log_tail(self, lines: int = 40) -> str:
        try:
            return self.client.call(
                "GET", f"/instances/{self.instance}/logs?lines={lines}"
            )["log"]
        except LaunchError as exc:
            return str(exc)

    def stop(self) -> None:
        try:
            self.client.call("POST", "/stop", {"instance": self.instance})
        except LaunchError:
            pass


class HostClient:
    def __init__(self, url: str | None = None, token: str | None = None):
        self.url = (url or os.environ.get(HOST_URL_ENV, "")).rstrip("/")
        self.token = token or os.environ.get(HOST_TOKEN_ENV, "")
        if not self.url:
            raise LaunchError(f"{HOST_URL_ENV} is not set")

    def call(self, method: str, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            raise LaunchError(f"host service {exc.code}: {detail}") from exc
        except OSError as exc:
            raise LaunchError(f"host service unreachable at {self.url}: {exc}") from exc


def start_game(
    manifest: Manifest, *, port: int, launcher: str | None = None
) -> GameHandle:
    """Start locally, or through the host service when running inside the builder sandbox."""

    if os.environ.get(HOST_URL_ENV):
        client = HostClient()
        reply = client.call(
            "POST",
            "/launch",
            {"package": manifest.id, "port": port, "launcher": launcher},
        )
        return RemoteGame(client, reply["instance"])
    return start_local(manifest, port=port, launcher=launcher)
