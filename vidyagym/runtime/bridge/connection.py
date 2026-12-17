"""A connected bridge using injected, package-bound game operations."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

from vidyagym.runtime.bridge.client import BridgeClient, BridgeError, bridge_host
from vidyagym.runtime.bridge.diagnostics import diagnose
from vidyagym.gym.codec import BridgeProtocolError
from vidyagym.runtime.launch.game import GameHandle
from vidyagym.runtime.operations import GameOperations
from vidyagym.runtime.launch.run import CLEAN
from vidyagym.runtime.specs import BridgeSpec, LaunchOptions
from vidyagym.schemas import CapabilitySet

Attach = bool | str


class BridgeConnection:
    """A bridge that answered `hello`, plus the game this connection launched (if any).

    `close()` ends the session and stops that game; `detach()` first to leave it running.
    `disconnect()` leaves both the session and the game alone.
    """

    def __init__(
        self, client: BridgeClient, hello: dict[str, Any], game: GameHandle | None = None
    ):
        self.client = client
        self.hello = hello
        self.game = game

    @classmethod
    def open(
        cls,
        spec: BridgeSpec,
        operations: GameOperations,
        *,
        port: int | None = None,
        host: str | None = None,
        attach: Attach = "auto",
        via: str | None = None,
        window: tuple[int, int] | None = None,
        fps_cap: float | None = None,
        reset_seed: int | None = None,
        reset_options: dict | None = None,
    ) -> BridgeConnection:
        """`attach`: `"auto"` uses a running bridge or launches the game, `True` only
        attaches, `False` always launches. With `fps_cap` the game must be launched here:
        a running game's frame rate can't be checked."""

        host = host or bridge_host()
        port = port or spec.port
        client = BridgeClient(host, port)
        game = None
        context = {"seed": reset_seed, "options": reset_options}
        if fps_cap is not None and attach is True:
            raise BridgeError("fps_cap needs VidyaGym to launch the game; use attach=False")
        if fps_cap is not None and client.try_connect():
            client.close()
            raise BridgeError(
                f"a game is already running on {host}:{port}, launched without "
                f"fps_cap={fps_cap:g}; stop it (`vidyagym host stop --all`) so VidyaGym can relaunch it"
            )
        with ExitStack() as cleanup:
            if not (attach in ("auto", True) and client.try_connect()):
                is_running = getattr(operations, "is_running", None)
                already_running = callable(is_running) and bool(is_running(port))
                if attach in ("auto", True) and already_running:
                    if fps_cap is not None:
                        raise BridgeError(
                            f"a game is already starting/running on {host}:{port}, launched without "
                            f"fps_cap={fps_cap:g}; stop it (`vidyagym host stop --all`) so VidyaGym can relaunch it"
                        )
                    with diagnose("connect", **context):
                        client.connect(
                            spec.ready_timeout_s,
                            alive=lambda: bool(is_running(port)),
                        )
                else:
                    with diagnose("connect" if attach is True else "launch", **context):
                        if attach is True:
                            raise BridgeError(f"no bridge listening on {host}:{port} and attach=True")
                        game = operations.launch(
                            LaunchOptions(
                                port=port,
                                via=via,
                                window=window,
                                fps_cap=fps_cap,
                            )
                        )
                    cleanup.callback(_stop_cleanly, game)
                    with diagnose("connect", previous="launch", game=game, **context):
                        client.connect(spec.ready_timeout_s, alive=game.alive)
            cleanup.callback(client.close)
            with diagnose("hello", previous="connect", game=game, **context):
                hello = client.hello()
            cleanup.pop_all()
        return cls(client, hello, game)

    @property
    def connected(self) -> bool:
        return self.client.connected

    @property
    def capabilities(self) -> CapabilitySet:
        return CapabilitySet.model_validate(self.hello.get("capabilities", {}))

    def request(self, message: dict[str, Any], timeout: float | None = None):
        return self.client.request(message, timeout)

    def detach(self) -> GameHandle | None:
        """Hand over the launched game so `close()` leaves it running."""

        game, self.game = self.game, None
        return game

    def disconnect(self) -> None:
        """Drop the socket without ending the session; the bridge and game keep running."""

        self.client.close()

    def close(self) -> dict[str, Any] | None:
        if self.client.connected:
            try:
                self.client.request({"cmd": "close"})
            except (BridgeError, BridgeProtocolError):
                pass
        self.client.close()
        if self.game is not None:
            result = self.game.stop()
            if result.get("terminal_state") == CLEAN:
                self.game = None
            return result
        return None


def _stop_cleanly(game: GameHandle) -> None:
    result = game.stop()
    terminal = result.get("terminal_state")
    if terminal != CLEAN:
        raise BridgeError(f"game cleanup ended in {terminal or 'unknown state'}")
