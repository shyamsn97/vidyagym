"""`GameAdapter` for any game whose mod speaks the VidyaGym bridge protocol."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import gymnasium as gym

from vidyagym.bridge.client import (
    BridgeClient,
    BridgeError,
    BridgeTimeout,
    frame_option,
    observed_from_reply,
)
from vidyagym.bridge.codec import BridgeProtocolError, from_wire, to_wire
from vidyagym.bridge.connection import BridgeConnection
from vidyagym.launch.game import GameHandle, fps_cap_mechanism
from vidyagym.package.manifest import Manifest
from vidyagym.runtime.env import ContractViolation
from vidyagym.schemas import (
    AdapterConfig,
    CapabilitySet,
    GameEvent,
    Observed,
    ResetResult,
)

READY_POLL_S = 0.005


class BridgeAdapter:
    """Connects to (or launches) the game, then maps bridge replies to observations.

    `config.options`:
      - `port`: override the manifest port.
      - `attach`: `"auto"` (default) uses a running bridge or launches the game,
        `True` only attaches, `False` always launches.
      - `launcher`: force `native`, `crossover`, or `proton`.
      - `via`: a launch method (see `vidyagym host methods`).
      - `window`: game window size, e.g. `"1920x1080"` (default: the manifest's `window`).
      - `frame`: pixels observation size, e.g. `"640x360"` (default: the manifest's `frame`).
    """

    def __init__(
        self,
        manifest: Manifest,
        *,
        observation_space: gym.Space,
        action_space: gym.Space,
        config: AdapterConfig,
        noop_action: Any = None,
        probe_action: Any = None,
        probe_region: tuple[int, int, int, int] | None = None,
        probe_settle: float | None = None,
    ):
        self.manifest = manifest
        self.observation_space = observation_space
        self.action_space = action_space
        self.config = config
        self.noop_action = noop_action
        self.probe_action = probe_action
        self.probe_region = probe_region
        self.probe_settle = probe_settle
        self.port = int(config.options.get("port", manifest.port))
        self.attach = config.options.get("attach", "auto")
        self.fps_cap = config.timing.get("fps_cap")
        self.supports_fps_cap = True
        if self.fps_cap is not None:
            fps_cap_mechanism(
                manifest, config.options.get("launcher"), config.options.get("via")
            )
        self.capabilities: CapabilitySet | None = None
        self.hello: dict[str, Any] | None = None
        self.connections = 0
        """Bridge connections opened so far; a change between episodes means the game restarted."""
        self._connection: BridgeConnection | None = None
        self._seq = -1
        self._epoch: int | None = None
        self.window_pixels = manifest.pixels == "window" and bool(
            frame_option(observation_space)
        )
        """Pixels come from capturing the game window, not from the bridge."""

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> ResetResult:
        self._ensure_connected()
        frame = {} if self.window_pixels else frame_option(self.observation_space)
        options = {**frame, **(options or {})}
        reply, pixels = self._client().reset(
            seed, options, timeout=self.manifest.reset_timeout_s
        )
        return self._started(reply, pixels)

    def snapshot(self) -> str:
        reply, _ = self._request({"cmd": "snapshot"})
        if not isinstance(reply.get("id"), str):
            raise BridgeProtocolError("snapshot reply needs a string id")
        return reply["id"]

    def restore(self, snapshot_id: str) -> ResetResult:
        reply, pixels = self._request({"cmd": "restore", "id": snapshot_id})
        return self._started(reply, pixels)

    def _started(self, reply: dict[str, Any], pixels: Any) -> ResetResult:
        self._seq = -1
        self._epoch = reply.get("epoch")
        return ResetResult(
            observation=self._observation(reply, pixels),
            info=dict(reply.get("info", {})),
            epoch=self._epoch,
            tick=reply.get("tick"),
            fingerprint=reply.get("fingerprint"),
        )

    def act(self, action: Any) -> int:
        seq = self._seq + 1
        self._client().act(seq, to_wire(action), timeout=self.manifest.step_timeout_s)
        self._seq = seq
        return seq

    def observe(self, *, ready_after: int | None = None, pixels: bool = True) -> Observed:
        polled = self._wait_ready(ready_after) if ready_after is not None else []
        reply, frame, t = self._client().observe(
            pixels=pixels and not self.window_pixels, timeout=self.manifest.step_timeout_s
        )
        observation = self._observation(reply, frame) if pixels else None
        observed = observed_from_reply(reply, t, observation, self._epoch)
        if polled:
            observed = replace(observed, events=(*polled, *observed.events))
        return observed

    def _wait_ready(self, seq: int) -> list[GameEvent]:
        """Poll (without pixels) until the game applied `seq` and accepts input; returns the
        events those polls drained."""

        deadline = time.monotonic() + self.manifest.step_timeout_s
        events: list[GameEvent] = []
        while True:
            reply, _, t = self._client().observe(
                pixels=False, timeout=self.manifest.step_timeout_s
            )
            if "ready" not in reply:
                raise ContractViolation(
                    "timing until: ready, but the bridge's observe reply has no `ready`"
                )
            events.extend(observed_from_reply(reply, t, None, self._epoch).events)
            applied = reply.get("seq")
            if reply["ready"] is True and (applied is None or applied >= seq):
                return events
            if time.monotonic() > deadline:
                raise BridgeTimeout(
                    f"the game did not accept input again within "
                    f"{self.manifest.step_timeout_s:g}s of action {seq} (never `ready: true`)"
                )
            time.sleep(READY_POLL_S)

    @property
    def game(self) -> GameHandle | None:
        """The game this adapter launched, if any."""

        return self._connection.game if self._connection is not None else None

    def detach(self) -> GameHandle | None:
        """Hand over the game this adapter launched so `close()` leaves it running."""

        return self._connection.detach() if self._connection is not None else None

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _ensure_connected(self) -> None:
        if self._connection is not None and self._connection.connected:
            return
        game = self.detach()
        self._connection = BridgeConnection.open(
            self.manifest,
            port=self.port,
            attach=self.attach,
            launcher=self.config.options.get("launcher"),
            via=self.config.options.get("via"),
            window=self.config.options.get("window"),
            fps_cap=self.fps_cap,
        )
        self.connections += 1
        if game is not None:
            if self._connection.game is None:
                self._connection.game = game
            else:
                game.stop()
        self.hello = self._connection.hello
        self.capabilities = self._connection.capabilities

    def _client(self) -> BridgeClient:
        if self._connection is None:
            raise BridgeError("bridge is not connected; call reset() first")
        return self._connection.client

    def _request(self, message: dict[str, Any], timeout: float | None = None):
        return self._client().request(message, timeout)

    def _capture(self, shape: tuple[int, int]) -> Any:
        from vidyagym.host import HostError, host

        try:
            frame = host().capture(
                self.manifest,
                port=self.port,
                shape=shape,
                window=self.config.options.get("window"),
            )
        except HostError as exc:
            raise BridgeError(f"capturing the game window: {exc}") from exc
        return frame.pixels

    def _observation(self, reply: dict[str, Any], pixels: Any) -> Any:
        space = self.observation_space
        if not isinstance(space, gym.spaces.Dict) or not (
            {"pixels", "state"} & set(space.spaces)
        ):
            return from_wire(reply.get("state"), space)
        observation: dict[str, Any] = {}
        for key, sub in space.spaces.items():
            if key == "pixels":
                if self.window_pixels:
                    pixels = self._capture(sub.shape[:2])
                if pixels is None:
                    raise BridgeProtocolError(
                        "observation_space has pixels but none were sent"
                    )
                observation[key] = pixels
            elif key == "state":
                observation[key] = from_wire(reply.get("state"), sub)
            else:
                observation[key] = from_wire(reply.get(key), sub, key)
        return observation
