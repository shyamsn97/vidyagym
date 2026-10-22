"""`GameAdapter` for any game whose mod speaks the VidyaGym bridge protocol."""

from __future__ import annotations

import os
from typing import Any

import gymnasium as gym

from vidyagym.bridge.client import BRIDGE_PROTOCOL_VERSION, BridgeClient, BridgeError
from vidyagym.bridge.codec import BridgeProtocolError, from_wire, to_wire
from vidyagym.launch.process import GameHandle, start_game
from vidyagym.package.manifest import Manifest
from vidyagym.runtime.env import ContractViolation
from vidyagym.schemas import (
    AdapterConfig,
    CapabilitySet,
    GameEvent,
    ResetResult,
    Transition,
)

BRIDGE_HOST_ENV = "VIDYAGYM_BRIDGE_HOST"


class BridgeAdapter:
    """Connects to (or launches) the game, then maps bridge replies to transitions.

    `config.options`:
      - `port`: override the manifest port.
      - `attach`: `"auto"` (default) uses a running bridge or launches the game,
        `True` only attaches, `False` always launches.
      - `launcher`: force `native`, `crossover`, or `proton`.
    """

    def __init__(
        self,
        manifest: Manifest,
        *,
        observation_space: gym.Space,
        action_space: gym.Space,
        config: AdapterConfig,
        noop_action: Any = None,
    ):
        self.manifest = manifest
        self.observation_space = observation_space
        self.action_space = action_space
        self.config = config
        self.noop_action = noop_action
        self.host = os.environ.get(BRIDGE_HOST_ENV, "127.0.0.1")
        self.port = int(config.options.get("port", manifest.port))
        self.attach = config.options.get("attach", "auto")
        self.capabilities: CapabilitySet | None = None
        self.hello: dict[str, Any] | None = None
        self._client: BridgeClient | None = None
        self._game: GameHandle | None = None
        self._seq = -1
        self._epoch: int | None = None

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> ResetResult:
        self._ensure_connected()
        height, width, _ = self.observation_space["pixels"].shape
        options = {"frame": [height, width], **(options or {})}
        reply, pixels = self._request(
            {"cmd": "reset", "seed": seed, "options": to_wire(options)}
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

    def step(self, action: Any) -> Transition:
        seq = self._seq + 1
        reply, pixels = self._request(
            {
                "cmd": "step",
                "seq": seq,
                "action": to_wire(action),
                "ticks": self.config.ticks_per_step,
            }
        )
        if reply.get("seq") != seq:
            raise ContractViolation(
                f"bridge replied to seq {reply.get('seq')!r}, expected {seq} (stale reply)"
            )
        self._seq = seq
        epoch = reply.get("epoch", self._epoch)
        events = tuple(
            GameEvent(
                seq=event["seq"],
                epoch=epoch,
                tick=event.get("tick"),
                kind=event["kind"],
                actor=event.get("actor"),
                payload=event.get("payload", {}),
            )
            for event in reply.get("events", [])
        )
        return Transition(
            observation=self._observation(reply, pixels),
            events=events,
            epoch=epoch,
            tick_start=reply.get("start_tick"),
            tick_end=reply.get("end_tick"),
            action_seq=seq,
            info=dict(reply.get("info", {})),
        )

    def detach(self) -> GameHandle | None:
        """Hand over the game this adapter launched so `close()` leaves it running."""

        game, self._game = self._game, None
        return game

    def close(self) -> None:
        if self._client is not None:
            if self._client.connected:
                try:
                    self._client.request({"cmd": "close"})
                except (BridgeError, BridgeProtocolError):
                    pass
            self._client.close()
            self._client = None
        if self._game is not None:
            self._game.stop()
            self._game = None

    def _ensure_connected(self) -> None:
        if self._client is not None and self._client.connected:
            return
        client = BridgeClient(self.host, self.port)
        attached = self.attach in ("auto", True) and client.try_connect()
        if not attached:
            if self.attach is True:
                raise BridgeError(
                    f"no bridge listening on {self.host}:{self.port} and attach=True"
                )
            self._game = start_game(
                self.manifest,
                port=self.port,
                launcher=self.config.options.get("launcher"),
            )
            try:
                client.connect(self.manifest.ready_timeout_s, alive=self._game.alive)
            except BridgeError as exc:
                log = self._game.log_tail()
                self._game.stop()
                self._game = None
                raise BridgeError(f"{exc}\n--- game log tail ---\n{log}") from exc
        self._client = client
        hello, _ = self._request({"cmd": "hello", "protocol": BRIDGE_PROTOCOL_VERSION})
        if hello.get("protocol") != BRIDGE_PROTOCOL_VERSION:
            raise BridgeProtocolError(
                f"bridge speaks protocol {hello.get('protocol')!r}, "
                f"VidyaGym expects {BRIDGE_PROTOCOL_VERSION}"
            )
        self.hello = hello
        self.capabilities = CapabilitySet.model_validate(hello.get("capabilities", {}))

    def _request(self, message: dict[str, Any]):
        if self._client is None:
            raise BridgeError("bridge is not connected; call reset() first")
        return self._client.request(message)

    def _observation(self, reply: dict[str, Any], pixels: Any) -> Any:
        space = self.observation_space
        if not isinstance(space, gym.spaces.Dict) or not (
            {"pixels", "state"} & set(space.spaces)
        ):
            return from_wire(reply.get("state"), space)
        observation: dict[str, Any] = {}
        for key, sub in space.spaces.items():
            if key == "pixels":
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
