"""`GameAdapter` for any game whose mod speaks the VidyaGym bridge protocol."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import gymnasium as gym

from vidyagym.runtime.bridge.client import (
    BridgeClient,
    BridgeError,
    BridgeTimeout,
    observed_from_reply,
)
from vidyagym.gym.codec import BridgeProtocolError, from_wire, to_wire
from vidyagym.runtime.bridge.connection import BridgeConnection
from vidyagym.runtime.bridge.diagnostics import diagnose
from vidyagym.runtime.bridge.poll import observe_until_applied
from vidyagym.runtime.launch.game import GameHandle
from vidyagym.runtime.launch.run import CLEAN
from vidyagym.gym.env import ContractViolation
from vidyagym.gym.input_space import InputConfig
from vidyagym.runtime.operations import GameOperations
from vidyagym.runtime.specs import (
    BridgeSpec,
    CaptureOptions,
    InputOptions,
    ReleaseInputOptions,
)
from vidyagym.schemas import (
    AdapterConfig,
    CapabilitySet,
    GameEvent,
    Observed,
    ResetResult,
    parse_resolution,
)

READY_POLL_S = 0.005


class BridgeAdapter:
    """Connects to (or launches) the game, then maps bridge replies to observations.

    `config.options`:
      - `port`: override the manifest port.
      - `attach`: `"auto"` (default) uses a running bridge or launches the game,
        `True` only attaches, `False` always launches.
      - `via`: a launch method (see `vidyagym host methods`).
      - `window`: game window size, e.g. `"1920x1080"` (default: the manifest's `window`).
      - `frame`: pixels observation size, e.g. `"640x360"` (default: the manifest's `frame`).
    """

    def __init__(
        self,
        spec: BridgeSpec,
        operations: GameOperations,
        *,
        observation_space: gym.Space,
        action_space: gym.Space,
        config: AdapterConfig,
        noop_action: Any = None,
        probe_action: Any = None,
        probe_region: tuple[int, int, int, int] | None = None,
        probe_settle: float | None = None,
        input_config: InputConfig | None = None,
    ):
        self.spec = spec
        self.operations = operations
        self.capture_pixels = bool(config.options.get("capture_pixels", True))
        if (
            not self.capture_pixels
            and isinstance(observation_space, gym.spaces.Dict)
            and "pixels" in observation_space.spaces
        ):
            observation_space = gym.spaces.Dict(
                {k: v for k, v in observation_space.spaces.items() if k != "pixels"}
            )
        self.observation_space = observation_space
        self.action_space = action_space
        self.config = config
        self.noop_action = noop_action
        self.probe_action = probe_action
        self.probe_region = probe_region
        self.probe_settle = probe_settle
        self.input_config = input_config or InputConfig.from_dict(
            spec.input, default_mode="bridge"
        )
        self._active_controls_override: tuple[str, ...] | None = None
        self._needs_focus = self.input_config.focus_on_reset
        self.port = int(config.options.get("port", spec.port))
        self.attach = config.options.get("attach", "auto")
        self.fps_cap = config.timing.get("fps_cap")
        self.supports_fps_cap = True
        self.capabilities: CapabilitySet | None = None
        self.hello: dict[str, Any] | None = None
        self.connections = 0
        """Bridge connections opened so far; a change between episodes means the game restarted."""
        self._connection: BridgeConnection | None = None
        self._last_pixels = None
        self._last_completed: str | None = None
        self._seq = -1
        self._epoch: int | None = None

    @property
    def active_controls(self) -> tuple[str, ...]:
        """Optional subset of action keys active in this game (for qualification & masking)."""

        return self.input_config.active_controls

    def set_active_controls_override(self, controls: tuple[str, ...] | None) -> None:
        """Dynamic per-step active controls override from `VidyaEnv` / `task.action_mask`."""

        self._active_controls_override = controls

    def _effective_input_config_dict(self) -> dict[str, Any]:
        cfg = self.input_config.to_dict()
        if self._active_controls_override is not None:
            cfg["active_controls"] = list(self._active_controls_override)
        return cfg

    def _release_host_input(self) -> None:
        if self.input_config.mode in ("host", "hybrid") and callable(
            getattr(self.operations, "release_input", None)
        ):
            try:
                self.operations.release_input(ReleaseInputOptions(port=self.port))
            except Exception:
                pass

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> ResetResult:
        self._release_host_input()
        self._ensure_connected(seed, options)
        with diagnose("reset", previous=self._last_completed, game=self.game,
                      seed=seed, options=options, pixels=self._last_pixels):
            reply = self._client().reset(seed, options or {}, timeout=self.spec.reset_timeout_s)
            self._needs_focus = self.input_config.focus_on_reset
            speed = float((options or {}).get("speed", 1.0) or 1.0)
            if speed != 1.0 and self.capabilities is not None and not self.capabilities.timescale:
                raise BridgeError(
                    f"speed={speed:g} requested but bridge {self.spec.id!r} does not "
                    "claim capabilities.timescale; implement options['speed'] in reset() and set "
                    '"timescale": true in hello.capabilities, or train at speed=1.0'
                )
            result = self._started(reply)
            self._last_completed = "reset"
            return result

    def snapshot(self) -> str:
        reply = self._request({"cmd": "snapshot"})
        if not isinstance(reply.get("id"), str):
            raise BridgeProtocolError("snapshot reply needs a string id")
        return reply["id"]

    def restore(self, snapshot_id: str) -> ResetResult:
        return self._started(self._request({"cmd": "restore", "id": snapshot_id}))

    def _started(self, reply: dict[str, Any]) -> ResetResult:
        self._seq = -1
        self._epoch = reply.get("epoch")
        observation, _, _ = self._observation(reply)
        return ResetResult(
            observation=observation,
            info=dict(reply.get("info", {})),
            epoch=self._epoch,
            tick=reply.get("tick"),
            fingerprint=reply.get("fingerprint"),
        )

    def act(self, action: Any, *, ticks: int | None = None) -> int:
        seq = self._seq + 1
        wire = to_wire(action)
        mode = self.input_config.mode
        if mode in ("host", "hybrid"):
            focus = self._needs_focus
            self._needs_focus = False
            try:
                self.operations.send_input(
                    InputOptions(
                        port=self.port,
                        action=wire if isinstance(wire, dict) else {},
                        config=self._effective_input_config_dict(),
                        focus=focus,
                    )
                )
            except Exception as exc:
                raise BridgeError(f"sending host input: {exc}") from exc
        bridge_action = {} if mode == "host" else wire
        self._client().act(
            seq, bridge_action, ticks=ticks, timeout=self.spec.step_timeout_s
        )
        self._seq = seq
        self._last_completed = "act"
        return seq

    def observe(self, *, ready_after: int | None = None, pixels: bool = True) -> Observed:
        polled = self._wait_ready(ready_after) if ready_after is not None else []
        start = time.perf_counter()
        reply, t = self._client().observe(timeout=self.spec.step_timeout_s)
        rpc = time.perf_counter() - start
        observation, shown, capture = self._observation(reply) if pixels else (None, None, None)
        frame_age = t - shown if shown is not None else None
        observed = observed_from_reply(reply, t, observation, self._epoch, frame_age)
        self._last_completed = "observe"
        return replace(
            observed, events=(*polled, *observed.events),
            observe_rpc_duration=rpc, capture_duration=capture,
        )

    def _wait_ready(self, seq: int) -> list[GameEvent]:
        """Poll until the game applied `seq` and accepts input; returns the events those polls
        drained."""

        def observe() -> tuple[dict[str, Any], float]:
            reply, received = self._client().observe(timeout=self.spec.step_timeout_s)
            if "ready" not in reply:
                raise ContractViolation(
                    "timing until: ready, but the bridge's observe reply has no `ready`"
                )
            return reply, received

        try:
            result = observe_until_applied(
                observe,
                seq,
                deadline=time.monotonic() + self.spec.step_timeout_s,
                poll_s=READY_POLL_S,
                require_ready=True,
                events_from_reply=lambda reply, received: observed_from_reply(
                    reply, received, None, self._epoch
                ).events,
            )
        except TimeoutError as exc:
            raise BridgeTimeout(
                f"the game did not accept input again within "
                f"{self.spec.step_timeout_s:g}s of action {seq} ({exc})"
            ) from None
        except ValueError as exc:
            raise ContractViolation(str(exc)) from None
        return list(result.events)

    @property
    def game(self) -> GameHandle | None:
        """The game this adapter launched, if any."""

        return self._connection.game if self._connection is not None else None

    def detach(self) -> GameHandle | None:
        """Hand over the game this adapter launched so `close()` leaves it running."""

        return self._connection.detach() if self._connection is not None else None

    def close(self) -> dict[str, Any] | None:
        self._release_host_input()
        if self._connection is not None:
            result = self._connection.close()
            if result is None or result.get("terminal_state") == CLEAN:
                self._connection = None
            return result
        return None

    def _ensure_connected(self, seed: int | None = None, options: dict | None = None) -> None:
        if self._connection is not None and self._connection.connected:
            return
        game = self.detach()
        window = self.config.options.get("window")
        self._connection = BridgeConnection.open(
            self.spec,
            self.operations,
            port=self.port,
            attach=self.attach,
            via=self.config.options.get("via"),
            window=parse_resolution(window) if window else None,
            fps_cap=self.fps_cap,
            reset_seed=seed,
            reset_options=options,
        )
        self.connections += 1
        if game is not None:
            if self._connection.game is None:
                self._connection.game = game
            else:
                result = game.stop()
                if result.get("terminal_state") != CLEAN:
                    raise BridgeError(
                        "superseded game cleanup ended in "
                        f"{result.get('terminal_state') or 'unknown state'}"
                    )
        self.hello = self._connection.hello
        self.capabilities = self._connection.capabilities
        self._last_completed = "hello"
        self._last_pixels = None

    def _client(self) -> BridgeClient:
        if self._connection is None:
            raise BridgeError("bridge is not connected; call reset() first")
        return self._connection.client

    def _request(self, message: dict[str, Any], timeout: float | None = None):
        return self._client().request(message, timeout)

    def capture_window(self, shape: tuple[int, int] | None = None) -> Any:
        """The game window now (`vidyagym.capture.Frame`), scaled to `shape` =
        `(height, width)`."""

        try:
            window = self.config.options.get("window")
            frame = self.operations.capture(
                CaptureOptions(
                    port=self.port,
                    shape=shape,
                    window=parse_resolution(window) if window else None,
                )
            )
        except Exception as exc:
            raise BridgeError(f"capturing the game window: {exc}") from exc
        return frame

    def _observation(self, reply: dict[str, Any]) -> tuple[Any, float | None, float | None]:
        """Return the observation, capture timestamp and capture duration in seconds."""

        space = self.observation_space
        if not isinstance(space, gym.spaces.Dict) or not (
            {"pixels", "state"} & set(space.spaces)
        ):
            return from_wire(reply.get("state"), space), None, None
        observation: dict[str, Any] = {}
        shown = capture = None
        for key, sub in space.spaces.items():
            if key == "pixels":
                start = time.perf_counter()
                frame = self.capture_window(sub.shape[:2])
                capture = time.perf_counter() - start
                observation[key], shown = frame.pixels, frame.t
                self._last_pixels = frame.pixels
            elif key == "state":
                observation[key] = from_wire(reply.get("state"), sub)
            else:
                observation[key] = from_wire(reply.get(key), sub, key)
        return observation, shown, capture
