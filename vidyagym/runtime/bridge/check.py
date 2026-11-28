"""`vidyagym bridge check`: fast protocol conformance against a running bridge."""

from __future__ import annotations

import contextlib
import importlib
import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym

from vidyagym.runtime.bridge.client import BridgeClient, BridgeError
from vidyagym.runtime.bridge.poll import observe_until_applied
from vidyagym.gym.codec import from_wire, to_wire
from vidyagym.checks import Checklist, CheckSuite, Fail, check
from vidyagym.gym.env import ContractViolation
from vidyagym.schemas import CapabilitySet, QualificationReport

POLL_S = 0.01
APPLY_WITHIN = 2.0
"""Seconds a game may take to apply an action before `observe` reports it."""


class BridgeChecks(CheckSuite):
    """Handshake, reset, act and observe checks against a running bridge; never launches
    anything.

    `wait` seconds are spent retrying the connection, for a game that is still starting.
    `until="ready"` also waits for `ready: true` after each action. `capture` (`(height, width)`
    -> `vidyagym.capture.Frame`) reads the game window for the `pixels` observation; without it
    only the bridge's replies are checked.
    """

    report_kind = QualificationReport

    def __init__(
        self,
        host: str,
        port: int,
        *,
        action_space: gym.Space | None = None,
        observation_space: gym.Space | None = None,
        action: Any = None,
        steps: int = 20,
        seed: int = 0,
        reset_options: dict[str, Any] | None = None,
        name: str | None = None,
        wait: float = 0.0,
        until: str = "period",
        capture: Callable[[tuple[int, int]], Any] | None = None,
    ):
        self.host, self.port = host, port
        self.action_space, self.observation_space = action_space, observation_space
        self.action, self.steps, self.seed = action, steps, seed
        self.reset_options = reset_options or {}
        self.name, self.wait, self.until, self.capture = name, wait, until, capture
        self.client = BridgeClient(host, port, timeout=30)
        self.capabilities: CapabilitySet | None = None
        self.fingerprint: Any = None
        self.epoch: Any = None
        self.tick: Any = None

    def teardown(self, checklist: Checklist) -> None:
        if self.capabilities is not None:
            with contextlib.suppress(Exception):
                self.client.reset(self.seed, self.reset_options)
        self.client.close()

    def report_fields(self) -> dict[str, Any]:
        return {
            "adapter_id": self.name or f"{self.host}:{self.port}",
            "capabilities": self.capabilities,
        }

    @check("connect")
    def connect(self) -> str:
        where = f"{self.host}:{self.port}"
        if self.wait > 0:
            try:
                self.client.connect(self.wait)
            except BridgeError as exc:
                raise Fail(f"nothing listened on {where} within {self.wait}s") from exc
        elif not self.client.try_connect(timeout=3):
            raise Fail(f"nothing is listening on {where}")
        return where

    @check("hello")
    def hello(self) -> str:
        reply = self.client.hello()
        for key in ("game", "game_version", "bridge_version", "capabilities"):
            if key not in reply:
                raise Fail(f"hello reply is missing {key!r}")
        self.capabilities = CapabilitySet.model_validate(reply["capabilities"])
        return f"{reply['game']} {reply['game_version']}"

    @check("reset")
    def reset(self) -> str:
        reply = self._reset()
        self.fingerprint = reply["fingerprint"]
        return f"fingerprint {str(reply['fingerprint'])[:12]}"

    @check("stepping", name="step_protocol")
    def stepping(self) -> str:
        """`act` then `observe`, `steps` times: the reply echoes the seq, the game applies it
        within `APPLY_WITHIN` seconds, and events arrive in order with ages."""

        if self.action is None and self.action_space is None:
            raise Fail("pass an adapter id or --action so steps can be sent")
        if self.action_space is not None:
            self.action_space.seed(self.seed)
        assert self.capabilities is not None
        event_seq, applied_in = -1, []
        for seq in range(self.steps):
            value = self.action if self.action is not None else to_wire(self.action_space.sample())
            try:
                self.client.act(seq, value)
            except ContractViolation as exc:
                raise Fail(f"act {seq}: {exc}") from None
            sent = time.perf_counter()
            try:
                polled = observe_until_applied(
                    self.client.observe,
                    seq,
                    deadline=sent + APPLY_WITHIN,
                    poll_s=POLL_S,
                    require_ready=self.until == "ready",
                )
            except (TimeoutError, ValueError) as exc:
                raise Fail(f"{APPLY_WITHIN:g}s after act {seq}: {exc}") from None
            for reply in polled.replies:
                for key in ("epoch", "state"):
                    if reply.get(key) is None:
                        raise Fail(f"observe reply after act {seq} is missing {key!r}")
                if reply["epoch"] != self.epoch:
                    raise Fail(f"observe epoch {reply['epoch']} is not the reset's {self.epoch}")
                event_seq = self._check_events(reply, event_seq)
                self._check_timing_fields(reply)
            reply = polled.reply
            applied_in.append(polled.received_at - sent)
            self._check_observation(reply)
        slowest = max(applied_in) * 1000
        return f"{self.steps} actions applied, slowest seen after {slowest:.0f} ms"

    def _check_events(self, reply: dict[str, Any], previous: int) -> int:
        for event in reply.get("events", []):
            for key in ("seq", "kind", "age_ms"):
                if key not in event:
                    raise Fail(f"event {event!r} is missing {key!r}")
            if event["seq"] <= previous:
                raise Fail(f"event seq {event['seq']} does not follow {previous}")
            if not isinstance(event["age_ms"], (int, float)) or event["age_ms"] < 0:
                raise Fail(f"event age_ms must be a non-negative number, got {event['age_ms']!r}")
            previous = event["seq"]
        return previous

    def _check_timing_fields(self, reply: dict[str, Any]) -> None:
        assert self.capabilities is not None
        needed = []
        if self.capabilities.ready or self.until == "ready":
            needed.append("ready")
        if self.capabilities.frame_times:
            needed.append("frame_interval_ms")
        for key in needed:
            if reply.get(key) is None:
                raise Fail(f"observe reply is missing {key!r} (see the capabilities claimed)")
        if "ready" in needed and not isinstance(reply["ready"], bool):
            raise Fail(f"ready must be true or false, got {reply['ready']!r}")

    @check("stepping")
    def reset_fingerprint(self) -> str:
        first_epoch = self.epoch
        reply = self._reset()
        if reply["epoch"] == first_epoch:
            raise Fail("epoch did not change across resets")
        seeded = bool(
            self.capabilities is not None
            and (self.capabilities.seeded_reset or self.capabilities.deterministic)
        )
        if seeded and reply["fingerprint"] != self.fingerprint:
            raise Fail(
                f"same-seed reset fingerprints differ: {self.fingerprint} != "
                f"{reply['fingerprint']}"
            )
        return f"fingerprint {str(reply['fingerprint'])[:12]}"

    def _reset(self) -> dict[str, Any]:
        reply = self.client.reset(self.seed, self.reset_options)
        for key in ("epoch", "tick", "fingerprint", "state"):
            if key not in reply:
                raise Fail(f"reset reply is missing {key!r}")
        self.epoch, self.tick = reply["epoch"], reply["tick"]
        self._check_observation(reply)
        return reply

    def _check_observation(self, reply: dict[str, Any]) -> None:
        space = self.observation_space
        if not isinstance(space, gym.spaces.Dict):
            return
        if "pixels" in space.spaces and self.capture is not None:
            try:
                pixels = self.capture(space["pixels"].shape[:2]).pixels
            except BridgeError as exc:
                raise Fail(str(exc)) from None
            if pixels not in space["pixels"]:
                raise Fail(
                    f"pixels shape {pixels.shape}/{pixels.dtype} do not match "
                    f"{space['pixels']}"
                )
        if "state" in space.spaces:
            value = from_wire(reply.get("state"), space["state"])
            if value not in space["state"]:
                raise Fail(f"state {reply.get('state')!r} is outside the state space")


def check_bridge(host: str, port: int, **settings: Any) -> QualificationReport:
    """Run `BridgeChecks` (see its settings) against a running bridge."""

    return BridgeChecks(host, port, **settings).run()  # type: ignore[return-value]


def check_installed_bridge(
    adapter: str | None = None,
    *,
    port: int | None = None,
    host: str | None = None,
    action: Any = None,
    reset_options: dict[str, Any] | None = None,
    steps: int = 20,
    on_launch: Callable[[str], None] = print,
) -> QualificationReport:
    """`check_bridge` for an installed adapter: its port, spaces and first task's reset options.

    Launches the game if nothing listens on the port, and leaves it running afterwards.
    """

    from vidyagym.runtime.bridge.client import bridge_host, listening
    from vidyagym.runtime.bridge.connection import BridgeConnection
    resolve_installed_environment = importlib.import_module(
        "vidyagym.package.installed"
    ).resolve_installed_environment

    observation_space = action_space = manifest = capture = None
    installed = None
    if adapter:
        installed = resolve_installed_environment(adapter)
        built = installed.adapter
        observation_space, action_space = installed.observation_space, installed.action_space
        manifest = installed.manifest
        port = port or installed.port
        capture = installed.capture
        if reset_options is None:
            reset_options = installed.task.reset_options(0)
    if port is None:
        raise ValueError("pass an adapter id or a port")
    host = host or bridge_host()
    if manifest is not None and manifest.launch and not listening(host, port):
        on_launch(
            f"nothing on {host}:{port}; launching {manifest.id} "
            f"(up to {manifest.ready_timeout_s:g}s)"
        )
        connection = BridgeConnection.open(
            built.spec,
            built.operations,
            port=port,
            host=host,
            attach=False,
        )
        game = connection.detach()
        connection.disconnect()
        if game is not None:
            on_launch(
                f"game is up (instance {getattr(game, 'instance', None) or game.pid}); "
                "it stays running for the next command"
            )
    try:
        return check_bridge(
            host,
            port,
            action_space=action_space,
            observation_space=observation_space,
            action=action,
            steps=steps,
            reset_options=reset_options or {},
            name=adapter,
            until=(manifest.timing.get("until", "period") if manifest else "period"),
            capture=capture,
        )
    finally:
        if installed is not None:
            installed.close()
