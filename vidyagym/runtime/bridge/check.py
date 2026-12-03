"""`vidyagym bridge check`: fast protocol conformance against a running bridge."""

from __future__ import annotations

import contextlib
import importlib
import time
from collections.abc import Callable
from typing import Any

import gymnasium as gym

from vidyagym.runtime.bridge.client import BridgeClient, BridgeError, observed_from_reply
from vidyagym.runtime.bridge.poll import observe_until_applied
from vidyagym.gym.codec import from_wire, to_wire
from vidyagym.checks import Checklist, CheckSuite, Fail, check
from vidyagym.gym.env import ContractViolation
from vidyagym.gym.validation import (
    EVENT_TOLERANCE_S,
    OrderingViolation,
    validate_action,
    validate_events,
)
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
        reset_timeout_s: float = 60.0,
        step_timeout_s: float = 30.0,
        step_hz: float | None = None,
        start_matches: Callable[[Any], Any] | None = None,
        input_mode: str = "bridge",
        send_input: Callable[[dict[str, Any], bool], Any] | None = None,
        release_input: Callable[[], Any] | None = None,
        active_controls: tuple[str, ...] = (),
        noop_action: Any = None,
    ):
        self.host, self.port = host, port
        self.action_space, self.observation_space = action_space, observation_space
        self.action, self.steps, self.seed = action, steps, seed
        self.reset_options = reset_options or {}
        self.name, self.wait, self.until, self.capture = name, wait, until, capture
        self.reset_timeout_s = reset_timeout_s
        self.step_timeout_s = step_timeout_s
        self.step_hz = step_hz
        self.start_matches = start_matches
        self.input_mode = input_mode
        self.send_input = send_input
        self.release_input = release_input
        self.active_controls = tuple(active_controls)
        self.noop_action = noop_action
        self.client = BridgeClient(host, port, timeout=step_timeout_s)
        self.capabilities: CapabilitySet | None = None
        self.fingerprint: Any = None
        self.epoch: Any = None
        self.tick: Any = None
        self.reset_t: float | None = None

    def teardown(self, checklist: Checklist) -> None:
        if self.release_input is not None:
            with contextlib.suppress(Exception):
                self.release_input()
        if self.capabilities is not None:
            with contextlib.suppress(Exception):
                self.client.reset(
                    self.seed, self.reset_options, timeout=self.reset_timeout_s
                )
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

    def _sample_wire_action(self) -> Any:
        if self.action is not None:
            return self.action
        assert self.action_space is not None
        if self.active_controls and isinstance(self.action_space, gym.spaces.Dict):
            from vidyagym.gym.input_space import build_action_mask, sample_masked_action

            mask = build_action_mask(
                self.action_space,
                noop=self.noop_action,
                active_controls=self.active_controls,
            )
            return to_wire(
                sample_masked_action(
                    self.action_space, action_mask=mask, noop=self.noop_action
                )
            )
        return to_wire(self.action_space.sample())

    def _send_step_action(self, seq: int, value: Any, *, focus: bool = False) -> None:
        if self.input_mode in ("host", "hybrid") and self.send_input is not None:
            self.send_input(value if isinstance(value, dict) else {}, focus)
        bridge_value = {} if self.input_mode == "host" else value
        self.client.act(seq, bridge_value)

    @check("stepping", name="step_protocol")
    def stepping(self) -> str:
        """`act` then `observe`, `steps` times: echoes seq, enforces `action_seq` freshness,
        event ordering + step time-window bounds, and `step_hz` pacing."""

        if self.action is None and self.action_space is None:
            raise Fail("pass an adapter id or --action so steps can be sent")
        if self.action_space is not None:
            self.action_space.seed(self.seed)
        assert self.capabilities is not None
        event_seq, applied_in = -1, []
        prev_t = self.reset_t if self.reset_t is not None else time.perf_counter()

        # Under `until: period` with a declared `step_hz`, test the exact single-observe
        # contract that `VidyaEnv.step()` enforces (no polling loop hiding stale action_seq
        # or slow act+observe+capture pacing).
        if self.until == "period" and self.step_hz is not None and self.step_hz > 0:
            period = 1.0 / float(self.step_hz)
            late = 0
            work_ms: list[float] = []
            for seq in range(self.steps):
                value = self._sample_wire_action()
                act_start = time.perf_counter()
                try:
                    self._send_step_action(seq, value, focus=(seq == 0))
                except ContractViolation as exc:
                    raise Fail(f"act {seq}: {exc}") from None
                act_done = time.perf_counter()
                remaining = (prev_t + period) - act_done
                if remaining > 0:
                    time.sleep(remaining)
                obs_start = time.perf_counter()
                reply, obs_t = self.client.observe()
                for key in ("epoch", "state"):
                    if reply.get(key) is None:
                        raise Fail(f"observe reply after act {seq} is missing {key!r}")
                if reply["epoch"] != self.epoch:
                    raise Fail(f"observe epoch {reply['epoch']} is not the reset's {self.epoch}")
                try:
                    validate_action(reply.get("seq"), seq)
                except OrderingViolation as exc:
                    raise Fail(f"after act {seq}: {exc}") from None
                event_seq = self._check_events(reply, event_seq, obs_t=obs_t, prev_t=prev_t)
                self._check_timing_fields(reply)
                self._check_observation(reply)
                obs_done = time.perf_counter()
                work_s = (act_done - act_start) + (obs_done - obs_start)
                work_ms.append(work_s * 1000.0)
                applied_in.append(obs_done - act_start)
                if (obs_done - prev_t) > (1.25 * period + EVENT_TOLERANCE_S):
                    late += 1
                prev_t = obs_t
            p95_ms = sorted(work_ms)[int(0.95 * (len(work_ms) - 1))] if work_ms else 0.0
            if late / max(self.steps, 1) > 0.15:
                raise Fail(
                    f"{late}/{self.steps} steps missed the {period * 1000:.0f} ms period at "
                    f"step_hz={self.step_hz:g} (act+observe+capture p95={p95_ms:.0f} ms); "
                    "run `vidyagym timing calibrate <env> --write` or make act/observe faster"
                )
            return (
                f"{self.steps} actions applied at {self.step_hz:g} Hz, "
                f"act+observe+capture p95={p95_ms:.0f} ms"
            )

        for seq in range(self.steps):
            value = self._sample_wire_action()
            try:
                self._send_step_action(seq, value, focus=(seq == 0))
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
                    events_from_reply=lambda reply, received: observed_from_reply(
                        reply, received, None, self.epoch
                    ).events,
                    clock=time.perf_counter,
                )
            except (TimeoutError, ValueError) as exc:
                raise Fail(f"{APPLY_WITHIN:g}s after act {seq}: {exc}") from None
            for reply in polled.replies:
                for key in ("epoch", "state"):
                    if reply.get(key) is None:
                        raise Fail(f"observe reply after act {seq} is missing {key!r}")
                if reply["epoch"] != self.epoch:
                    raise Fail(f"observe epoch {reply['epoch']} is not the reset's {self.epoch}")
                self._check_event_shapes(reply)
                self._check_timing_fields(reply)
            try:
                event_seq = validate_events(
                    polled.events,
                    previous_seq=event_seq,
                    epoch=self.epoch,
                    t_start=prev_t,
                    t_end=polled.received_at,
                )
            except OrderingViolation as exc:
                raise Fail(f"after act {seq}: {exc}") from None
            reply = polled.reply
            applied_in.append(polled.received_at - sent)
            self._check_observation(reply)
            prev_t = polled.received_at
        slowest = max(applied_in) * 1000
        return f"{self.steps} actions applied, slowest seen after {slowest:.0f} ms"

    def _check_event_shapes(self, reply: dict[str, Any]) -> None:
        for event in reply.get("events", []):
            for key in ("seq", "kind", "age_ms"):
                if key not in event:
                    raise Fail(f"event {event!r} is missing {key!r}")
            if not isinstance(event["age_ms"], (int, float)) or event["age_ms"] < 0:
                raise Fail(f"event age_ms must be a non-negative number, got {event['age_ms']!r}")

    def _check_events(
        self,
        reply: dict[str, Any],
        previous: int,
        *,
        obs_t: float | None = None,
        prev_t: float | None = None,
    ) -> int:
        self._check_event_shapes(reply)
        if obs_t is not None and prev_t is not None:
            observed = observed_from_reply(reply, obs_t, None, self.epoch)
            try:
                return validate_events(
                    observed.events,
                    previous_seq=previous,
                    epoch=self.epoch,
                    t_start=prev_t,
                    t_end=obs_t,
                )
            except OrderingViolation as exc:
                raise Fail(str(exc)) from None
        for event in reply.get("events", []):
            if event["seq"] <= previous:
                raise Fail(f"event seq {event['seq']} does not follow {previous}")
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
        reply = self.client.reset(
            self.seed, self.reset_options, timeout=self.reset_timeout_s
        )
        self.reset_t = time.perf_counter()
        for key in ("epoch", "tick", "fingerprint", "state"):
            if key not in reply:
                raise Fail(f"reset reply is missing {key!r}")
        self.epoch, self.tick = reply["epoch"], reply["tick"]
        parsed_state = self._check_observation(reply)
        if self.start_matches is not None:
            verdict = self.start_matches(
                parsed_state if parsed_state is not None else reply.get("state")
            )
            if verdict is not True and verdict not in (None, ""):
                problem = verdict if isinstance(verdict, str) else "does not match start_matches"
                raise Fail(f"reset state failed start_matches: {problem}")
        return reply

    def _check_observation(self, reply: dict[str, Any]) -> Any:
        space = self.observation_space
        if not isinstance(space, gym.spaces.Dict):
            return None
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
            return value
        return None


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
        from vidyagym.runtime.specs import InputOptions, ReleaseInputOptions

        input_cfg = getattr(built, "input_config", None) if installed is not None else None
        input_mode = input_cfg.mode if input_cfg is not None else "bridge"
        send_input = None
        release_input = None
        if installed is not None and input_cfg is not None and input_mode in ("host", "hybrid"):
            ops = built.operations
            cfg_dict = input_cfg.to_dict()
            send_input = lambda act, focus: ops.send_input(  # noqa: E731
                InputOptions(port=port, action=act, config=cfg_dict, focus=focus)
            )
            release_input = lambda: ops.release_input(  # noqa: E731
                ReleaseInputOptions(port=port)
            )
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
            reset_timeout_s=(manifest.reset_timeout_s if manifest else 60.0),
            step_timeout_s=(manifest.step_timeout_s if manifest else 30.0),
            step_hz=(
                float(manifest.timing["step_hz"])
                if manifest and manifest.timing.get("step_hz") is not None
                else None
            ),
            start_matches=(
                getattr(installed.task, "start_matches", None)
                if installed is not None
                else None
            ),
            input_mode=input_mode,
            send_input=send_input,
            release_input=release_input,
            active_controls=(
                tuple(getattr(built, "active_controls", ()) or ())
                if installed is not None
                else ()
            ),
            noop_action=(
                getattr(built, "noop_action", None) if installed is not None else None
            ),
        )
    finally:
        if installed is not None:
            installed.close()
