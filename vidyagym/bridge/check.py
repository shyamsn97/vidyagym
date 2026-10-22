"""`vidyagym bridge check`: fast protocol conformance against a running bridge."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym

from vidyagym.bridge.client import BRIDGE_PROTOCOL_VERSION, BridgeClient, BridgeError
from vidyagym.bridge.codec import from_wire, to_wire
from vidyagym.schemas import (
    CapabilitySet,
    QualificationCheck,
    QualificationReport,
    QualificationStatus,
)


def check_bridge(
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
) -> QualificationReport:
    """Run handshake, reset, and step checks; never launches anything.

    `wait` seconds are spent retrying the connection, for a game that is still starting.
    """

    checks: list[QualificationCheck] = []
    client = BridgeClient(host, port, timeout=30)
    if (
        isinstance(observation_space, gym.spaces.Dict)
        and "pixels" in observation_space.spaces
    ):
        height, width, _ = observation_space["pixels"].shape
        reset_options = {"frame": [height, width], **(reset_options or {})}
    state: dict[str, Any] = {}

    def record(check_name: str, fn: Callable[[], str | None]) -> bool:
        try:
            detail = fn()
        except Exception as exc:
            checks.append(
                QualificationCheck(
                    name=check_name,
                    status=QualificationStatus.FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            return False
        checks.append(
            QualificationCheck(
                name=check_name, status=QualificationStatus.PASSED, detail=detail
            )
        )
        return True

    def connect() -> str:
        if wait > 0:
            try:
                client.connect(wait)
            except BridgeError as exc:
                raise ConnectionError(
                    f"nothing listened on {host}:{port} within {wait}s"
                ) from exc
        elif not client.try_connect(timeout=3):
            raise ConnectionError(f"nothing is listening on {host}:{port}")
        return f"{host}:{port}"

    def hello() -> str:
        reply, _ = client.request({"cmd": "hello", "protocol": BRIDGE_PROTOCOL_VERSION})
        if reply.get("protocol") != BRIDGE_PROTOCOL_VERSION:
            raise AssertionError(
                f"protocol {reply.get('protocol')!r} != {BRIDGE_PROTOCOL_VERSION}"
            )
        for key in ("game", "game_version", "bridge_version", "capabilities"):
            if key not in reply:
                raise AssertionError(f"hello reply is missing {key!r}")
        state["capabilities"] = CapabilitySet.model_validate(reply["capabilities"])
        return f"{reply['game']} {reply['game_version']}"

    def reset(label: str) -> Callable[[], str]:
        def run() -> str:
            reply, pixels = client.request(
                {"cmd": "reset", "seed": seed, "options": to_wire(reset_options or {})}
            )
            for key in ("epoch", "tick", "fingerprint", "state"):
                if key not in reply:
                    raise AssertionError(f"reset reply is missing {key!r}")
            if label == "first":
                state["fingerprint"] = reply["fingerprint"]
            else:
                if reply["fingerprint"] != state["fingerprint"]:
                    raise AssertionError(
                        f"same-seed reset fingerprints differ: {state['fingerprint']} != "
                        f"{reply['fingerprint']}"
                    )
                if reply["epoch"] == state["epoch"]:
                    raise AssertionError("epoch did not change across resets")
            state["epoch"] = reply["epoch"]
            state["tick"] = reply["tick"]
            _check_observation(reply, pixels)
            return f"fingerprint {str(reply['fingerprint'])[:12]}"

        return run

    def _check_observation(reply: dict[str, Any], pixels: Any) -> None:
        if observation_space is None or not isinstance(
            observation_space, gym.spaces.Dict
        ):
            return
        if "pixels" in observation_space.spaces:
            if pixels is None:
                raise AssertionError("observation_space has pixels but none were sent")
            if pixels not in observation_space["pixels"]:
                raise AssertionError(
                    f"pixels shape {pixels.shape}/{pixels.dtype} do not match "
                    f"{observation_space['pixels']}"
                )
        if "state" in observation_space.spaces:
            value = from_wire(reply.get("state"), observation_space["state"])
            if value not in observation_space["state"]:
                raise AssertionError(
                    f"state {reply.get('state')!r} is outside the state space"
                )

    def stepping() -> str:
        if action is None and action_space is None:
            raise AssertionError("pass an adapter id or --action so steps can be sent")
        if action_space is not None:
            action_space.seed(seed)
        tick = state["tick"]
        last_event = -1
        sent = 0
        for seq in range(steps):
            value = action if action is not None else to_wire(action_space.sample())
            reply, pixels = client.request(
                {"cmd": "step", "seq": seq, "action": value, "ticks": 1}
            )
            if reply.get("seq") != seq:
                raise AssertionError(
                    f"step {seq} was answered with seq {reply.get('seq')!r}"
                )
            if reply.get("epoch") != state["epoch"]:
                raise AssertionError(
                    f"step epoch {reply.get('epoch')} != {state['epoch']}"
                )
            start, end = reply.get("start_tick"), reply.get("end_tick")
            if start != tick:
                raise AssertionError(
                    f"step {seq} starts at tick {start}, expected {tick}"
                )
            if end is None or end <= start:
                raise AssertionError(
                    f"step {seq} end_tick {end} must exceed start {start}"
                )
            if state["capabilities"].exact_action_ticks and end - start != 1:
                raise AssertionError(
                    f"exact_action_ticks claimed but advanced {end - start}"
                )
            for event in reply.get("events", []):
                if event["seq"] <= last_event:
                    raise AssertionError(f"event seq {event['seq']} after {last_event}")
                if event.get("tick") is not None and not start < event["tick"] <= end:
                    raise AssertionError(
                        f"event at tick {event['tick']} outside ({start}, {end}]"
                    )
                last_event = event["seq"]
            _check_observation(reply, pixels)
            tick = end
            sent += 1
        return f"{sent} steps, tick {state['tick']} -> {tick}"

    if record("connect", connect) and record("hello", hello):
        if record("reset", reset("first")):
            record("step_protocol", stepping)
            record("reset_fingerprint", reset("again"))
        try:
            client.request(
                {"cmd": "reset", "seed": seed, "options": to_wire(reset_options or {})}
            )
        except Exception:
            pass
    client.close()
    return QualificationReport(
        adapter_id=name or f"{host}:{port}",
        capabilities=state.get("capabilities"),
        checks=tuple(checks),
    )
