"""Tests for VidyaGym's universal keyboard + mouse/camera action space and host input driver."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import yaml

import vidyagym
from vidyagym.gym.actions import DiscreteActions
from vidyagym.gym.input_space import (
    STANDARD_ACTION_SPACE,
    STANDARD_CONTROLS,
    STANDARD_KEYBOARD_KEYS,
    STANDARD_KEYS,
    STANDARD_MOUSE_BUTTONS,
    STANDARD_NOOP_ACTION,
    InputConfig,
    InputConfigError,
    is_standard_action_space,
    standard_action_space,
)
from vidyagym.gym.qualification.runner import Qualification
from vidyagym.package.manifest import load_manifest
from vidyagym.package.plugin import plugin_from_manifest
from vidyagym.runtime.bridge.adapter import BridgeAdapter
from vidyagym.runtime.host.local import LocalHost
from vidyagym.runtime.input import InputStateTracker, NullInputDriver, create_input_driver
from vidyagym.runtime.specs import BridgeSpec, InputOptions, ReleaseInputOptions
from vidyagym.schemas import AdapterConfig, TaskResult


def test_standard_action_space_and_discretization():
    assert set(STANDARD_KEYBOARD_KEYS) >= {"w", "a", "s", "d", "space", "shift", "ctrl", "e", "1", "up"}
    assert STANDARD_MOUSE_BUTTONS == ("mouse_left", "mouse_right", "mouse_middle")
    assert set(STANDARD_ACTION_SPACE.spaces) == set(STANDARD_CONTROLS)
    assert STANDARD_ACTION_SPACE.contains(STANDARD_NOOP_ACTION)
    assert is_standard_action_space(STANDARD_ACTION_SPACE)
    assert vidyagym.STANDARD_ACTION_SPACE is STANDARD_ACTION_SPACE

    # Discretized space preserves the exact same canonical keys and centers 0 in yaw/pitch bins
    class _StubEnv(gym.Env):
        observation_space = gym.spaces.Dict({"state": gym.spaces.Dict({"x": gym.spaces.Box(-1, 1, shape=())})})
        action_space = STANDARD_ACTION_SPACE
        noop_action = STANDARD_NOOP_ACTION

        def reset(self, *, seed=None, options=None):
            return {"state": {"x": np.float32(0.0)}}, {}

        def step(self, action):
            return {"state": {"x": np.float32(0.0)}}, 0.0, False, False, {}

    wrapped = DiscreteActions(_StubEnv())
    assert is_standard_action_space(wrapped.action_space)
    assert isinstance(wrapped.action_space["yaw"], gym.spaces.Discrete)
    assert isinstance(wrapped.action_space["pitch"], gym.spaces.Discrete)
    assert wrapped.action_space["yaw"].n == 11
    decoded_noop = wrapped.action(wrapped.noop_action)
    assert float(decoded_noop["yaw"]) == 0.0
    assert float(decoded_noop["pitch"]) == 0.0
    assert all(decoded_noop[k] == 0 for k in STANDARD_KEYS)


def test_input_config_validation():
    cfg = InputConfig.from_dict(
        {
            "mode": "host",
            "active_controls": ["w", "a", "s", "d", "mouse_left", "yaw", "pitch"],
            "mouse_counts_per_deg": 12.5,
            "invert_yaw": True,
        }
    )
    assert cfg.mode == "host"
    assert cfg.active_controls == ("w", "a", "s", "d", "mouse_left", "yaw", "pitch")
    assert cfg.mouse_counts_per_deg == 12.5
    assert cfg.invert_yaw is True

    with pytest.raises(InputConfigError):
        InputConfig.from_dict({"mode": "invalid"})
    with pytest.raises(InputConfigError):
        InputConfig.from_dict({"mouse_counts_per_deg": 0})
    with pytest.raises(InputConfigError):
        InputConfig.from_dict({"mode": "host", "active_controls": ["nonexistent_key"]})
    with pytest.raises(InputConfigError):
        InputConfig.from_dict({"unknown_field": 1})
    with pytest.raises(InputConfigError):
        standard_action_space(yaw_range=(10.0, -10.0))


def test_input_state_tracker_transitions_and_subpixel_mouse():
    tracker = InputStateTracker()
    cfg = InputConfig(mode="host", mouse_counts_per_deg=0.4)

    pressed, released = tracker.diff_keys({"w": 1, "mouse_left": 1})
    assert pressed == ["w", "mouse_left"]
    assert released == []

    # Holding same keys emits no duplicate presses; releasing w emits only w
    pressed, released = tracker.diff_keys({"w": 0, "mouse_left": 1, "space": 1})
    assert pressed == ["space"]
    assert released == ["w"]

    # Sub-pixel remainder accumulation: 1 deg * 0.4 = 0.4 -> 0, then 0.8 -> 1, then 0.2 -> 0
    assert tracker.compute_mouse_delta({"yaw": 1.0, "pitch": 0.0}, cfg) == (0, 0)
    assert tracker.compute_mouse_delta({"yaw": 1.0, "pitch": 0.0}, cfg) == (1, 0)
    assert tracker.compute_mouse_delta({"yaw": 1.0, "pitch": 0.0}, cfg) == (0, 0)

    # Inversion flips sign
    inv_cfg = InputConfig(mode="host", mouse_counts_per_deg=10.0, invert_yaw=True, invert_pitch=True)
    tracker2 = InputStateTracker()
    assert tracker2.compute_mouse_delta({"yaw": 2.0, "pitch": -1.5}, inv_cfg) == (-20, 15)

    # clear_held releases remaining held controls
    assert set(tracker.clear_held()) == {"mouse_left", "space"}
    assert tracker.clear_held() == []


def test_null_input_driver_via_factory(monkeypatch):
    monkeypatch.setenv("VIDYAGYM_INPUT_BACKEND", "null")
    driver = create_input_driver()
    assert isinstance(driver, NullInputDriver)
    cfg = InputConfig(mode="host", mouse_counts_per_deg=10.0)
    driver.apply({"w": 1, "yaw": 1.5, "pitch": -0.5}, pids=[123], config=cfg, focus=True)
    assert driver.focus_calls == 1
    assert driver.events[-1].pressed == ["w"]
    assert (driver.events[-1].dx, driver.events[-1].dy) == (15, -5)
    driver.release_all()
    assert driver.release_calls == 1
    assert driver.events[-1].released == ["w"]


def test_pynput_driver_presses_releases_and_moves_mouse():
    from types import SimpleNamespace
    from vidyagym.runtime.input import PynputInputDriver

    kb_log: list[tuple[str, Any]] = []
    mouse_log: list[tuple[str, Any]] = []

    class _FakeKb:
        def press(self, key):
            kb_log.append(("press", key))

        def release(self, key):
            kb_log.append(("release", key))

    class _FakeMouse:
        def press(self, btn):
            mouse_log.append(("press", btn))

        def release(self, btn):
            mouse_log.append(("release", btn))

        def move(self, dx, dy):
            mouse_log.append(("move", (dx, dy)))

    key_enum = SimpleNamespace(
        space="KEY_SPACE",
        shift_l="KEY_SHIFT",
        ctrl_l="KEY_CTRL",
        alt_l="KEY_ALT",
        tab="KEY_TAB",
        esc="KEY_ESC",
        enter="KEY_ENTER",
        up="KEY_UP",
        down="KEY_DOWN",
        left="KEY_LEFT",
        right="KEY_RIGHT",
    )
    btn_enum = SimpleNamespace(left="BTN_L", right="BTN_R", middle="BTN_M")
    driver = PynputInputDriver(
        keyboard=_FakeKb(), mouse=_FakeMouse(), key_enum=key_enum, button_enum=btn_enum
    )
    cfg = InputConfig(mode="host", mouse_counts_per_deg=10.0)
    driver.apply({"w": 1, "space": 1, "mouse_left": 1, "yaw": 2.0, "pitch": -1.0}, pids=[], config=cfg)
    assert kb_log == [("press", "w"), ("press", "KEY_SPACE")]
    assert mouse_log == [("press", "BTN_L"), ("move", (20, -10))]

    driver.release_all()
    assert ("release", "w") in kb_log and ("release", "KEY_SPACE") in kb_log
    assert ("release", "BTN_L") in mouse_log


def test_plugin_from_manifest_defaults_to_standard_input(tmp_path: Path):
    pkg_dir = tmp_path / "vidyagym-demo"
    pkg_dir.mkdir()
    manifest_path = pkg_dir / "vidyagym.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "id": "demo",
                "platform": "any",
                "port": 7791,
                "tasks": {"play": "Play the game."},
                "input": {
                    "active_controls": ["w", "mouse_left", "yaw", "pitch"],
                    "mouse_counts_per_deg": 20.0,
                },
            }
        ),
        encoding="utf-8",
    )
    obs_space = gym.spaces.Dict(
        {
            "pixels": gym.spaces.Box(0, 255, shape=(64, 64, 3), dtype=np.uint8),
            "state": gym.spaces.Dict({"x": gym.spaces.Box(-10, 10, shape=())}),
        }
    )

    class _Task:
        id = "play"
        max_steps = 10

        def reset_options(self, seed=None):
            return {}

        def begin(self, initial):
            pass

        def describe(self, state):
            return f"x={state['x']}"

        def evaluate(self, transition):
            return TaskResult()

    # Default plugin (no action_space): inherits STANDARD_ACTION_SPACE + host input mode
    std_plugin = plugin_from_manifest(
        manifest_path, observation_space=obs_space, tasks={"play": _Task}
    )
    std_adapter = std_plugin.create_adapter(AdapterConfig(game="demo", task="play"))
    assert is_standard_action_space(std_adapter.action_space)
    assert std_adapter.noop_action == STANDARD_NOOP_ACTION
    assert std_adapter.input_config.mode == "host"
    assert std_adapter.active_controls == ("w", "mouse_left", "yaw", "pitch")

    # Custom plugin (explicit action_space, no input: section): keeps custom space + bridge mode
    custom_manifest = pkg_dir / "custom.yaml"
    custom_manifest.write_text(
        yaml.safe_dump(
            {
                "id": "cards",
                "platform": "any",
                "port": 7792,
                "tasks": {"fight": "Card battle."},
            }
        ),
        encoding="utf-8",
    )
    custom_space = gym.spaces.Dict({"card": gym.spaces.Discrete(5)})
    custom_plugin = plugin_from_manifest(
        custom_manifest,
        observation_space=obs_space,
        action_space=custom_space,
        noop_action={"card": 0},
        tasks={"fight": _Task},
    )
    custom_adapter = custom_plugin.create_adapter(AdapterConfig(game="cards", task="fight"))
    assert custom_adapter.action_space is custom_space
    assert custom_adapter.input_config.mode == "bridge"


def test_bridge_adapter_routes_host_vs_bridge_input():
    sent_host: list[InputOptions] = []
    released_host: list[ReleaseInputOptions] = []
    sent_bridge: list[tuple[int, Any]] = []

    class _FakeOps:
        def launch(self, options):
            raise AssertionError("not called")

        def capture(self, options):
            raise AssertionError("not called")

        def send_input(self, options: InputOptions):
            sent_host.append(options)

        def release_input(self, options: ReleaseInputOptions):
            released_host.append(options)

    class _FakeClient:
        def reset(self, seed, options, timeout=None):
            return {"epoch": 1, "tick": 0, "fingerprint": "fp", "state": {"x": 0.0}}

        def act(self, seq, action, ticks=None, timeout=None):
            sent_bridge.append((seq, action))
            return {"seq": seq}

    class _FakeConn:
        connected = True
        game = None
        hello = {}
        capabilities = None

        def __init__(self):
            self.client = _FakeClient()

        def close(self):
            return {"terminal_state": "CLEAN"}

    obs_space = gym.spaces.Dict({"state": gym.spaces.Dict({"x": gym.spaces.Box(-10, 10, shape=())})})
    spec = BridgeSpec(id="demo", port=7793, ready_timeout_s=5, reset_timeout_s=5, step_timeout_s=5, frame=None)
    cfg = AdapterConfig(game="demo", task="t", options={"capture_pixels": False})

    adapter = BridgeAdapter(
        spec,
        _FakeOps(),
        observation_space=obs_space,
        action_space=STANDARD_ACTION_SPACE,
        config=cfg,
        noop_action=STANDARD_NOOP_ACTION,
        input_config=InputConfig(mode="host", active_controls=("w", "yaw")),
    )
    adapter._connection = _FakeConn()  # type: ignore[assignment]

    adapter.reset(seed=0)
    assert len(released_host) == 1  # cleared prior held keys on reset

    action = {**STANDARD_NOOP_ACTION, "w": 1, "yaw": 5.0}
    seq = adapter.act(action)
    assert seq == 0
    assert len(sent_host) == 1
    assert sent_host[0].focus is True
    assert sent_host[0].action["w"] == 1
    assert sent_host[0].action["yaw"] == pytest.approx(5.0)
    # In host mode, bridge receives empty action dict (seq-ack only)
    assert sent_bridge == [(0, {})]

    # Second act does not re-focus
    adapter.act(STANDARD_NOOP_ACTION)
    assert sent_host[1].focus is False

    adapter.close()
    assert len(released_host) == 2


def test_action_effect_respects_active_controls_for_standard_space():
    class _ToyStandardEnv(gym.Env):
        def __init__(self, active_controls: tuple[str, ...]):
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Dict(
                        {
                            "x": gym.spaces.Box(-100.0, 100.0, shape=(), dtype=np.float32),
                            "yaw": gym.spaces.Box(-180.0, 180.0, shape=(), dtype=np.float32),
                        }
                    )
                }
            )
            self.action_space = STANDARD_ACTION_SPACE
            self.noop_action = STANDARD_NOOP_ACTION
            self.active_controls = active_controls
            self._x = 0.0
            self._yaw = 0.0

        def reset(self, *, seed=None, options=None):
            self._x = 0.0
            self._yaw = 0.0
            return self._obs(), {}

        def _obs(self):
            return {"state": {"x": np.float32(self._x), "yaw": np.float32(self._yaw)}}

        def step(self, action):
            if action.get("w"):
                self._x += 1.0
            self._yaw += float(action.get("yaw", 0.0))
            return self._obs(), 0.0, False, False, {}

    def _make_qual(active: tuple[str, ...]) -> Qualification:
        q = object.__new__(Qualification)
        q.plugin = None
        q.factory = lambda *_a, **_kw: DiscreteActions(_ToyStandardEnv(active))  # type: ignore[method-assign]
        return q

    # Only w and yaw actually respond; all other 31 canonical keys do nothing
    q_ok = _make_qual(("w", "yaw"))
    res = q_ok.action_effect()
    assert res == {"w": True, "yaw": True}

    # Declaring an unwired key ("f") in active_controls still fails strictly
    q_bad = _make_qual(("w", "f"))
    with pytest.raises(AssertionError, match="dead control.*f"):
        q_bad.action_effect()

    # Omitting active_controls on standard space tests core controls and passes if any respond
    q_default = _make_qual(())
    res_default = q_default.action_effect()
    assert res_default["w"] is True and res_default["yaw"] is True


@pytest.mark.parametrize(
    ("mode", "failure"),
    [
        ("working", None),
        ("echo_only", "no native effect"),
        ("unreachable", "not moving"),
        ("automatic", "native effect also occurred with noop"),
        ("skip", "no valid start"),
    ],
)
def test_action_effect_requires_native_effect_in_context(mode, failure):
    from types import SimpleNamespace

    from vidyagym.checks import Skip

    class MovingEnv(gym.Env):
        agents = ("player",)
        action_space = gym.spaces.Dict({"player": STANDARD_ACTION_SPACE})
        noop_action = {"player": STANDARD_NOOP_ACTION}
        active_controls = ("w", "shift")

        def reset(self, *, seed=None, options=None):
            self.moving = False
            return {"player": {"state": {"speed": 0}}}, {}

        def step(self, action):
            keys = action["player"]
            moving = bool(keys["w"]) and mode != "unreachable"
            fast = self.moving and (mode == "automatic" or (mode == "working" and keys["shift"]))
            self.moving = moving
            state = {"speed": (2 if fast else 1) if moving else 0, "shift_down": keys["shift"]}
            return {"player": {"state": state}}, 0, False, False, {"action": action}

    def walking(env, obs, info):
        if mode == "skip":
            raise Skip("no valid start")
        noop = env.noop_action
        obs, _, _, _, _ = env.step({"player": {**noop["player"], "w": 1}})
        if not obs["player"]["state"]["speed"]:
            raise ValueError("not moving")
        return {"w": 1}

    q = object.__new__(Qualification)
    q.factory = lambda: DiscreteActions(MovingEnv())
    q.plugin = SimpleNamespace(control_probes={"shift": (walking, lambda s: s["speed"] > 1)})
    if failure:
        with pytest.raises(AssertionError, match=f"shift not demonstrated: {failure}"):
            q.action_effect()
    else:
        assert q.action_effect() == {"w": True, "shift": True}
        MovingEnv.active_controls = ("w", "shift", "f")
        with pytest.raises(AssertionError, match="dead control.*f"):
            q.action_effect()


def test_host_server_and_remote_host_input_roundtrip(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_INPUT_BACKEND", "null")
    pkg_dir = tmp_path / "vidyagym-shooter"
    pkg_dir.mkdir()
    (pkg_dir / "vidyagym.yaml").write_text(
        yaml.safe_dump(
            {
                "id": "shooter",
                "platform": "any",
                "port": 7795,
                "tasks": {"aim": "Aim at targets."},
                "input": {"mode": "host", "active_controls": ["w", "mouse_left", "yaw", "pitch"]},
            }
        ),
        encoding="utf-8",
    )
    assert load_manifest(pkg_dir).input["mode"] == "host"

    local = LocalHost(tmp_path)
    reply = local.send_input(
        "shooter",
        port=7795,
        action={"w": 1, "mouse_left": 1, "yaw": 3.0, "pitch": -1.0},
        focus=True,
    )
    assert reply == {"ok": True}
    rel = local.release_input("shooter", port=7795)
    assert rel == {"ok": True}


def test_dynamic_and_static_action_mask_filters_sample_action_and_host_input():
    from vidyagym.gym.env import VidyaEnv
    from vidyagym.schemas import Observed, ResetResult

    overrides: list[tuple[str, ...] | None] = []

    class _FakeAdapter:
        observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {"in_menu": gym.spaces.Discrete(2)}
                )
            }
        )
        action_space = STANDARD_ACTION_SPACE
        noop_action = STANDARD_NOOP_ACTION
        active_controls = ("w", "mouse_left", "yaw")

        def __init__(self):
            self._step = 0
            self._seq = -1

        def set_active_controls_override(self, controls):
            overrides.append(controls)

        def reset(self, seed=None, options=None):
            self._step = 0
            self._seq = -1
            return ResetResult(
                observation={"state": {"in_menu": 0}},
                epoch=1,
                tick=0,
                fingerprint="fp",
            )

        def act(self, action, *, ticks=None):
            self._seq += 1
            return self._seq

        def observe(self, *, ready_after=None, pixels=True):
            self._step += 1
            # Switch into menu mode on step 1
            in_menu = 1 if self._step >= 1 else 0
            return Observed(
                observation={"state": {"in_menu": in_menu}},
                events=(),
                epoch=1,
                t=float(self._step) * 0.1,
                action_seq=self._seq,
                tick=self._step,
            )

        def close(self):
            pass

    class _DynamicTask:
        id = "dyn"
        max_steps = 10

        def reset_options(self, seed=None):
            return {}

        def begin(self, initial):
            pass

        def describe(self, state):
            return f"menu={state['in_menu']}"

        def action_mask(self, obs):
            if int(obs["state"]["in_menu"]) == 1:
                return ["1", "2"]  # menu mode: only keys 1 and 2 active; no w/yaw/esc!
            return ["w", "mouse_left", "yaw"]

        def evaluate(self, transition):
            return TaskResult()

    raw_env = VidyaEnv(
        _FakeAdapter(),
        _DynamicTask(),
        AdapterConfig(game="demo", task="dyn", timing={"until": "lockstep"}),
    )
    env = DiscreteActions(raw_env)
    try:
        obs, info = env.reset(seed=0)
        mask = info["action_mask"]
        # Discretized yaw has 11 allowed bins, pitch is locked to center 0 bin (index 5)
        assert mask["yaw"].shape == (11,) and int(mask["yaw"].sum()) == 11
        assert mask["pitch"].shape == (11,) and int(mask["pitch"].sum()) == 1
        assert mask["pitch"][5] == 1
        assert list(mask["w"]) == [1, 1]
        assert list(mask["esc"]) == [1, 0]
        assert list(mask["tab"]) == [1, 0]
        assert set(overrides[-1] or ()) == {"w", "mouse_left", "yaw"}

        # Sampling 50 times in gameplay mode NEVER triggers esc, tab, pitch != 5, or 1/2
        env.action_space.seed(42)
        for _ in range(50):
            act = env.sample_action()
            assert act["esc"] == 0
            assert act["tab"] == 0
            assert act["1"] == 0
            assert int(act["pitch"]) == 5

        # After step -> in_menu=1, dynamic mask switches cleanly to ["1", "2"]
        _, _, _, _, info1 = env.step(env.noop_action)
        mask1 = info1["action_mask"]
        assert list(mask1["1"]) == [1, 1]
        assert list(mask1["w"]) == [1, 0]
        assert int(mask1["yaw"].sum()) == 1 and mask1["yaw"][5] == 1
        assert set(overrides[-1] or ()) == {"1", "2"}
        for _ in range(50):
            act = env.sample_action()
            assert act["w"] == 0 and act["esc"] == 0 and int(act["yaw"]) == 5
    finally:
        env.close()


def test_host_input_driver_blocks_inactive_controls_and_releases_when_deactivated():
    from types import SimpleNamespace
    from vidyagym.runtime.input import PynputInputDriver

    kb_log: list[tuple[str, Any]] = []
    mouse_log: list[tuple[str, Any]] = []

    class _FakeKb:
        def press(self, key):
            kb_log.append(("press", key))

        def release(self, key):
            kb_log.append(("release", key))

    class _FakeMouse:
        def press(self, btn):
            mouse_log.append(("press", btn))

        def release(self, btn):
            mouse_log.append(("release", btn))

        def move(self, dx, dy):
            mouse_log.append(("move", (dx, dy)))

    key_enum = SimpleNamespace(
        space="SPACE", shift_l="SHIFT", ctrl_l="CTRL", alt_l="ALT",
        tab="TAB", esc="ESC", enter="ENTER", up="UP", down="DOWN", left="LEFT", right="RIGHT",
    )
    btn_enum = SimpleNamespace(left="L", right="R", middle="M")
    driver = PynputInputDriver(
        keyboard=_FakeKb(), mouse=_FakeMouse(), key_enum=key_enum, button_enum=btn_enum
    )

    cfg_play = InputConfig(mode="host", active_controls=("w", "yaw"), mouse_counts_per_deg=10.0)
    # Even if an unmasked policy asks for esc=1, tab=1, pitch=5.0, only w + yaw get through!
    driver.apply(
        {"w": 1, "esc": 1, "tab": 1, "mouse_left": 1, "yaw": 2.0, "pitch": 5.0},
        pids=[],
        config=cfg_play,
    )
    assert kb_log == [("press", "w")]
    assert mouse_log == [("move", (20, 0))]

    # When dynamic mask switches away from "w", held "w" is automatically released!
    cfg_menu = InputConfig(mode="host", active_controls=("1",), mouse_counts_per_deg=10.0)
    driver.apply({"w": 1, "1": 1, "yaw": 5.0}, pids=[], config=cfg_menu)
    assert ("release", "w") in kb_log and ("press", "1") in kb_log
    assert mouse_log == [("move", (20, 0))]  # yaw blocked in menu mode


def test_speed_scales_period_and_is_injected_into_reset(monkeypatch):
    from vidyagym.gym.timing import Timing, TimingError

    assert Timing(step_hz=4, speed=1.0).period == 0.25
    assert Timing(step_hz=4, speed=4.0).period == 0.0625
    assert Timing(step_hz=4, speed=4.0, until="ready").period == 0.25
    try:
        Timing(step_hz=4, speed=0)
        raise AssertionError("speed=0 must be rejected")
    except TimingError:
        pass

    from vidyagym.runtime.bridge.adapter import BridgeAdapter
    from vidyagym.runtime.bridge.client import BridgeError
    from vidyagym.schemas import CapabilitySet

    adapter = BridgeAdapter.__new__(BridgeAdapter)
    adapter.spec = type("S", (), {"adapter_id": "demo", "reset_timeout_s": 30.0})()
    adapter.input_config = type("C", (), {"focus_on_reset": False})()
    adapter.capabilities = CapabilitySet(timescale=False)
    adapter._started = lambda reply: reply
    adapter._client = lambda: type(
        "K", (), {"reset": lambda self, seed, options, timeout=None: {"options": options}}
    )()
    adapter._release_host_input = lambda: None
    adapter._ensure_connected = lambda: None

    assert adapter.reset(seed=0, options={"speed": 1.0})["options"] == {"speed": 1.0}
    try:
        adapter.reset(seed=0, options={"speed": 4.0})
        raise AssertionError("speedup without timescale must fail")
    except BridgeError:
        pass
    adapter.capabilities = CapabilitySet(timescale=True)
    assert adapter.reset(seed=0, options={"speed": 4.0})["options"] == {"speed": 4.0}


def test_cursor_mode_absolute_cursor_and_scroll(monkeypatch):
    from types import SimpleNamespace
    from vidyagym.gym.env import TEXT_SPACE, UnboundedText
    from vidyagym.runtime.input import PynputInputDriver

    # 1. UnboundedText accepts arbitrarily long full-UTF-8 strings
    assert isinstance(TEXT_SPACE, UnboundedText)
    long_utf8 = "FM27 Squad: " + ("Ødegaard • Saka • Gabriel — " * 400)
    assert len(long_utf8) > 10_000
    assert TEXT_SPACE.contains(long_utf8)
    assert not TEXT_SPACE.contains("")
    assert isinstance(TEXT_SPACE.sample(), str) and len(TEXT_SPACE.sample()) >= 1

    # 2. PynputInputDriver in cursor_mode moves absolute cursor before click and scrolls
    mouse_log: list[tuple[str, Any]] = []

    class _FakeKb:
        def press(self, key): ...
        def release(self, key): ...

    class _FakeMouse:
        @property
        def position(self):
            return (0, 0)

        @position.setter
        def position(self, val):
            mouse_log.append(("pos", val))

        def press(self, btn):
            mouse_log.append(("press", btn))

        def release(self, btn):
            mouse_log.append(("release", btn))

        def move(self, dx, dy):
            mouse_log.append(("move", (dx, dy)))

        def scroll(self, dx, dy):
            mouse_log.append(("scroll", (dx, dy)))

    key_enum = SimpleNamespace(
        space="SPACE", shift_l="SHIFT", ctrl_l="CTRL", alt_l="ALT",
        tab="TAB", esc="ESC", enter="ENTER", up="UP", down="DOWN", left="LEFT", right="RIGHT",
    )
    btn_enum = SimpleNamespace(left="BTN_L", right="BTN_R", middle="BTN_M")
    driver = PynputInputDriver(
        keyboard=_FakeKb(), mouse=_FakeMouse(), key_enum=key_enum, button_enum=btn_enum
    )
    monkeypatch.setattr(driver, "_window_rect", lambda pids: (100, 200, 1280, 720))

    cfg = InputConfig(
        mode="host",
        cursor_mode=True,
        active_controls=("cursor_mode", "cursor_x", "cursor_y", "mouse_left", "scroll"),
    )
    driver.apply(
        {"cursor_mode": 1, "cursor_x": 0.5, "cursor_y": 0.25, "mouse_left": 1, "scroll": -3.0, "yaw": 10.0},
        pids=[999],
        config=cfg,
    )
    # Absolute position set FIRST (100 + 0.5*1280 = 740, 200 + 0.25*720 = 380), then click, then scroll; NO relative move
    assert mouse_log == [
        ("pos", (740, 380)),
        ("press", "BTN_L"),
        ("scroll", (0, -3)),
    ]



