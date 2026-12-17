"""Exercise the qualification report with a fake game and monotonic clock."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from vidyagym.checks import format_report, report_json
from vidyagym.gym.qualification import runner, timing
from vidyagym.gym.timing import Timing
from vidyagym.schemas import CapabilitySet


class ProbeEnv:
    capabilities = CapabilitySet(timescale=True)
    timing_config = Timing(until="lockstep", ticks_per_step=2)
    adapter = None
    now = 0.0
    accelerated_steps = 4
    movement = 1
    change_input = False
    missing_data = False

    def __init__(self):
        self.unwrapped = self
        self.action_space = SimpleNamespace(seed=lambda seed: None, sample=self.action)
        self.buffer = np.zeros(2, dtype=np.int32)
        self.inputs = {}

    def action(self, *_):
        # Reuse one buffer. A mismatch on the second step disappears by the end.
        self.buffer[:] = [self.n, int(self.change_input and self.speed > 1 and self.n == 1)]
        return {"agent_0": {"move": self.buffer}}

    def reset(self, *, seed, options=None):
        self.speed = (options or {}).get("speed", 1)
        self.n = 0
        return self.observe()

    def observe(self):
        scale = self.movement if self.speed > 1 else 1
        obs = {"state": np.arange(1, 6) * self.n * scale, "time": 1e6 * self.speed * self.n}
        info = {"timing": {
            "send_control_duration": 0.06, "get_obs_duration": 0.03,
            "observe_rpc_duration": 0.025, "capture_duration": 0.005,
        }}
        if not self.missing_data or self.n < 4:
            info.update(tick=2 * self.n, sim_t=self.n * (0.1 if self.speed == 1 else 0.1125))
        if not self.missing_data:
            obs["pixels"] = np.full((2, 2, 3), self.n, dtype=np.uint8)
            info["native_timing_ms"] = {"simulation": 42, "render": 3}
        return obs, {"__common__": info}

    def step(self, action):
        move = action["agent_0"]["move"]
        self.inputs.setdefault(self.speed, []).append(move.tolist())
        move[:] = -1
        self.now += 0.2 / self.speed
        self.n += 1
        obs, info = self.observe()
        done = self.n == (4 if self.speed == 1 else self.accelerated_steps)
        return obs, 0, done, False, info

    def close(self):
        pass


@pytest.fixture
def game(monkeypatch):
    env = ProbeEnv()
    monkeypatch.setattr(runner, "make", lambda *a, **kw: env)
    monkeypatch.setattr(timing, "time", SimpleNamespace(monotonic=lambda: env.now))
    monkeypatch.setattr(timing, "PARITY_SPEED_LADDER", (2.0,))
    monkeypatch.setattr(timing, "_try_load_teacher", lambda *_: env.action)
    return env


def qualify():
    report = runner.Qualification("dummy/counter", only=["timescale"], validity=False).run()
    data = json.loads(json.dumps(report_json(report), allow_nan=False))
    measurements = data["measurements"]
    text = "\n".join(format_report(report))
    return data["ok"], measurements["parity_baseline"], measurements["parity_ladder"][0], text


@pytest.mark.parametrize("changed,steps,match", [(False, 4, True), (True, 4, False), (False, 3, False)])
def test_teacher_actions_are_compared_without_changing_verdict(game, changed, steps, match):
    game.change_input = changed
    game.accelerated_steps = steps
    ok, baseline, rung, text = qualify()
    assert ok and rung["status"] == "passed" and game.speed == 1
    assert baseline["input_source"] == rung["input_source"] == "teacher"
    assert rung["actions_match"] is match
    assert ("actions match 1x" if match else "workload mismatch") in text
    assert baseline["steps"] == 4 and rung["steps"] == steps
    assert "actions" not in rung and "endpoint" not in rung


@pytest.mark.parametrize("steps,source", [(4, "replay"), (5, "replay+sampled")])
def test_replay_and_partial_replay(game, monkeypatch, steps, source):
    monkeypatch.setattr(timing, "_try_load_teacher", lambda *_: None)
    game.accelerated_steps = steps
    ok, baseline, rung, text = qualify()
    assert ok and baseline["input_source"] == "sampled"
    assert game.inputs[1] == game.inputs[2][:4] == [[i, 0] for i in range(4)]
    assert rung["input_source"] == source and rung["actions_match"] is (steps == 4)
    assert f"inputs: {source}" in text


def test_requested_measured_and_relative_rates_and_overlapping_costs(game):
    ok, baseline, rung, text = qualify()
    assert ok and baseline["sim_per_wall"] == pytest.approx(0.5)
    assert rung["requested_speed"] == 2
    assert rung["wall_s"] == pytest.approx(0.4)
    assert rung["tick_delta"] == 8 and rung["sim_t_delta"] == pytest.approx(0.45)
    assert rung["sim_per_wall"] == pytest.approx(1.125)
    assert rung["baseline_gain"] == pytest.approx(2.25)
    assert rung["wall_speedup"] == 2
    assert "requested 2x (passed) | measured 1.125 game s/wall s | gain vs measured 1x 2.25x" in text
    assert "4 steps | Δtick 8 | Δsim 0.45 s | distinct frames 5/5" in text
    assert "p50/p99 ms (overlapping)" in text
    assert "decision 100.00/100.00, act 60.00/60.00, native_simulation 42.00/42.00" in text
    assert "observe_rpc 25.00/25.00" in text and "native_state" not in text


def test_missing_final_clocks_and_pixels_do_not_imply_zero_or_partial_rates(game):
    game.missing_data = True
    ok, baseline, rung, text = qualify()
    assert ok
    for row in (baseline, rung):
        assert row["tick_delta"] is row["sim_t_delta"] is None
        assert row["sim_per_wall"] is row["baseline_gain"] is None
        assert row["frames_observed"] == 0
    assert "measured n/a game s/wall s | gain vs measured 1x n/a" in text
    assert "distinct frames n/a" in text and "native_" not in text


def test_displacement_failure_has_bounded_non_clock_endpoint_differences(game):
    game.movement = 3
    game.change_input = True
    ok, _, rung, text = qualify()
    assert not ok and rung["status"] == "failed" and game.speed == 1
    assert "physics/state diverged" in text and "workload mismatch" in text
    gaps = rung["endpoint_differences"]
    assert [d["index"] for d in gaps] == [4, 3, 2]
    assert gaps[0] == {"index": 4, "baseline": 20, "value": 60, "abs_diff": 40}
    assert "largest endpoint differences vs 1x: [4] 20 → 60" in text


def test_unsupported_setting_keeps_baseline_without_inventing_measurements(game, monkeypatch):
    reset = game.reset

    def limited_reset(**kwargs):
        if (kwargs.get("options") or {}).get("speed") == 2:
            raise ValueError("unsupported setting")
        return reset(**kwargs)

    monkeypatch.setattr(game, "reset", limited_reset)
    ok, baseline, rung, text = qualify()
    assert not ok and game.speed == 1
    assert baseline["sim_per_wall"] == pytest.approx(0.5)
    assert rung["status"] == "unsupported_speed" and rung.get("actions_match") is None
    assert "requested 2x (unsupported_speed) | measured n/a: unsupported setting" in text
