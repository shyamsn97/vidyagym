"""Real-time stepping: the elastic clock, timing measurements and limits, frame rate and age,
the latency probe and padding, `Timing` precedence, `fps_cap`, and calibration."""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

import vidyagym
from tests.test_bridge import COURSE, Cross, make_env, write_package
from vidyagym.checks import Fail
from vidyagym.gym.clock import ElasticClock, now
from vidyagym.gym.env import VidyaEnv, with_frame
from vidyagym.gym.meter import Meter
from vidyagym.gym.probe import probe_latency
from vidyagym.gym.qualification.runner import Qualification
from vidyagym.gym.qualification.timing import TimingChecks
from vidyagym.gym.timing import (
    Limits,
    Timing,
    TimingError,
    resolve_timing,
    write_game_timing,
)
from vidyagym.package import load_manifest
from vidyagym.package.plugin import BoundGameOperations
from vidyagym.runtime.bridge import BridgeAdapter
from vidyagym.runtime.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
from vidyagym.runtime.launch.game import Game, LaunchError
from vidyagym.schemas import AdapterConfig

NOOP = {"move": 0, "jump": 0}


def run(env, steps, action=1, think=0.0):
    env.reset(seed=0)
    infos = []
    for _ in range(steps):
        if think:
            time.sleep(think)
        *_, terminated, truncated, info = env.step({"agent_0": action})
        infos.append(info)
        if terminated["__all__"] or truncated["__all__"]:
            env.reset(seed=0)
    return infos


def test_periods_hold_their_length():
    env = vidyagym.make("dummy/counter", timing={"step_hz": 50})
    try:
        infos = run(env, 15, action=0)
    finally:
        env.close()
    periods = [i["timing"]["time_step_duration"] for i in infos]
    periods = [p for p in periods if p is not None]
    assert np.mean(periods) == pytest.approx(0.02, rel=0.05)
    assert max(periods) < 0.035
    assert not any(i["timing"]["late"] for i in infos)


def test_short_overrun_is_paid_back_and_long_one_is_late():
    clock = ElasticClock(0.02, max_overrun=1.0)
    clock.begin()
    first_end = clock.t_end
    time.sleep(0.03)
    assert not clock.begin()
    assert clock.t_start == pytest.approx(first_end)
    time.sleep(0.06)
    assert clock.begin()
    assert clock.t_start == pytest.approx(now(), abs=0.002)
    clock.wait()
    time.sleep(0.06)
    assert not clock.begin()


def test_agent_that_thinks_too_long_makes_steps_late():
    env = vidyagym.make("dummy/counter", timing={"step_hz": 50})
    try:
        env.reset(seed=0)
        env.step({"agent_0": 0})
        time.sleep(0.07)
        *_, info = env.step({"agent_0": 0})
        assert info["timing"]["inference_duration"] > 0.06
        *_, info = env.step({"agent_0": 0})
        assert info["timing"]["late"]
        assert "inference" not in info["timing"].get("violations", [])
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["flag", "warn", "raise"])
def test_on_violation(mode):
    timing = {"step_hz": 50, "on_violation": mode, "limits": {"max_late_fraction": 0}}
    env = vidyagym.make("dummy/counter", fault="slow_observe", timing=timing)
    try:
        env.reset(seed=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            infos = []
            for _ in range(4):
                *_, truncated, info = env.step({"agent_0": 0})
                infos.append(info)
                if truncated["__all__"]:
                    break
        broken = [i for i in infos if not i["timing"]["ok"]]
        assert broken and "late" in broken[0]["timing"]["violations"]
        if mode == "raise":
            assert infos[-1]["truncation_reason"] == "timing"
        else:
            assert len(infos) == 4 and "truncation_reason" not in infos[-1]
        assert (len(caught) == 1) == (mode == "warn")
    finally:
        env.close()


def test_benchmarks_summary_and_trace():
    env = vidyagym.make("dummy/counter", timing={"benchmark": "trace"})
    try:
        run(env, 5, action=0)
        report = env.unwrapped.timing()
    finally:
        env.close()
    assert len(report["trace"]) == 5
    average, deviation = report["summary"]["time_step_duration"]
    assert 0.009 < average < 0.05 and deviation >= 0


def test_action_buffer_and_frame_stack():
    env = vidyagym.make("dummy/counter", timing={"action_buffer": 3, "frame_stack": 2})
    try:
        assert not hasattr(env.unwrapped, "_actions")
        assert not hasattr(env.unwrapped, "_frames")
        assert not hasattr(env.unwrapped, "obs_mode")
        observation, _ = env.reset(seed=0)
        assert observation["actions"] == (0, 0, 0)
        assert observation["pixels"].shape == (2, 8, 8, 3)
        env.step(1)
        observation, *_ = env.step(2)
        assert observation["actions"] == (0, 1, 2)
        assert observation in env.observation_space
    finally:
        env.close()


def test_timing_validation():
    with pytest.raises(TimingError, match="unknown"):
        Timing().replace({"stepz": 3})
    with pytest.raises(TimingError):
        Timing(step_hz=0)
    with pytest.raises(TimingError):
        Timing(until="ready", latency_ms=50)
    assert Timing(step_hz=20).min_fps() == 60
    assert Timing(until="ready").max_inference() is None
    assert Timing().replace({"limits": {"window": 10}}).limits == Limits(window=10)


@pytest.mark.parametrize("until", ["lockstep", "ready", "period"])
@pytest.mark.parametrize("explicit", [None, 20])
def test_live_and_qualification_fps_limits_agree(until, explicit):
    timing = Timing(until=until, step_hz=5, limits=Limits(min_fps=explicit))
    step = Meter(timing).record({"frame_interval": 0.2, "distinct_frames": 1})
    checks = TimingChecks(factory=lambda: None)
    checks.timing = timing
    checks.runs = {"noop": ([step], [])}
    if until == "period" or explicit is not None:
        assert step["violations"] == ["fps"]
        with pytest.raises(Fail, match="under min_fps"):
            checks.frame_rate()
    else:
        assert step["ok"]
        assert checks.frame_rate() == {"fps": 5}


def test_lockstep_qualification_rejects_missing_capability():
    checks = TimingChecks(factory=lambda: None)
    checks.timing = Timing(until="lockstep")
    checks.runs = {}
    with pytest.raises(Fail, match="capabilities.lockstep"):
        checks.lockstep()


def test_targeted_timescale_reuses_reset_capabilities(monkeypatch):
    qualification = Qualification("dummy", task="counter", only=["timescale"], validity=False)

    def probe():
        assert qualification.timing_checks.capabilities is qualification.capabilities
        assert qualification.timing_checks.timing.until == "period"
        assert "runs" not in vars(qualification.timing_checks)
        return "inspected reset"

    monkeypatch.setattr(qualification.timing_checks, "timescale", probe)
    report = qualification.run()
    assert report.passed and any(c.detail == "inspected reset" for c in report.checks), report


def test_timing_precedence(tmp_path):
    host = {"games": {"g": {"step_hz": 7}}, "profiles": {"mine": {"step_hz": 3}}}
    assert resolve_timing("other", None, None, host=host).sources == ("defaults",)
    resolved = resolve_timing("g", {"step_hz": 30, "until": "ready"}, None, host=host)
    assert resolved.timing.step_hz == 7 and resolved.timing.until == "ready"
    assert resolved.sources == ("defaults", "manifest", "host:g")
    assert resolve_timing("g", None, "slow-host", host=host).timing.step_hz == 5
    assert resolve_timing("g", None, "mine", host=host).timing.step_hz == 3
    assert resolve_timing("g", None, {"capture_at": 0.5}, host=host).timing.step_hz == 7
    exact = resolve_timing("g", {"step_hz": 30}, Timing(step_hz=2), host=host)
    assert exact.timing.step_hz == 2 and exact.sources == ("make",)
    path = write_game_timing("g", {"step_hz": 12}, tmp_path / "timing.yaml")
    assert "step_hz: 12" in path.read_text()


@pytest.mark.slow
@pytest.mark.parametrize("fps", [30, 60])
def test_frame_rate_and_age_are_measured(tmp_path, fps):
    with FakeBridgeServer(fps=fps) as server:
        env = make_env(load_manifest(write_package(tmp_path, port=server.port)), attach=True)
        try:
            infos = run(env, 10, action=NOOP)
        finally:
            env.close()
    intervals = [i["timing"]["frame_interval"] for i in infos]
    assert 1 / np.mean(intervals) == pytest.approx(fps, rel=0.1)
    ages = [i["timing"]["frame_age"] for i in infos]
    assert max(ages) < 1.5 / fps + 0.01
    assert ("fps" in infos[-1]["timing"].get("violations", [])) == (fps < 45)


def bridge_adapter(manifest, **kwargs):
    config = AdapterConfig(game=manifest.id, task="cross", options={"attach": True})
    return BridgeAdapter(
        manifest.bridge_spec(),
        BoundGameOperations(manifest),
        observation_space=with_frame(OBSERVATION_SPACE, manifest.frame),
        action_space=ACTION_SPACE,
        config=config,
        noop_action=NOOP,
        probe_action={"move": 0, "jump": 1},
        probe_settle=0.25,
        **kwargs,
    )


@pytest.mark.slow
def test_probe_measures_injected_render_lag(tmp_path):
    measured = {}
    for lag in (0.0, 0.1):
        with FakeBridgeServer(render_lag=lag) as server:
            manifest = load_manifest(write_package(tmp_path / str(lag), port=server.port))
            adapter = bridge_adapter(manifest)
            try:
                adapter.reset(0, COURSE)
                measured[lag] = np.median([probe_latency(adapter) for _ in range(3)])
            finally:
                adapter.close()
    assert measured[0.0] < 0.04
    assert measured[0.1] - measured[0.0] == pytest.approx(0.1, abs=0.04)


@pytest.mark.slow
def test_latency_padding_equalizes_games_with_different_frame_rates(tmp_path):
    ages = {}
    for fps in (25, 60):
        with FakeBridgeServer(fps=fps) as server:
            manifest = load_manifest(
                write_package(tmp_path / str(fps), port=server.port, timing="{step_hz: 8}")
            )
            config = AdapterConfig(
                game=manifest.id,
                task="cross",
                options={"attach": True},
                timing={"step_hz": 8, "latency_ms": 60, "limits": {"min_fps": 10}},
            )
            env = VidyaEnv(bridge_adapter(manifest), Cross(), config)
            try:
                infos = run(env, 10, action=NOOP)
            finally:
                env.close()
        ages[fps] = np.median([i["timing"]["obs_age"] for i in infos[3:]])
    assert ages[25] == pytest.approx(0.06, abs=0.02)
    assert ages[60] == pytest.approx(0.06, abs=0.02)


def test_fps_cap_needs_a_mechanism(tmp_path):
    with pytest.raises(TimingError, match="fps_cap"):
        vidyagym.make("dummy/counter", timing={"fps_cap": 30})
    manifest = load_manifest(write_package(tmp_path / "plain"))
    with pytest.raises(LaunchError, match="fps_cap_args"):
        Game(manifest, fps_cap=30)
    capped = load_manifest(
        write_package(tmp_path / "capped", extra='fps_cap_args: ["--fps={fps}"]\n')
    )
    assert Game(capped, fps_cap=30).command(7777)[-1] == "--fps=30"


def test_lockstep_timing_steps_without_waiting():
    import time

    env = vidyagym.make(
        "dummy/counter",
        timing={"until": "lockstep", "ticks_per_step": 1},
        record=False,
    )
    try:
        t0 = time.perf_counter()
        env.reset(seed=0)
        for _ in range(3):
            _, _, terminated, truncated, info = env.step({"agent_0": 1})
            if terminated["__all__"] or truncated["__all__"]:
                break
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5
        assert info["tick"] is not None
    finally:
        env.close()


def test_text_obs_mode_skips_window_capture(tmp_path):
    from vidyagym.runtime.bridge.adapter import BridgeAdapter
    from vidyagym.runtime.bridge.fake import ACTION_SPACE, OBSERVATION_SPACE, FakeBridgeServer
    from vidyagym.runtime.specs import BridgeSpec
    from vidyagym.schemas import AdapterConfig

    captured = []

    class FakeOps:
        def capture(self, options):
            captured.append(options)
            raise AssertionError("capture should not be called when capture_pixels=False")

    with FakeBridgeServer() as server:
        adapter = BridgeAdapter(
            BridgeSpec(
                id="fakejump",
                port=server.port,
                ready_timeout_s=5.0,
                reset_timeout_s=5.0,
                step_timeout_s=5.0,
                frame=None,
            ),
            FakeOps(),
            observation_space=OBSERVATION_SPACE,
            action_space=ACTION_SPACE,
            config=AdapterConfig(
                game="fakejump",
                task="cross",
                options={"attach": True, "capture_pixels": False},
            ),
        )
        try:
            assert "pixels" not in adapter.observation_space.spaces
            res = adapter.reset(seed=0, options={"course": {"length": 10, "gaps": []}})
            assert "pixels" not in res.observation and "state" in res.observation
            adapter.act({"move": 1, "jump": 0})
            obs = adapter.observe()
            assert "pixels" not in obs.observation
            assert captured == []
        finally:
            adapter.close()
