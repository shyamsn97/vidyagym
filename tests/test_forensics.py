"""Unit tests for forensics, seeded speedup/parity sweep, and timescale qualification."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from vidyagym.checks import Fail
from vidyagym.gym.qualification.forensics import _compute_forensics, run_speedup_sweep
from vidyagym.gym.qualification.timing import TimingChecks


class _ScoredGame:
    agents = ("a",)
    noop_action = None
    task = SimpleNamespace(max_steps=395)
    adapter = SimpleNamespace()

    def __init__(self):
        from vidyagym.schemas import CapabilitySet

        self.unwrapped = self
        self.capabilities = CapabilitySet()
        self.action_space = gym.spaces.Dict({a: gym.spaces.Discrete(2) for a in self.agents})
        self.seeds = []

    def reset(self, *, seed):
        self.seeds.append(seed)
        self.index = 0
        return self.obs(), {"seed": seed}

    def obs(self):
        return {
            a: {"pixels": np.full((16, 32, 3), (self.index + i * 100) % 256, np.uint8)}
            for i, a in enumerate(self.agents)
        }

    def sample_action(self):
        return {a: 0 for a in self.agents}

    def step(self, action):
        assert action in self.action_space
        self.index += 1
        win = self.seeds[-1] > 1500 and action["a"] == 1
        done = self.index == (395 if win else 3)
        reward = {a: float(win and done) * (i + 1) for i, a in enumerate(self.agents)}
        return self.obs(), reward, {"__all__": done}, {"__all__": False}, {
            "success": {"a": win and done}, "events": [{"kind": "finish"}] if done else [],
        }

    def close(self):
        pass


def _score(monkeypatch, out, *, required=False, teacher=True, game=None):
    from vidyagym.gym.qualification import runner, validity

    class Teacher:
        def __init__(self):
            self.resets = []

        def reset(self, info):
            self.resets.append(info["seed"])

        def __call__(self, obs, info, core):
            return 1 if len(core.agents) == 1 else {a: 1 for a in core.agents}

    env = game or _ScoredGame()
    player = Teacher()
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(runner.api, "resolve_target", lambda *_: ("demo", "stage", None))
    monkeypatch.setattr(runner, "make", lambda *a, **kw: env)
    monkeypatch.setattr(validity, "_try_load_package_teacher", lambda env: (player if teacher else None, None))
    report = runner.Qualification(
        "demo/stage", options={"objective": "activation"}, forensics_out=out,
        require_media=required, only=["random_signal", "agent_runs"] if teacher else ["agent_runs"],
        validity=validity.ValidityConfig(episodes=3, require_solvable=teacher),
    ).run()
    if teacher:
        assert player.resets == [1500, 1501, 1502]
    return report, env.seeds


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs video tools")
def test_verify_records_late_win_without_an_extra_reset(tmp_path, monkeypatch):
    from vidyagym.package.freshness import _media_matches

    baseline, seeds = _score(monkeypatch, None)
    report, captured = _score(monkeypatch, tmp_path, required=True)
    assert baseline.passed and report.passed, report.checks
    assert captured == seeds == [0, 1000, 1001, 1002, 1500, 1501, 1502]
    assert report.teacher_attempts == baseline.teacher_attempts
    assert [a["success"] for a in report.teacher_attempts] == [False, True, True]
    recording = report.recording
    assert recording["attempt"] == 2 and recording["step_range"] == [0, 395]
    stats = json.loads((tmp_path / recording["paths"]["forensics_path"]).read_text())
    assert stats["profile"] == report.profile == {"objective": "activation"}
    assert stats["seed"] == 1501 and stats["success"] and stats["event_counts"] == {"finish": 1}
    assert stats["timeline"][-1]["step"] == 395
    assert stats["identity"] == report.identity.model_dump(mode="json")
    for name in ("contact_sheet", "motion_strip"):
        assert (tmp_path / recording["paths"][name]).read_bytes().startswith(b"\x89PNG")
    count = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=nb_frames", "-of", "csv=p=0",
        str(tmp_path / recording["paths"]["mp4"]),
    ])
    assert int(count) == 396
    saved = report.model_dump(mode="json")
    assert _media_matches(tmp_path, saved)
    assert not _media_matches(tmp_path, {**saved, "profile": {"objective": "stage_clear"}})
    (tmp_path / recording["paths"]["mp4"]).write_bytes(b"substituted movie")
    assert not _media_matches(tmp_path, saved)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs video tools")
def test_development_keeps_playable_losses_wins_and_latest_rgb(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from vidyagym.cli import app
    from vidyagym.gym import api
    from vidyagym.gym.qualification import runner, validity
    from vidyagym.gym.qualification.forensics import record_teacher_artifacts
    from vidyagym.integrity import sha256_file

    class Game(_ScoredGame):
        timing_config = SimpleNamespace(step_hz=5)
        task = SimpleNamespace(max_steps=3)
        broken = False

        def reset(self, *, seed):
            obs, info = super().reset(seed=seed)
            return obs, {**info, "reset": {"sim_t": 10.0}}

        def obs(self):
            if self.broken and self.index:
                return {}
            obs = super().obs()
            obs["a"]["pixels"] += self.seeds[-1] * 20
            return obs

        def step(self, action):
            obs, reward, term, trunc, info = super().step(action)
            info.update(
                progress={1: 0.1, 2: 0.9, 3: 0.9, 4: 0.2, 5: 1.0}.get(self.seeds[-1], 0.0),
                reward_terms={"a": {"move": 0.25 if self.index == 2 else 0.0}},
                success=self.seeds[-1] == 4, sim_t=10 + self.index / 5,
                timing={"send_control_duration": 0.003, "get_obs_duration": 0.005,
                        "observe_rpc_duration": 0.001, "capture_duration": 0.004, "step_duration": 0.009},
                native_timing_ms={"simulation": 2, "render": 1, "state": 0.5},
            )
            reward["a"] = info["reward_terms"]["a"]["move"]
            return obs, reward, term, trunc, {"__common__": info}

    game = Game()
    speeds = []

    def make(env_id, *, speed, attach, record):
        assert env_id == "demo/stage" and attach and not record
        speeds.append(speed)
        return game

    def probe(env_id, *, output, **kwargs):
        assert not output.exists() and env_id == "demo/stage"
        assert kwargs["only"] == ["timescale"] and not kwargs["validity"]
        output.write_text(json.dumps({"ok": False}))
        return SimpleNamespace(passed=False)

    monkeypatch.setenv("DISPLAY", ":unused")
    monkeypatch.setenv("VIDYAGYM_DEV_DIR", str(tmp_path))
    monkeypatch.setattr(api, "make", make)
    monkeypatch.setattr(runner, "run_qualification", probe)
    monkeypatch.setattr(validity, "_try_load_package_teacher", lambda env: (lambda *_: 1, None))
    cli = CliRunner()

    def run(seed, *args):
        result = cli.invoke(app, ["forensics", "demo/stage", "--seed", str(seed), "--json", *args])
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    first = run(1)
    assert first["source"] == "observations" and first["trial"]["reason"] == "loss"
    trace = first["forensics"]["timeline"]
    assert trace[0]["reward_terms"] == {} and trace[1]["reward_terms"] == {"a.move": 0.25}
    assert trace[1]["reward"] == trace[1]["agent_rewards"]["a"] == 0.25
    assert trace[2]["events"] == ["finish"] and trace[2]["progress"] == 0.1
    assert first["trial"]["first_positive_step"] == 2
    assert first["trial"]["reward_term_hits"] == {"a.move": 1}
    assert first["forensics"]["reward_term_totals"] == {"a.move": 0.25}
    assert first["trial"]["sim_s"] == pytest.approx(0.6)
    assert first["trial"]["game_hours_per_wall_hour"] == pytest.approx(0.6 / first["trial"]["wall_s"])
    costs = first["trial"]["cost_ms"]
    assert costs["teacher"]["n"] == costs["record"]["n"] == costs["decision"]["n"] == 3
    assert costs["native_state"]["p50"] == 0.5
    assert costs["act"]["p50"] == 3 and costs["capture_resize"]["p50"] == 4
    assert first["forensics"]["timeline"][0]["cost_ms"]["observe_rpc"] == 1
    assert "best" in run(2)["trial"]["retained_at_run"]
    assert "best" not in run(3)["trial"]["retained_at_run"]
    assert run(4)["trial"]["success"]
    final = run(5, "--speed", "2", "--max-steps", "2")
    assert final["partial"] and final["trial"]["retained_at_run"] == ["final"]
    assert game.seeds == [1, 2, 3, 4, 5] and speeds == [1, 1, 1, 1, 2]
    game.broken = True
    with pytest.raises(RuntimeError, match="missing RGB"):
        record_teacher_artifacts("demo/stage", tmp_path, seed=6)
    rows = [json.loads(line) for line in (tmp_path / "trials.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and rows[-1]["error"] and not rows[-1]["retained_at_run"]
    for slot, seed in (("first", 1), ("best", 4), ("final", 5)):
        path = tmp_path / f"teacher_{slot}.mp4"
        assert sha256_file(path) == rows[seed - 1]["video_sha256"]
        assert json.loads(path.with_suffix(".json").read_text())["seed"] == seed
        fps = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", str(path),
        ])
        assert fps.strip() == b"5/1"
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(path), "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ])
        assert len(raw) == (rows[seed - 1]["steps"] + 1) * 16 * 32 * 3


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs video tools")
def test_policy_trials_isolate_rankings_and_do_not_require_teacher(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from vidyagym.cli import app
    from vidyagym.gym import api
    from vidyagym.gym.qualification import runner, validity
    from vidyagym.integrity import sha256_file

    class Pair(_ScoredGame):
        agents = ("a", "b")
        noop_action = {"a": 0, "b": 1}

        def sample_action(self):
            return self.action_space.sample()

    game = Pair()
    monkeypatch.setattr(api, "make", lambda *a, **kw: game)
    monkeypatch.setenv("VIDYAGYM_DEV_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "run_qualification", lambda *a, **kw: pytest.fail("unexpected benchmark"))
    monkeypatch.setattr(validity, "_try_load_package_teacher", lambda env: pytest.fail("unexpected teacher"))
    (tmp_path / "teacher_best.mp4").write_bytes(b"keep")
    cli = CliRunner()

    def run(policy):
        result = cli.invoke(app, ["forensics", "demo/stage", "--policy", policy, "--json"])
        assert result.exit_code == 0, (result.output, result.exception)
        data = json.loads(result.stdout)
        assert data["trial"]["policy"] == data["forensics"]["policy"] == policy
        folder = Path(data["out_dir"])
        assert folder.parent == tmp_path / "policies"
        assert (folder / "teacher_final.mp4").is_file()
        assert (folder / "trials.jsonl").is_file()
        return data, [step["action"] for step in data["forensics"]["timeline"]]

    _, idle = run("noop")
    assert idle == [game.noop_action] * 3
    _, random = run("random")
    assert random == run("random")[1]
    path = tmp_path / "candidate.py"
    path.write_text("def make_teacher(env):\n    return lambda obs, info: {'a': 1, 'b': 0}\n")
    custom, actions = run(f"{path}:make_teacher")
    assert custom["trial"]["policy_sha256"] == sha256_file(path)
    assert actions == [{"a": 1, "b": 0}] * 3
    assert game.seeds == [501] * 4
    assert (tmp_path / "teacher_best.mp4").read_bytes() == b"keep"
    assert not (tmp_path / "trials.jsonl").exists()


def test_invalid_probe_and_failed_reset_leave_teacher_untouched(tmp_path, monkeypatch):
    from vidyagym.gym import api
    from vidyagym.gym.qualification.forensics import record_teacher_artifacts

    game = _ScoredGame()
    monkeypatch.setattr(api, "make", lambda *a, **kw: game)
    with pytest.raises(ValueError, match="noop_action"):
        record_teacher_artifacts("demo/stage", tmp_path, policy="noop")
    with pytest.raises(ValueError, match="scored evidence"):
        record_teacher_artifacts("demo/stage", tmp_path / "evidence/forensics")
    assert game.seeds == []

    def fail_reset(*, seed):
        raise TimeoutError("reset timed out [diagnostics: notes/dev/diagnostics/reset/failure.json]")

    monkeypatch.setattr(game, "reset", fail_reset)
    with pytest.raises(RuntimeError, match="failure.json"):
        record_teacher_artifacts("demo/stage", tmp_path, policy="random")
    row = json.loads((tmp_path / "policies/random/trials.jsonl").read_text())
    assert "failure.json" in row["error"] and row["steps"] == 0 and not row["retained_at_run"]
    assert not (tmp_path / "trials.jsonl").exists()


def test_teacher_reset_and_action_encoding():
    from vidyagym.gym.qualification.validity import _run_teacher_episodes

    class Player:
        resets = 0

        def reset(self):
            self.resets += 1

        def __call__(self, *_):
            return {"axis": 0.9}

    player = Player()
    game = _ScoredGame()
    game.action_map = SimpleNamespace(encode=lambda act: round(act["axis"]))
    ep, = _run_teacher_episodes(game, player, episodes=1, seed=1, cap=3)
    assert player.resets == 1 and ep.actions == [{"a": 1}] * 3
    assert ep.complete and not ep.success


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("teacher", [False, True])
def test_stale_media_does_not_pass_or_change_scores(tmp_path, monkeypatch, required, teacher):
    (tmp_path / "teacher.mp4").write_bytes(b"previous run")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    report, _ = _score(monkeypatch, tmp_path, required=required, teacher=teacher)
    assert report.passed is not required, report.checks
    if teacher:
        assert report.teacher_attempts[1]["success"]
        assert "mp4" not in report.recording["paths"]
        assert "missing media" in report.recording["error"]
    else:
        assert report.recording is None


def test_encoder_failure_preserves_teacher_score(tmp_path, monkeypatch):
    def broken(*a, **kw):
        raise OSError("encoder broken")

    monkeypatch.setattr(shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(subprocess, "Popen", broken)
    report, _ = _score(monkeypatch, tmp_path, required=True)
    assert [c.name for c in report.failed()] == ["forensics"]
    assert report.teacher_attempts[1]["success"]
    assert "encoder broken" in report.recording["error"]


@pytest.mark.parametrize("missing", [True, False])
def test_recording_requires_real_povs(tmp_path, monkeypatch, missing):
    class Duo(_ScoredGame):
        agents = ("a", "b")

        def obs(self):
            obs = super().obs()
            if missing:
                del obs["b"]
            return obs

    monkeypatch.setattr(shutil, "which", lambda _: None)
    report, _ = _score(monkeypatch, tmp_path, game=Duo())
    assert report.passed is not missing
    assert report.teacher_attempts[1]["agent_returns"] == {"a": 1.0, "b": 2.0}
    assert report.recording["multi_pov"]["all_povs_distinct"] is not missing


@pytest.mark.parametrize("ending", ["cap", "exception", "adapter_error"])
def test_partial_recording_never_awards_a_win(tmp_path, monkeypatch, ending):
    from vidyagym.gym.qualification.forensics import EpisodeRecorder
    from vidyagym.gym.qualification.validity import _run_teacher_episodes

    class Partial(_ScoredGame):
        def step(self, action):
            obs, reward, term, trunc, info = super().step(action)
            info["success"] = True
            if self.index == 2 and ending == "exception":
                raise RuntimeError("lost host")
            if self.index == 2 and ending == "adapter_error":
                trunc["__all__"] = True
                info["truncation_reason"] = ending
            return obs, reward, term, trunc, info

    monkeypatch.setattr(shutil, "which", lambda _: None)
    recorder = EpisodeRecorder("demo/stage", tmp_path)
    ep, = _run_teacher_episodes(Partial(), lambda *_: 1, episodes=1, seed=1501, cap=2, recorder=recorder)
    assert not ep.success and not ep.complete
    assert ep.truncated == (ending == "adapter_error")
    assert recorder.result["partial"] and not recorder.result["ok"]
    assert recorder.result["step_range"] == [0, ep.steps]


class _FakeSeededEnv:
    """Minimal dict-keyed multi-agent env for testing seeded speedup & parity checks."""

    def __init__(
        self,
        speed: float = 1.0,
        *,
        claims_timescale: bool = True,
        break_above: float | None = None,
        fake_speed: bool = False,
        until: str = "period",
    ) -> None:
        self.speed = float(speed)
        self.agents = ("agent_0",)
        self.noop_action = {"agent_0": 0}
        self.action_space = gym.spaces.Dict({"agent_0": gym.spaces.Discrete(4)})
        self.observation_space = gym.spaces.Dict(
            {"agent_0": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8)}
        )
        self.capabilities = SimpleNamespace(timescale=claims_timescale, deterministic=False)
        self.unwrapped = self
        self._break_above = break_above
        self._fake_speed = fake_speed
        self._until = until
        self._step = 0
        self._rng = np.random.default_rng(0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if options and "speed" in options:
            self.speed = float(options["speed"])
        self._step = 0
        self._rng = np.random.default_rng(0 if seed is None else int(seed))
        frame = self._make_frame()
        return {"agent_0": frame}, {"agent_0": {}, "__common__": {"timing": {"period_s": self._period()}}}

    def _period(self) -> float:
        base = 0.02
        if self._fake_speed:
            return base
        return base / max(self.speed, 1.0)

    def _make_frame(self) -> np.ndarray:
        arr = self._rng.integers(20, 235, size=(16, 16, 3), dtype=np.uint8)
        arr[0, 0, 0] = (self._step * 17) % 255
        return arr

    def step(self, action: Any):
        self._step += 1
        period = self._period()
        time.sleep(period)
        rew = -50.0 if (self._break_above is not None and self.speed > self._break_above) else 1.0
        obs = {"agent_0": self._make_frame()}
        rewards = {"agent_0": rew}
        terminated = {"agent_0": False, "__all__": False}
        truncated = {"agent_0": False, "__all__": False}
        info = {"agent_0": {}, "__common__": {"timing": {"period_s": period}}}
        return obs, rewards, terminated, truncated, info

    def close(self) -> None:
        pass


def test_speed_diagnostic_survives_failed_control_and_recommends_only_matching_profile(tmp_path, monkeypatch):
    from vidyagym.gym.qualification import runner
    from vidyagym.gym.qualification.forensics import _recommended_speed
    from vidyagym.schemas import CapabilitySet

    env = _FakeSeededEnv(speed=1)
    env.timing_config = SimpleNamespace(until="period", step_hz=50)
    env.capabilities = CapabilitySet(timescale=True)
    env.adapter = SimpleNamespace()
    monkeypatch.setattr(runner.api, "resolve_target", lambda *_: ("demo", "stage", None))
    monkeypatch.setattr(runner, "make", lambda *a, **kw: env)
    profile = {"attach": True}
    controls = runner.Qualification("demo/stage", only=["action_effect"], validity=False, options=profile)

    def fail_control():
        raise Fail("control not demonstrated")

    monkeypatch.setattr(controls, "action_effect", fail_control)
    assert not controls.run().passed
    path = tmp_path / "performance.json"
    report = runner.run_qualification(
        "demo/stage", only=["timescale"], validity=False, require_timescale=True,
        options=profile, output=path,
    )
    assert report.passed and env.speed == 1
    assert report.measurements["baseline_cost_ms"]["decision"]["n"] == 12
    recommended = report.measurements["recommended_speed"]
    assert recommended > 1 and _recommended_speed(tmp_path, "demo/stage", profile) == recommended
    assert _recommended_speed(tmp_path, "demo/other", profile) == 1
    assert _recommended_speed(tmp_path, "demo/stage", {**profile, "short": True}) == 1
    data = json.loads(path.read_text())
    data["measurements"]["recommended_speed"] = 100
    path.write_text(json.dumps(data))
    assert _recommended_speed(tmp_path, "demo/stage", profile) == 1


def test_compute_forensics_multi_agent_and_aim() -> None:
    action_log = [
        {"ct_0": {"forward": 1, "yaw": 0.2, "pitch": 0.0}, "t_0": {"forward": 1}},
        {"ct_0": {"forward": 1, "yaw": -0.3, "pitch": 0.1}, "t_0": {"forward": 0}},
        {"ct_0": {"forward": 1, "yaw": 0.25, "pitch": -0.05}, "t_0": {"forward": 1}},
    ]
    res = _compute_forensics(
        env_id="cs2/dust2_5v5",
        agents=("ct_0", "t_0"),
        steps=3,
        totals={"ct_0": 2.5, "t_0": -1.0},
        success=True,
        truncated=False,
        action_log=action_log,
        event_counts=Counter({"kill": 2}),
        declared_controls=("forward", "jump", "yaw", "pitch"),
    )
    assert res["steps"] == 3
    assert res["unused_declared_controls"] == ["jump"]
    assert res["aim_stats"]["yaw"]["sign_flip_rate"] == 1.0
    assert res["event_counts"]["kill"] == 2


def test_seeded_speedup_sweep_finds_max_stable_speed_and_saves_side_by_side(tmp_path: Path) -> None:
    summary = run_speedup_sweep(
        lambda spd: _FakeSeededEnv(speed=spd, break_above=8.0),
        tmp_path,
        speeds=(1.0, 4.0, 8.0, 16.0, 20.0),
        probe_steps=8,
        max_probe_seconds=3.0,
        seed=777,
    )
    assert summary["supported"] is True
    assert summary["seed"] == 777
    assert summary["max_stable_speed"] == 8.0
    assert summary["effective_speedup"] > 2.0
    tested_speeds = [e["speed"] for e in summary["per_speed"]]
    assert tested_speeds == [1.0, 4.0, 8.0, 16.0]
    assert summary["per_speed"][-1]["reward_parity_ok"] is False
    parity_png = Path(summary["speed_parity_frame"])
    assert parity_png.is_file()


def test_seeded_speedup_sweep_skips_when_timescale_not_claimed(tmp_path: Path) -> None:
    summary = run_speedup_sweep(
        lambda spd: _FakeSeededEnv(speed=spd, claims_timescale=False),
        tmp_path,
        probe_steps=4,
    )
    assert summary["supported"] is False
    assert summary["max_stable_speed"] == 1.0


def test_qualification_timescale_verifies_dict_common_info_and_rejects_fake_speedup() -> None:
    timing_cfg = SimpleNamespace(until="period", step_hz=50.0)

    checks_ok = TimingChecks(
        factory=lambda **kw: _FakeSeededEnv(speed=kw.get("timing", {}).get("speed", 1.0), fake_speed=False),
        plugin=None,
    )
    checks_ok.capabilities = SimpleNamespace(timescale=True)
    checks_ok.timing = timing_cfg
    msg = checks_ok.timescale()
    assert "speed=2.0 verified" in msg

    checks_fake = TimingChecks(
        factory=lambda **kw: _FakeSeededEnv(speed=kw.get("timing", {}).get("speed", 1.0), fake_speed=True),
        plugin=None,
    )
    checks_fake.capabilities = SimpleNamespace(timescale=True)
    checks_fake.timing = timing_cfg
    with pytest.raises(Fail, match="mean step period"):
        checks_fake.timescale()


def test_timescale_rejects_unscaled_sim_progress_and_checks_teacher_solvability(monkeypatch) -> None:
    """A bridge that shrinks Python sleep without speeding up simulation must fail timescale."""
    from vidyagym.gym.qualification.validity import TaskValidity, ValidityConfig

    class _SimEnv(_FakeSeededEnv):
        def __init__(self, *, ignore_sim_speed: bool = False, break_above: float | None = None):
            super().__init__(speed=1.0, claims_timescale=True, break_above=break_above)
            self._ignore_sim_speed = ignore_sim_speed
            self.observation_space = gym.spaces.Dict(
                {
                    "agent_0": gym.spaces.Dict(
                        {
                            "pixels": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8),
                            "state": gym.spaces.Box(-1000, 1000, shape=(1,), dtype=np.float32),
                        }
                    )
                }
            )
            self._pos = 0.0
            self.task = SimpleNamespace(max_steps=6)

        def reset(self, *, seed=None, options=None):
            _, info = super().reset(seed=seed, options=options)
            self._pos = 0.0
            return {"agent_0": {"pixels": self._make_frame(), "state": np.array([self._pos], dtype=np.float32)}}, info

        def step(self, action):
            _, _, _, _, info = super().step(action)
            # If the bridge ignores options['speed'], wall period shrinks by 1/speed so
            # the game only moves 1/speed as far per decision.
            dt_sim = (1.0 / max(self.speed, 1.0)) if self._ignore_sim_speed else 1.0
            self._pos += dt_sim
            done = self._step >= 5
            win = done and (self._break_above is None or self.speed <= self._break_above)
            rew = 5.0 if win else (0.5 if not done else -1.0)
            info["__common__"]["success"] = {"agent_0": win}
            obs = {"agent_0": {"pixels": self._make_frame(), "state": np.array([self._pos], dtype=np.float32)}}
            return obs, {"agent_0": rew}, {"agent_0": done, "__all__": done}, {"agent_0": False, "__all__": False}, info

    timing_cfg = SimpleNamespace(until="period", step_hz=50.0)
    checks_ignored = TimingChecks(
        factory=lambda **kw: _SimEnv(ignore_sim_speed=True),
        plugin=None,
    )
    checks_ignored.capabilities = SimpleNamespace(timescale=True)
    checks_ignored.timing = timing_cfg
    with pytest.raises(Fail, match="simulation progress did not scale"):
        checks_ignored.timescale()

    # Stage-2 preflight without a teacher: require_timescale=True enforces
    # capabilities.timescale and passes using sampled actions when sim scales.
    monkeypatch.setattr(
        "vidyagym.gym.qualification.timing._try_load_teacher",
        lambda env, env_id=None: None,
    )
    preflight_ok = TimingChecks(
        factory=lambda **kw: _SimEnv(ignore_sim_speed=False),
        plugin=None,
        require_timescale=True,
    )
    preflight_ok.capabilities = SimpleNamespace(timescale=True)
    preflight_ok.timing = timing_cfg
    assert "speed=2.0 verified" in preflight_ok.timescale()

    preflight_missing = TimingChecks(
        factory=lambda **kw: _SimEnv(ignore_sim_speed=False),
        plugin=None,
        require_timescale=True,
    )
    preflight_missing.capabilities = SimpleNamespace(timescale=False)
    preflight_missing.timing = timing_cfg
    with pytest.raises(Fail, match="--require-timescale"):
        preflight_missing.timescale()

    # Teacher-backed timescale solvability sweep: teacher wins up to 4x, fails at 8x -> max_verified=4.0
    monkeypatch.setattr(
        "vidyagym.gym.qualification.validity._try_load_package_teacher",
        lambda env: (lambda obs, info, raw: {"agent_0": 1}, None),
    )
    suite = TaskValidity(
        factory=lambda: _SimEnv(ignore_sim_speed=False, break_above=4.0),
        config=ValidityConfig(episodes=1, min_episodes=1, require_timescale=True),
    )
    msg = suite.timescale_solvable()
    assert "up to 4x" in msg
    assert suite.measurements()["max_verified_speed"] == 4.0


def test_multi_pov_forensics_stats_and_grid(tmp_path: Path) -> None:
    from vidyagym.gym.qualification.forensics import (
        _compose_grid_frame,
        _extract_agent_pixels,
        _multi_pov_stats,
    )

    agents = tuple(f"ct_{i}" for i in range(5)) + tuple(f"t_{i}" for i in range(5))
    obs = {
        aid: {"pixels": np.full((16, 24, 3), idx * 20 + 10, dtype=np.uint8)}
        for idx, aid in enumerate(agents)
    }
    povs = _extract_agent_pixels(obs, agents)
    assert len(povs) == 10
    stats = _multi_pov_stats(povs)
    assert stats["agents_with_pixels"] == 10
    assert stats["distinct_pov_count"] == 10
    assert stats["all_povs_distinct"] is True
    assert stats["mean_pairwise_l1"] > 0.0

    grid = _compose_grid_frame([arr for _, arr in povs], cols=5, pad=2)
    assert grid is not None
    assert grid.shape[0] % 2 == 0 and grid.shape[1] % 2 == 0


def test_record_multi_agent_multi_pov_and_replay_verify(tmp_path: Path) -> None:
    from vidyagym.gym.env import VidyaEnv
    from vidyagym.gym.traces.format import frames_path
    from vidyagym.gym.traces.verify import verify_trace
    from vidyagym.gym.wrappers import Record
    from vidyagym.schemas import AdapterConfig, CapabilitySet, Observed, ResetResult, TaskResult

    agents = ("ct_0", "t_0")

    class _TwoPovAdapter:
        def __init__(self) -> None:
            self.agents = agents
            self.observation_space = gym.spaces.Dict(
                {
                    aid: gym.spaces.Dict(
                        {
                            "pixels": gym.spaces.Box(0, 255, shape=(8, 8, 3), dtype=np.uint8),
                            "state": gym.spaces.Box(-10.0, 10.0, shape=(1,), dtype=np.float32),
                        }
                    )
                    for aid in agents
                }
            )
            self.action_space = gym.spaces.Dict({aid: gym.spaces.Discrete(2) for aid in agents})
            self.noop_action = {aid: 0 for aid in agents}
            self._step = 0
            self._seq = 0

        def _obs(self) -> dict[str, Any]:
            return {
                "ct_0": {
                    "pixels": np.full((8, 8, 3), 20 + self._step * 30, dtype=np.uint8),
                    "state": np.array([float(self._step)], dtype=np.float32),
                },
                "t_0": {
                    "pixels": np.full((8, 8, 3), 120 + self._step * 30, dtype=np.uint8),
                    "state": np.array([float(-self._step)], dtype=np.float32),
                },
            }

        def reset(self, *, seed=None, options=None):
            self._step = 0
            self._seq = 0
            return ResetResult(observation=self._obs(), epoch=1, tick=0)

        def act(self, action):
            self._seq += 1
            self._step += 1
            return self._seq

        def observe(self, *, ready_after=None, pixels=True):
            return Observed(
                observation=self._obs(),
                t=time.perf_counter(),
                epoch=1,
                action_seq=self._seq,
                tick=self._step,
                frame_age=0.001,
            )

        def close(self) -> None:
            pass

    class _TwoAgentTask:
        id = "duel"
        agents = ("ct_0", "t_0")
        max_steps = 3

        def reset_options(self, seed=None):
            return {}

        def begin(self, initial):
            pass

        def describe(self, state):
            return {aid: f"{aid} step" for aid in agents}

        def evaluate(self, transition):
            done = int(transition.tick or 0) >= 2
            return TaskResult(
                reward_terms={"ct_0": {"hit": 1.0}, "t_0": {"hit": -1.0}},
                terminated={"ct_0": done, "t_0": done, "__all__": done},
                success={"ct_0": done, "t_0": False},
                done=done,
            )

    cfg = AdapterConfig(game="duel", task="duel", timing={"until": "lockstep", "step_hz": 50.0})
    env = Record(
        VidyaEnv(_TwoPovAdapter(), _TwoAgentTask(), cfg, capabilities=CapabilitySet(lockstep=True)),
        environment="duel/duel",
        pixels=True,
    )
    env.reset(seed=7)
    for _ in range(2):
        env.step({"ct_0": 1, "t_0": 1})
    trace_file = tmp_path / "duel.jsonl"
    env.write(trace_file)
    env.close()

    npz = np.load(frames_path(trace_file))
    # 3 timepoints (reset + 2 steps) x 2 distinct POVs = 6 unique frames saved
    assert len(npz.files) == 6
    step_lines = [line for line in env.lines if line["type"] == "step"]
    assert step_lines[0]["reward"] == {"ct_0": 1.0, "t_0": -1.0}
    assert set(step_lines[0]["frames"].keys()) == {"ct_0", "t_0"}
    assert step_lines[0]["frames"]["ct_0"] != step_lines[0]["frames"]["t_0"]

    report = verify_trace(trace_file, frames=True, task=_TwoAgentTask)
    assert report.passed, report.model_dump()


def test_timescale_parity_ladder_plateau_overshoot_and_event_games(monkeypatch) -> None:
    """Two-sided parity ladder handles plateau, physics overshoot, lockstep, and turn-based games."""
    # Scheduler jitter in a 5-step sample can make a plateau look like another speedup.
    clock = SimpleNamespace(now=0.0, monotonic=lambda: clock.now, perf_counter=time.perf_counter)
    monkeypatch.setattr("vidyagym.gym.qualification.timing.time", clock)
    monkeypatch.setattr("vidyagym.gym.qualification.validity.time", clock)
    monkeypatch.setattr(
        "vidyagym.gym.qualification.timing._try_load_teacher",
        lambda env, env_id=None: None,
    )

    class _LadderEnv(_FakeSeededEnv):
        def __init__(
            self,
            *,
            plateau_at: float | None = None,
            overshoot_above: float | None = None,
            lockstep: bool = False,
            tick_drift_at_2x: bool = False,
            until: str = "period",
            fail_seed_first: bool = False,
        ):
            super().__init__(speed=1.0, claims_timescale=True)
            self._plateau_at = plateau_at
            self._overshoot_above = overshoot_above
            self._tick_drift_at_2x = tick_drift_at_2x
            self._fail_seed_first = fail_seed_first
            self._until = until
            self.capabilities = SimpleNamespace(
                timescale=True, lockstep=lockstep, deterministic=False, seeded_reset=True
            )
            self.timing_config = SimpleNamespace(until=until, step_hz=50.0)
            self.observation_space = gym.spaces.Dict(
                {
                    "agent_0": gym.spaces.Dict(
                        {
                            "pixels": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8),
                            "state": gym.spaces.Box(-1e6, 1e6, shape=(1,), dtype=np.float32),
                        }
                    )
                }
            )
            self._pos = 0.0
            self._tick = 0
            self._sim_t = 0.0
            self._cur_seed = 0
            self.task = SimpleNamespace(max_steps=6)

        def reset(self, *, seed=None, options=None):
            _, info = super().reset(seed=seed, options=options)
            self._cur_seed = int(seed or 0)
            self._pos = 0.0
            self._tick = 0
            self._sim_t = 0.0
            info["tick"] = 0
            info["sim_t"] = 0.0
            return {"agent_0": {"pixels": self._make_frame(), "state": np.array([self._pos], dtype=np.float32)}}, info

        def step(self, action):
            eff_spd = min(self.speed, self._plateau_at) if self._plateau_at else self.speed
            # Simulate wall-clock scaling cleanly without taking long
            period = 0.02 / max(eff_spd, 1.0)
            clock.now += period
            self._step += 1
            t_inc = 10 if self.capabilities.lockstep else (1 if self._until == "event" else 5)
            if self._tick_drift_at_2x and self.speed >= 2.0:
                t_inc = int(t_inc * 1.12)  # violates lockstep [0.95, 1.05]
            self._tick += t_inc
            self._sim_t += 0.02
            step_move = 1.0
            if self._overshoot_above is not None and self.speed > self._overshoot_above:
                step_move = 3.0  # physics overshoot > 1.50x
            self._pos += step_move
            act_val = action.get("agent_0", 0) if isinstance(action, dict) else int(action)
            done = self._step >= 5
            is_teacher_act = int(act_val) == 1
            win = done and is_teacher_act and (not self._fail_seed_first or self._cur_seed != 1500)
            rew = 5.0 if win else (0.5 if (is_teacher_act and not done) else (0.0 if not is_teacher_act else -1.0))
            info = {
                "tick": self._tick,
                "sim_t": self._sim_t,
                "__common__": {
                    "tick": self._tick,
                    "sim_t": self._sim_t,
                    "timing": {"period_s": period} if self._until == "period" else {},
                    "success": {"agent_0": win},
                },
            }
            obs = {"agent_0": {"pixels": self._make_frame(), "state": np.array([self._pos], dtype=np.float32)}}
            return obs, {"agent_0": rew}, {"agent_0": done, "__all__": done}, {"agent_0": False, "__all__": False}, info

    # 1) Hardware plateau at 8x: ladder climbs 2 -> 4 -> 8, stops cleanly at 12x plateau
    chk_plateau = TimingChecks(
        factory=lambda **kw: _LadderEnv(plateau_at=8.0),
        plugin=None,
        require_timescale=True,
    )
    chk_plateau.capabilities = SimpleNamespace(timescale=True, lockstep=False)
    chk_plateau.timing = SimpleNamespace(until="period", step_hz=50.0)
    msg = chk_plateau.timescale()
    assert "parity up to 8x" in msg
    assert chk_plateau.parity_summary is not None
    assert chk_plateau.parity_summary["parity_max_speed"] == 8.0
    assert chk_plateau.parity_summary["recommended_speed"] == 8.0
    assert chk_plateau.parity_summary["ladder"][0]["sim_per_wall"] > 0
    assert any(r["speed"] == 12.0 and r["status"] == "plateau" for r in chk_plateau.parity_summary["ladder"])

    # 2) Physics overshoot above 4x: ladder passes 2x and 4x, stops at 8x with parity_diverged
    chk_over = TimingChecks(
        factory=lambda **kw: _LadderEnv(overshoot_above=4.0),
        plugin=None,
        require_timescale=True,
    )
    chk_over.capabilities = SimpleNamespace(timescale=True, lockstep=False)
    chk_over.timing = SimpleNamespace(until="period", step_hz=50.0)
    chk_over.timescale()
    assert chk_over.parity_summary is not None
    assert chk_over.parity_summary["parity_max_speed"] == 4.0
    assert any(r["speed"] == 8.0 and r["status"] == "parity_diverged" for r in chk_over.parity_summary["ladder"])

    # 3) Lockstep strict tick parity [0.95, 1.05] rejects 12% tick drift at 2x
    chk_ls = TimingChecks(
        factory=lambda **kw: _LadderEnv(lockstep=True, tick_drift_at_2x=True),
        plugin=None,
        require_timescale=True,
    )
    chk_ls.capabilities = SimpleNamespace(timescale=True, lockstep=True)
    chk_ls.timing = SimpleNamespace(until="lockstep", step_hz=50.0)
    with pytest.raises(Fail, match="tick progress diverged"):
        chk_ls.timescale()
    assert chk_ls.parity_summary["recommended_speed"] == 1.0
    assert chk_ls.parity_summary["ladder"][0]["status"] == "failed"

    # 4) Turn-based (until="event") speedup: Δtick/step == 1, wall speed scales cleanly to 4x
    chk_event = TimingChecks(
        factory=lambda **kw: _LadderEnv(plateau_at=4.0, until="event"),
        plugin=None,
        require_timescale=True,
    )
    chk_event.capabilities = SimpleNamespace(timescale=True, lockstep=False)
    chk_event.timing = SimpleNamespace(until="event", step_hz=50.0)
    chk_event.timescale()
    assert chk_event.parity_summary is not None
    assert chk_event.parity_summary["parity_max_speed"] == 4.0

    # 5) Accelerated multi-attempt solvability with parity_summary:
    #    seed 1500 fails, seed 1501 wins on attempt 2 (stops before attempt 3), climbs to 8x.
    from vidyagym.gym.qualification.validity import TaskValidity, ValidityConfig

    monkeypatch.setattr(
        "vidyagym.gym.qualification.validity._try_load_package_teacher",
        lambda env: (lambda obs, info, raw: {"agent_0": 1}, None),
    )
    suite = TaskValidity(
        factory=lambda: _LadderEnv(plateau_at=8.0, fail_seed_first=True),
        config=ValidityConfig(episodes=1, min_episodes=1, max_teacher_attempts=3, require_solvable=True, require_timescale=True),
        parity_summary=lambda: chk_plateau.parity_summary,
    )
    res_agent = suite.agent_runs()
    assert res_agent["wins"] == 1.0
    assert len(suite.teacher_attempts()) == 2  # stopped early on attempt 2 win!
    msg_ts = suite.timescale_solvable()
    assert "up to 8x" in msg_ts
    meas = suite.measurements()
    assert meas["max_verified_speed"] == 8.0
    assert meas["game_hours_per_wall_hour"] > 1.0


def test_wsi_shm_reader_lock_free_double_buffer(tmp_path: Path) -> None:
    """_WsiShmReader reads double-buffered RGB24 frames cleanly from the binary WSI SHM layout."""
    import os
    import struct
    from vidyagym.runtime.capture.core import (
        _WSI_SHM_HEADER_BYTES,
        _WSI_SHM_HEADER_FMT,
        _WSI_SHM_MAGIC,
        _WSI_SHM_VERSION,
        _WsiShmReader,
    )

    w, h = 8, 6
    stride = w * 3
    slot_bytes = stride * h
    shm_file = tmp_path / "vidyagym-wsi-42.shm"
    buf = bytearray(_WSI_SHM_HEADER_BYTES + slot_bytes * 2)
    slot0 = np.full((h, w, 3), 33, dtype=np.uint8)
    slot1 = np.full((h, w, 3), 177, dtype=np.uint8)
    buf[_WSI_SHM_HEADER_BYTES : _WSI_SHM_HEADER_BYTES + slot_bytes] = slot0.tobytes()
    buf[_WSI_SHM_HEADER_BYTES + slot_bytes :] = slot1.tobytes()

    # seq=1 -> active slot is (1 & 1) == 1 (value 177)
    struct.pack_into(
        _WSI_SHM_HEADER_FMT,
        buf,
        0,
        _WSI_SHM_MAGIC,
        _WSI_SHM_VERSION,
        w,
        h,
        stride,
        slot_bytes,
        1,
        123456,
        os.getpid(),
    )
    shm_file.write_bytes(buf)

    reader = _WsiShmReader(42)
    reader.path = str(shm_file)
    try:
        frame = reader.read()
        assert frame is not None
        assert frame.shape == (h, w, 3)
        assert int(frame[0, 0, 0]) == 177
    finally:
        reader.close()
