"""Tests for qualification hardening (CS2 postmortem fixes) and the staged build pipeline."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from typer.testing import CliRunner

from vidyagym.builder.pipeline import (
    GateResult,
    StagedBuildPipeline,
    build_stage_prompt,
    classify_qualification_failures,
    gate_explore,
)
from vidyagym.checks import Checklist as RawChecklist
from vidyagym.cli import app
from vidyagym.gym.actions import ActionConfig, DiscreteActions
from vidyagym.gym.adapters.plugin import CAPABILITIES, TIMING, CounterTask, DummyAdapter
from vidyagym.gym.contracts import SimplePlugin
from vidyagym.gym.env import VidyaEnv
from vidyagym.gym.qualification.runner import Qualification, qualify
from vidyagym.gym.qualification.validity import TaskValidity, ValidityConfig
from vidyagym.schemas import (
    AdapterConfig,
    AdapterDescriptor,
    CapabilitySet,
    CheckResult,
    CheckStatus,
    CheckTier,
    GameEvent,
    Observed,
    ResetResult,
    TaskResult,
    Transition,
)


def test_discrete_actions_rejects_floats_and_out_of_range():
    class AimEnv(gym.Env):
        observation_space = gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32)
        action_space = gym.spaces.Dict(
            {
                "yaw": gym.spaces.Box(-20.0, 20.0, shape=(1,), dtype=np.float32),
                "fire": gym.spaces.Discrete(2),
            }
        )

        def reset(self, *, seed=None, options=None):
            return np.zeros((1,), dtype=np.float32), {}

        def step(self, action):
            return np.zeros((1,), dtype=np.float32), 0.0, False, False, {"action": action}

    env = DiscreteActions(AimEnv(), ActionConfig(bins=11))
    env.reset()
    # Valid int bin index works
    _, _, _, _, info = env.step({"yaw": 5, "fire": 0})
    assert float(info["action"]["yaw"][0]) == pytest.approx(0.0)

    # Continuous floats, bools, and float ndarrays must be rejected (no silent cast)
    for bad in (4.0, np.float32(0.0), True, np.array([4.0], dtype=np.float32)):
        with pytest.raises(TypeError, match="expects an integer bin index"):
            env.step({"yaw": bad, "fire": 0})

    with pytest.raises(ValueError, match="out of range"):
        env.step({"yaw": 99, "fire": 0})


def test_random_signal_fails_on_negative_cost_only_task():
    class NegativeCostOnlyTask(CounterTask):
        max_steps = 10

        def evaluate(self, transition: Transition) -> TaskResult:
            fired = transition.action == 1
            return TaskResult(
                reward_terms={"shot_cost": -0.01 if fired else 0.0, "hit": 0.0},
                terminated=False,
                progress=0.0,
                success=False,
            )

    def make_env() -> VidyaEnv:
        cfg = AdapterConfig(game="dummy", task="counter", timing=TIMING)
        return VidyaEnv(
            DummyAdapter(cfg),
            NegativeCostOnlyTask(target=4),
            cfg,
            capabilities=CAPABILITIES,
        )

    suite = TaskValidity(make_env, ValidityConfig(episodes=2))
    checklist = RawChecklist()
    suite.run_on(checklist)
    by_name = {c.name: c for c in checklist.checks}
    assert by_name["random_signal"].status == CheckStatus.FAILED
    assert "no positive reward" in (by_name["random_signal"].detail or "")
    assert by_name["dense_reward"].status == CheckStatus.WARNED
    assert suite.measurements()["positive_reward_steps"] == 0
    assert "shot_cost" in suite.measurements()["reward_term_hits"]


def test_require_solvable_fails_when_agent_runs_missing():
    def make_env() -> VidyaEnv:
        cfg = AdapterConfig(game="dummy", task="counter", timing=TIMING)
        task = CounterTask(target=4)
        task.max_steps = 15
        return VidyaEnv(
            DummyAdapter(cfg),
            task,
            cfg,
            capabilities=CAPABILITIES,
        )

    suite = TaskValidity(make_env, ValidityConfig(episodes=2, require_solvable=True), runs=())
    checklist = RawChecklist()
    suite.run_on(checklist)
    by_name = {c.name: c for c in checklist.checks}
    assert by_name["random_signal"].status == CheckStatus.PASSED
    assert by_name["agent_runs"].status == CheckStatus.FAILED


class _TwoControlAdapter:
    observation_space = gym.spaces.Dict(
        {
            "pixels": gym.spaces.Box(0, 255, shape=(8, 8, 3), dtype=np.uint8),
            "state": gym.spaces.Dict(
                {
                    "yaw": gym.spaces.Box(-180, 180, shape=(), dtype=np.float32),
                    "ammo": gym.spaces.Box(0, 30, shape=(), dtype=np.int32),
                    "bots_alive": gym.spaces.Box(0, 32, shape=(), dtype=np.int32),
                }
            ),
        }
    )
    action_space = gym.spaces.Dict(
        {"yaw": gym.spaces.Discrete(3), "fire": gym.spaces.Discrete(2)}
    )
    noop_action = {"yaw": 1, "fire": 0}
    capabilities = CapabilitySet(reset="construct", headless=True, ready=True)

    def __init__(self, *, dead_fire: bool, initial_bots: int = 4):
        self.dead_fire = dead_fire
        self.initial_bots = initial_bots
        self.yaw = 0.0
        self.ammo = 30
        self.bots = initial_bots
        self.epoch = 0
        self.seq = -1
        self.event_seq = 0
        self.events: list[GameEvent] = []

    def _obs(self):
        px = np.full((8, 8, 3), int(abs(self.yaw)) % 255, dtype=np.uint8)
        return {
            "pixels": px,
            "state": {
                "yaw": np.array(self.yaw, dtype=np.float32),
                "ammo": np.array(self.ammo, dtype=np.int32),
                "bots_alive": np.array(self.bots, dtype=np.int32),
            },
        }

    def reset(self, seed=None, options=None) -> ResetResult:
        self.epoch += 1
        self.seq = -1
        self.event_seq = 0
        self.events = []
        self.yaw = 0.0
        self.ammo = 30
        self.bots = self.initial_bots
        return ResetResult(
            observation=self._obs(),
            info={},
            epoch=self.epoch,
            tick=0,
            fingerprint="fp",
        )

    def act(self, action: dict[str, Any]) -> int:
        self.seq += 1
        self.yaw = float(np.clip(self.yaw + (int(action["yaw"]) - 1) * 10.0, -180.0, 180.0))
        if int(action["fire"]) == 1 and not self.dead_fire and self.ammo > 0:
            self.ammo -= 1
            self.events.append(GameEvent(seq=self.event_seq, epoch=self.epoch, kind="shot"))
            self.event_seq += 1
        return self.seq

    def observe(self, *, ready_after=None, pixels=True) -> Observed:
        events = tuple(self.events)
        self.events = []
        return Observed(
            observation=self._obs(),
            events=events,
            epoch=self.epoch,
            t=float(self.seq + 1) * 0.01,
            action_seq=self.seq if self.seq >= 0 else None,
            tick=self.seq + 1,
        )

    def close(self) -> None:
        pass


class _AimTask:
    id = "aim"
    max_steps = 10

    def reset_options(self, seed=None):
        return {}

    def begin(self, initial):
        pass

    def start_matches(self, state):
        if int(state["bots_alive"]) < 1:
            return "bots_alive=0 (bots not spawned yet)"
        return True

    def describe(self, state):
        return f"yaw={float(state['yaw']):.1f} ammo={int(state['ammo'])} bots={int(state['bots_alive'])}"

    def evaluate(self, transition):
        fired = any(e.kind == "shot" for e in transition.events)
        return TaskResult(
            reward_terms={"shot": 0.1 if fired else 0.0},
            terminated=False,
            progress=0.0,
            success=False,
        )


def _register_aim_plugin(monkeypatch, *, dead_fire: bool, initial_bots: int = 4):
    desc = AdapterDescriptor(
        id="fakeaim",
        display_name="Fake Aim",
        tasks={"aim": "aim"},
        capabilities=_TwoControlAdapter.capabilities,
        timing=TIMING,
    )
    plugin = SimplePlugin(
        desc,
        adapter=lambda cfg: _TwoControlAdapter(dead_fire=dead_fire, initial_bots=initial_bots),
        tasks={"aim": _AimTask},
    )
    monkeypatch.setattr("vidyagym.gym.api.get_plugin", lambda adapter_id: plugin)
    return plugin


def test_qualification_start_matches_fails_unready_reset(monkeypatch):
    _register_aim_plugin(monkeypatch, dead_fire=False, initial_bots=0)
    report = qualify("fakeaim/aim", only=["reset"], validity=False)
    assert not report.passed
    assert "bots_alive=0" in (report.checks[0].detail or "")


def test_qualification_action_effect_catches_dead_control(monkeypatch):
    _register_aim_plugin(monkeypatch, dead_fire=True, initial_bots=4)
    report = qualify("fakeaim/aim", only=["reset", "action_effect"], validity=False)
    by_name = {c.name: c for c in report.checks}
    assert by_name["reset"].status == CheckStatus.PASSED
    assert by_name["action_effect"].status == CheckStatus.FAILED
    assert "fire" in (by_name["action_effect"].detail or "")

    _register_aim_plugin(monkeypatch, dead_fire=False, initial_bots=4)
    passing = qualify("fakeaim/aim", only=["reset", "action_effect"], validity=False)
    assert passing.passed


def test_qualification_teardown_fails_when_bridge_backed_skips_cold_launch():
    suite = Qualification("dummy/counter", validity=False)
    suite._is_bridge_backed = True
    suite._explicit_attach = False
    suite.game = None
    checklist = RawChecklist()
    checklist.add(CheckResult(name="reset", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED))
    suite.teardown(checklist)
    by_name = {c.name: c for c in checklist.checks}
    assert by_name["game_untouched"].status == CheckStatus.FAILED
    assert "did not cold-launch" in (by_name["game_untouched"].detail or "")


def test_staged_pipeline_checkpoints_repairs_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr("vidyagym.builder.pipeline._stop_all_host_instances", lambda: None)
    calls: list[tuple[str, str]] = []
    verify_calls: list[tuple[bool, bool]] = []

    def fake_invoke(self, stage, prompt, *, max_budget_usd=None, timeout_s=None):
        calls.append((stage, prompt))
        if stage == "explore":
            # Write notes in a package subdirectory AND emit a harness JSONL result summary
            # (never requiring root `.vidyagym/NOTES.md`).
            notes = tmp_path / "vidyagym-demo" / ".vidyagym" / "NOTES.md"
            notes.parent.mkdir(parents=True, exist_ok=True)
            notes.write_text("# Explore\nfound linux native binary & netcon hooks.\n", encoding="utf-8")
            run_log = tmp_path / ".vidyagym" / "build-runs" / "explore1.jsonl"
            run_log.parent.mkdir(parents=True, exist_ok=True)
            run_log.write_text(
                json.dumps(
                    {
                        "type": "result",
                        "result": "Found native linux binary and netcon on 2121.",
                        "total_cost_usd": 0.42,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        elif stage == "build":
            pkg = tmp_path / "vidyagym-demo"
            pkg.mkdir(parents=True, exist_ok=True)
            (pkg / "vidyagym.yaml").write_text(
                "id: demo\nplatform: any\nport: 7777\ntasks:\n  main: demo task\n",
                encoding="utf-8",
            )
        return 0

    def fake_verify(workspace, *, require_solvable=True, episodes=5, validity=True, on_progress=None):
        verify_calls.append((validity, require_solvable))
        if not validity and len(verify_calls) == 1:
            return GateResult(
                ok=False,
                detail="demo/main failed checks: action_effect",
                route_to="build",
                failed_checks=("action_effect",),
                diagnosis="Bridge control responsiveness defect:\n- action_effect: dead control ['fire']",
            )
        return GateResult(ok=True, detail="demo/main QUALIFIED")

    monkeypatch.setattr(StagedBuildPipeline, "_invoke_agent", fake_invoke)
    monkeypatch.setattr("vidyagym.builder.steps.gate_verify", fake_verify)
    monkeypatch.setattr(
        "vidyagym.builder.steps.gate_package",
        lambda ws: GateResult(ok=True, detail="vidyagym-demo: package check OK"),
    )
    monkeypatch.setattr("vidyagym.builder.steps.has_verified_winning_run", lambda pkg: False)

    pipe = StagedBuildPipeline(
        tmp_path, max_repairs=2, workflow="staged", require_solvable=True, log=lambda m: None
    )
    paused = pipe.run("build demo", pause_after="explore")
    assert paused.status == "paused"
    assert paused.completed_stages == ["explore"]
    assert paused.explore_summary == "Found native linux binary and netcon on 2121."
    assert paused.stage_cost_usd["explore"] == pytest.approx(0.42)
    assert gate_explore(tmp_path).ok

    finished = pipe.run("", resume=True)
    assert finished.status == "passed"
    assert finished.completed_stages == [
        "explore",
        "build",
        "verify_structural",
        "solve",
        "verify_full",
        "package",
    ]
    assert finished.repair_attempts == 1
    assert [stage for stage, _ in calls] == ["explore", "build", "verify_structural", "solve"]
    assert verify_calls == [(False, False), (False, False), (True, True)]
    assert "Found native linux binary and netcon on 2121." in calls[1][1]
    assert "vidyagym-demo/.vidyagym/NOTES.md" in calls[1][1]
    assert "dead control ['fire']" in calls[2][1]
    assert "--policy" in calls[3][1]


def test_gate_explore_does_not_require_hardcoded_notes_file(tmp_path):
    # Empty workspace (no notes anywhere) still passes gate_explore.
    res = gate_explore(tmp_path)
    assert res.ok
    # Boilerplate notes/README.md is ignored, while notes/explore.md is discovered first.
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "README.md").write_text("# Build Notes\n", encoding="utf-8")
    assert "notes=" not in gate_explore(tmp_path).detail
    (tmp_path / "notes" / "explore.md").write_text("CS2 netcon findings\n", encoding="utf-8")
    res_with_notes = gate_explore(tmp_path)
    assert res_with_notes.ok
    assert "notes/explore.md" in res_with_notes.detail
    prompt = build_stage_prompt("build", "build cs2", workspace=tmp_path, explore_summary="Ready")
    assert "notes/explore.md" in prompt
    assert "Ready" in prompt
    assert "Do NOT run full `vidyagym qualify`" in prompt
    assert "reusable, game-wide bridge" in prompt
    assert "shadercache/*" in prompt
    explore_prompt = build_stage_prompt("explore", "build cs2", workspace=tmp_path)
    assert "live windowed launch + capture smoke test" in explore_prompt
    solve_prompt = build_stage_prompt("solve", "build cs2", workspace=tmp_path, environment="cs2/aimbotz")
    assert "env.encode" in solve_prompt
    assert "20–30 step smoke test" in solve_prompt


def test_classify_qualification_failures_routes_clearly():
    fake_report = SimpleNamespace(
        failed=lambda: [
            CheckResult(
                name="action_effect",
                status=CheckStatus.FAILED,
                tier=CheckTier.REQUIRED,
                detail="dead control(s): ['fire']",
            )
        ]
    )
    stage, diagnosis = classify_qualification_failures(fake_report)
    assert stage == "build"
    assert "action_effect" in diagnosis
    assert "dead control" in diagnosis


def test_cli_build_staged_dry_run(tmp_path):
    runner = CliRunner()
    # Default workflow is the streamlined 3-step build -> verify -> package pipeline.
    res = runner.invoke(
        app,
        [
            "build",
            "build cs2 aim_botz",
            "--dir",
            str(tmp_path),
            "--staged",
            "--pause-after",
            "build",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    data = json.loads(res.stdout)
    assert data["mode"] == "staged"
    assert data["workflow"] == "default"
    assert data["stages"] == ["build", "audit", "verify", "package"]
    assert data["pause_after"] == "build"
    assert data["require_solvable"] is False

    # Opt-in `staged` workflow preserves the 6-step human-reviewable preset.
    res_staged = runner.invoke(
        app,
        [
            "build",
            "build cs2 aim_botz",
            "--dir",
            str(tmp_path),
            "--workflow",
            "staged",
            "--pause-after",
            "explore",
            "--dry-run",
            "--json",
        ],
    )
    assert res_staged.exit_code == 0, res_staged.stdout
    data_staged = json.loads(res_staged.stdout)
    assert data_staged["workflow"] == "staged"
    assert data_staged["stages"] == [
        "explore",
        "build",
        "verify_structural",
        "verify_full",
        "package",
    ]
    assert data_staged["pause_after"] == "explore"


def test_cli_build_workflow_with_train_and_verify_alias(tmp_path):
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "build",
            "build balatro",
            "--dir",
            str(tmp_path),
            "--workflow",
            "with-train",
            "--from-stage",
            "verify_structural",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.stdout
    data = json.loads(res.stdout)
    assert data["workflow"] == "with-train"
    assert data["from_stage"] == "verify"
    assert data["stages"] == ["build", "audit", "verify", "package", "train"]

    res_staged = runner.invoke(
        app,
        [
            "build",
            "build balatro",
            "--dir",
            str(tmp_path),
            "--workflow",
            "staged",
            "--from-stage",
            "verify",
            "--dry-run",
            "--json",
        ],
    )
    assert res_staged.exit_code == 0, res_staged.stdout
    assert json.loads(res_staged.stdout)["from_stage"] == "verify_structural"


def test_validity_discrete_actions_noop_and_fail_fast_unsolved():
    """P0.1: TaskValidity uses env.noop_action on DiscreteActions-wrapped Box envs + fail_fast_unsolved."""

    class _BoxAdapter:
        observation_space = gym.spaces.Dict(
            {"state": gym.spaces.Dict({"x": gym.spaces.Box(-10, 10, shape=(), dtype=np.float32)})}
        )
        action_space = gym.spaces.Dict(
            {
                "dx": gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
                "fire": gym.spaces.Discrete(2),
            }
        )
        noop_action = {"dx": np.array([0.0], dtype=np.float32), "fire": 0}
        capabilities = CapabilitySet(reset="construct", headless=True, ready=True)

        def __init__(self):
            self.x = 0.0
            self.seq = -1
            self.epoch = 0

        def reset(self, seed=None, options=None):
            self.epoch += 1
            self.seq = -1
            self.x = 0.0
            return ResetResult(
                observation={"state": {"x": np.array(self.x, dtype=np.float32)}},
                info={},
                epoch=self.epoch,
                tick=0,
                fingerprint="fp",
            )

        def act(self, action):
            self.seq += 1
            self.x += float(np.asarray(action["dx"]).reshape(-1)[0])
            return self.seq

        def observe(self, *, ready_after=None, pixels=True):
            return Observed(
                observation={"state": {"x": np.array(self.x, dtype=np.float32)}},
                events=(),
                epoch=self.epoch,
                t=float(self.seq + 1) * 0.01,
                action_seq=self.seq if self.seq >= 0 else None,
                tick=self.seq + 1,
            )

        def close(self):
            pass

    class _MoveTask:
        id = "move"
        max_steps = 8

        def reset_options(self, seed=None):
            return {}

        def begin(self, initial):
            self._prev_x = float(initial.observation["state"]["x"])

        def describe(self, state):
            return f"x={float(state['x']):.2f}"

        def evaluate(self, transition):
            cur = float(transition.observation["state"]["x"])
            dx = abs(cur - self._prev_x)
            self._prev_x = cur
            return TaskResult(
                reward_terms={"move": dx},
                terminated=False,
                progress=min(1.0, abs(cur)),
                success=False,
            )

    def make_env():
        cfg = AdapterConfig(game="boxgame", task="move", timing=TIMING)
        return DiscreteActions(
            VidyaEnv(_BoxAdapter(), _MoveTask(), cfg, capabilities=_BoxAdapter.capabilities),
            ActionConfig(bins=5),
        )

    # Normal run: DiscreteActions noop works cleanly without float/box TypeError.
    suite = TaskValidity(make_env, ValidityConfig(episodes=2))
    cl = RawChecklist()
    suite.run_on(cl)
    by_name = {c.name: c for c in cl.checks}
    assert suite.evidence.noop is not None
    assert suite.measurements()["do_nothing_return"] == pytest.approx(0.0)
    assert by_name["random_signal"].status == CheckStatus.PASSED

    # fail_fast_unsolved=True with require_solvable=True and no runs skips random rollouts.
    fast_suite = TaskValidity(
        make_env,
        ValidityConfig(episodes=2, require_solvable=True, fail_fast_unsolved=True),
        runs=(),
    )
    cl_fast = RawChecklist()
    fast_suite.run_on(cl_fast)
    by_fast = {c.name: c for c in cl_fast.checks}
    assert by_fast["agent_runs"].status == CheckStatus.FAILED
    assert by_fast["random_signal"].status == CheckStatus.SKIPPED


def test_qualification_reuses_timing_rollout_for_frames_and_noop(monkeypatch):
    """Qualification shares TimingChecks rollouts with frames + TaskValidity noop."""
    created = {"count": 0}
    desc = AdapterDescriptor(
        id="fakeaim",
        display_name="Fake Aim",
        tasks={"aim": "aim"},
        capabilities=_TwoControlAdapter.capabilities,
        timing={"step_hz": 50, "until": "ready"},
    )

    def make_adapter(cfg):
        created["count"] += 1
        return _TwoControlAdapter(dead_fire=False, initial_bots=4)

    plugin = SimplePlugin(desc, adapter=make_adapter, tasks={"aim": _AimTask})
    monkeypatch.setattr("vidyagym.gym.api.get_plugin", lambda adapter_id: plugin)

    suite = Qualification(
        "fakeaim/aim",
        steps=10,
        frame_steps=10,
        validity=ValidityConfig(episodes=2),
    )
    report = suite.run()
    assert report.passed
    assert suite.timing_checks.recorded_frames is not None
    assert suite.timing_checks.recorded_noop is not None
    assert suite.frames is suite.timing_checks.recorded_frames


def test_workflow_custom_yaml_extends_insert_after_and_custom_step(tmp_path, monkeypatch):
    """Custom YAML workflow with `extends`, `insert_after`, `shell`, and `module:ClassName` step."""
    from vidyagym.builder.steps import PipelineStep, StepResult
    from vidyagym.builder.workflow import load_workflow

    monkeypatch.setattr("vidyagym.builder.pipeline._stop_all_host_instances", lambda: None)

    # Register a temporary Python module for `module:ClassName` resolution.
    custom_mod_path = tmp_path / "custom_step_mod.py"
    custom_mod_path.write_text(
        "from vidyagym.builder.steps import PipelineStep, StepResult\n"
        "class MarkerStep(PipelineStep):\n"
        "    type_name = 'marker'\n"
        "    def run(self, ctx):\n"
        "        (ctx.workspace / 'marker.txt').write_text(ctx.step.config.get('msg', 'ok'))\n"
        "        return StepResult(ok=True, detail='marker written')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    wf_yaml = tmp_path / "custom.yaml"
    wf_yaml.write_text(
        "name: custom-test\n"
        "extends: default\n"
        "remove_steps: [build, verify, audit]\n"
        "insert_after:\n"
        "  package:\n"
        "    - id: mark\n"
        "      uses: custom_step_mod:MarkerStep\n"
        "      config:\n"
        "        msg: hello-custom\n"
        "    - id: echo_check\n"
        "      uses: shell\n"
        "      config:\n"
        "        cmd: 'test -f {workspace}/marker.txt && echo verified'\n",
        encoding="utf-8",
    )
    wf = load_workflow(wf_yaml)
    assert wf.step_ids() == ["package", "mark", "echo_check"]

    monkeypatch.setattr(
        "vidyagym.builder.steps.gate_package",
        lambda ws: GateResult(ok=True, detail="ok"),
    )
    pipe = StagedBuildPipeline(tmp_path, workflow=wf_yaml, log=lambda m: None)
    state = pipe.run("test custom")
    assert state.status == "passed"
    assert state.completed_stages == ["package", "mark", "echo_check"]
    assert (tmp_path / "marker.txt").read_text() == "hello-custom"
    assert "verified" in state.stage_details["echo_check"]
    assert issubclass(PipelineStep, object) and StepResult is not None


def test_timeout_graceful_gate_and_budget_rollover(tmp_path, monkeypatch):
    """P0.3: exit 124 invokes on_timeout() and unused budget rolls over into later steps."""
    monkeypatch.setattr("vidyagym.builder.pipeline._stop_all_host_instances", lambda: None)
    seen_budgets: list[tuple[str, float | None]] = []

    def fake_invoke(self, stage, prompt, *, max_budget_usd=None, timeout_s=None):
        seen_budgets.append((stage, max_budget_usd))
        if stage == "explore":
            # Timed out, yet wrote a partial assistant message and spent $0.50 of $10.00.
            run_log = tmp_path / ".vidyagym" / "build-runs" / "explore_to.jsonl"
            run_log.parent.mkdir(parents=True, exist_ok=True)
            run_log.write_text(
                json.dumps(
                    {
                        "type": "assistant",
                        "cost_usd": 0.50,
                        "message": {"content": [{"type": "text", "text": "Partial recon: Unity Mono."}]},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return 124
        if stage == "build":
            # Timed out, but package manifest is already valid -> BuildStep.on_timeout passes!
            pkg = tmp_path / "vidyagym-demo"
            pkg.mkdir(parents=True, exist_ok=True)
            (pkg / "vidyagym.yaml").write_text(
                "id: demo\nplatform: any\nport: 7777\ntasks:\n  main: demo task\n",
                encoding="utf-8",
            )
            return 124
        return 0

    monkeypatch.setattr(StagedBuildPipeline, "_invoke_agent", fake_invoke)
    monkeypatch.setattr(
        "vidyagym.builder.steps.gate_verify",
        lambda ws, **kw: GateResult(ok=True, detail="QUALIFIED"),
    )
    monkeypatch.setattr(
        "vidyagym.builder.steps.gate_package",
        lambda ws: GateResult(ok=True, detail="OK"),
    )

    pipe = StagedBuildPipeline(
        tmp_path,
        max_budget_usd=10.0,
        timeout_s=600.0,
        require_solvable=False,
        workflow="staged",
        log=lambda m: None,
    )
    state = pipe.run("build unity game")
    assert state.status == "passed"
    assert state.explore_summary == "Partial recon: Unity Mono."
    assert state.stage_cost_usd["explore"] == pytest.approx(0.50)
    # Explore took $0.50 out of $10, leaving $9.50; build gets a larger share than 0.45 * 10 = $4.50
    # because explore's unused budget rolled over.
    build_budget = dict(seen_budgets)["build"]
    assert build_budget is not None and build_budget > 4.50


def test_workspace_builder_sandbox_forwards_check_packages(tmp_path, monkeypatch):
    import inspect

    from vidyagym.builder.harnesses import get_harness
    from vidyagym.builder.sandbox.run import run_sandbox as real_run_sandbox
    from vidyagym.builder.workspace import WorkspaceBuilder

    sig = inspect.signature(real_run_sandbox)
    captured: dict[str, Any] = {}

    def fake_run_sandbox(workspace, **kwargs):
        # Validate every forwarded keyword against the real `run_sandbox` signature.
        sig.bind(workspace, **kwargs)
        captured.update(kwargs)
        return 0

    monkeypatch.setattr("vidyagym.builder.sandbox.run.run_sandbox", fake_run_sandbox)
    claude = get_harness("claude")
    wb = WorkspaceBuilder(tmp_path, harnesses=[claude])
    code = wb.launch(
        "claude",
        prompt="hi",
        interactive=False,
        sandbox=True,
        timeout_s=120.0,
        check_packages=False,
    )
    assert code == 0
    assert captured["check_packages"] is False
    assert captured["ask_user"] is False
    assert captured["harnesses"] == [claude]
    assert captured["timeout_s"] == 120.0


def test_cli_init_scaffolds_workspace_and_preserves_custom_workflow(tmp_path):
    ws = tmp_path / "my-game-ws"
    runner = CliRunner()

    # 1. `vidyagym init <dir>` creates notes/, AGENTS.md, CLAUDE.md, skills, and .vidyagym/workflow.yaml.
    res = runner.invoke(app, ["init", str(ws), "--harness", "claude", "--json"])
    assert res.exit_code == 0, res.stdout
    data = json.loads(res.stdout)
    wf_path = ws / ".vidyagym" / "workflow.yaml"
    assert wf_path.is_file()
    assert (ws / "notes" / "README.md").is_file()
    assert (ws / "AGENTS.md").is_file()
    assert (ws / "CLAUDE.md").is_file()
    assert data["workflow"] == "default"
    assert data["notes_dir"] == str(ws / "notes")
    assert data["steps"] == ["build", "audit", "verify", "package"]

    # 2. User edits `.vidyagym/workflow.yaml` (e.g. removes solve, adds custom shell step).
    wf_path.write_text(
        "name: edited-ws\n"
        "steps:\n"
        "  - id: package\n"
        "    uses: package\n"
        "  - id: smoke\n"
        "    uses: shell\n"
        "    config:\n"
        "      cmd: 'echo ok'\n",
        encoding="utf-8",
    )

    # 3. Re-running `vidyagym init` without `--workflow` refreshes skills/briefing and preserves user edits.
    res2 = runner.invoke(app, ["init", str(ws), "--harness", "claude", "--json"])
    assert res2.exit_code == 0, res2.stdout
    data2 = json.loads(res2.stdout)
    assert data2["workflow"] == "edited-ws"
    assert data2["steps"] == ["package", "smoke"]

    # 4. Pointing `vidyagym build --dir <ws> --staged --dry-run` picks up the workspace workflow automatically.
    dry = runner.invoke(
        app, ["build", "build demo", "--dir", str(ws), "--staged", "--dry-run", "--json"]
    )
    assert dry.exit_code == 0, dry.stdout
    dry_data = json.loads(dry.stdout)
    assert dry_data["workflow"] == "edited-ws"
    assert dry_data["stages"] == ["package", "smoke"]

    # 5. Passing an explicit `--workflow with-train` replaces `.vidyagym/workflow.yaml`.
    res3 = runner.invoke(
        app, ["init", str(ws), "--workflow", "with-train", "--harness", "claude", "--json"]
    )
    assert res3.exit_code == 0, res3.stdout
    data3 = json.loads(res3.stdout)
    assert data3["workflow"] == "with-train"
    assert data3["steps"][-1] == "train"


def test_pipeline_writes_workspace_and_per_run_workflow_snapshots(tmp_path, monkeypatch):
    monkeypatch.setattr("vidyagym.builder.pipeline._stop_all_host_instances", lambda: None)
    monkeypatch.setattr(
        "vidyagym.builder.steps.gate_package",
        lambda ws: GateResult(ok=True, detail="ok"),
    )
    wf_yaml = tmp_path / "mini.yaml"
    wf_yaml.write_text(
        "name: mini\nsteps:\n  - id: package\n    uses: package\n",
        encoding="utf-8",
    )
    pipe = StagedBuildPipeline(tmp_path, workflow=wf_yaml, log=lambda m: None)
    state = pipe.run("test snapshots")
    assert state.status == "passed"
    assert (tmp_path / ".vidyagym" / "workflow.yaml").is_file()
    run_snap = tmp_path / ".vidyagym" / "build-runs" / f"{state.run_id}.workflow.yaml"
    assert run_snap.is_file()
    assert "name: mini" in run_snap.read_text(encoding="utf-8")


def test_explore_on_timeout_requires_notes_or_summary(tmp_path):
    from vidyagym.builder.pipeline import PipelineState
    from vidyagym.builder.steps import AgentRunResult, ExploreStep, StepContext
    from vidyagym.builder.workflow import StepSpec, load_workflow

    step = ExploreStep()
    wf = load_workflow("default")
    spec = StepSpec(id="explore", uses="explore", uses_llm=True)

    def make_ctx(state: PipelineState) -> StepContext:
        return StepContext(
            workspace=tmp_path,
            state=state,
            step=spec,
            workflow=wf,
            require_solvable=True,
            prototypes=[],
            log=lambda m: None,
            _invoke_fn=lambda p, b, t: AgentRunResult(exit_code=0, elapsed_s=1.0),
            _remaining_budget_fn=lambda: None,
            _remaining_timeout_fn=lambda: None,
        )

    # Boilerplate notes/README.md + no summary => MUST fail on timeout AND on normal exit 0.
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "README.md").write_text("# Build Notes\n", encoding="utf-8")
    state_empty = PipelineState(run_id="t1", prompt="cs2", harness="claude")
    res_empty = step.on_timeout(
        make_ctx(state_empty), AgentRunResult(exit_code=124, elapsed_s=490.0)
    )
    assert not res_empty.ok
    assert "no notes" in res_empty.detail or "before writing any notes" in res_empty.detail

    # Normal exit 0 with empty/whitespace notes and no summary MUST also fail.
    (tmp_path / "notes" / "explore.md").write_text("   \n\t\n", encoding="utf-8")
    res_run_empty = step.run(make_ctx(PipelineState(run_id="t1b", prompt="cs2", harness="claude")))
    assert not res_run_empty.ok
    assert "neither notes/*.md nor an explore_summary" in res_run_empty.detail
    (tmp_path / "notes" / "explore.md").unlink()

    # Non-empty summary on timeout => passes with partial findings.
    state_summary = PipelineState(run_id="t2", prompt="cs2", harness="claude")
    res_summary = step.on_timeout(
        make_ctx(state_summary),
        AgentRunResult(exit_code=124, elapsed_s=490.0, summary="Found Source 2 native binary."),
    )
    assert res_summary.ok
    assert state_summary.explore_summary == "Found Source 2 native binary."

    # Actual notes/explore.md on timeout AND normal exit => passes.
    (tmp_path / "notes" / "explore.md").write_text("# Recon\nSource 2\n", encoding="utf-8")
    state_notes = PipelineState(run_id="t3", prompt="cs2", harness="claude")
    res_notes = step.on_timeout(
        make_ctx(state_notes), AgentRunResult(exit_code=124, elapsed_s=490.0)
    )
    assert res_notes.ok
    assert "notes/explore.md" in res_notes.detail
    res_run_notes = step.run(make_ctx(PipelineState(run_id="t3b", prompt="cs2", harness="claude")))
    assert res_run_notes.ok
    assert "notes/explore.md" in res_run_notes.detail


def test_explore_prompt_anti_stall_and_write_notes_first(tmp_path):
    prompt = build_stage_prompt("explore", "build cs2 aimbotz", workspace=tmp_path)
    assert "BEFORE launching the game" in prompt
    assert "never sleep >30s" in prompt
    assert "NEVER `grep -v` away `dlopen`/`error`/`failed`" in prompt
    assert "`<5%`" in prompt


def test_workspace_prepare_uses_active_harness_skill_dir(tmp_path):
    from vidyagym.builder.harnesses import ClaudeCodeHarness, CodexHarness
    from vidyagym.builder.workspace import WorkspaceBuilder

    claude_ws = tmp_path / "claude-only"
    WorkspaceBuilder(claude_ws, harnesses=[ClaudeCodeHarness()]).prepare(interactive=False)
    claude_agents = (claude_ws / "AGENTS.md").read_text(encoding="utf-8")
    assert ".claude/skills/build-learning-environment/SKILL.md" in claude_agents
    assert ".agents/skills/" not in claude_agents
    assert "never sleep >30s" in claude_agents

    mixed_ws = tmp_path / "mixed"
    WorkspaceBuilder(mixed_ws, harnesses=[ClaudeCodeHarness(), CodexHarness()]).prepare(
        interactive=False
    )
    mixed_agents = (mixed_ws / "AGENTS.md").read_text(encoding="utf-8")
    assert ".agents/skills/build-learning-environment/SKILL.md" in mixed_agents


def test_stop_instances_bare_handles_zero_one_and_many():
    from vidyagym.runtime.host.doctor import stop_instances

    class FakeRemote:
        def __init__(self, names: list[str]) -> None:
            self._names = names
            self.stopped: list[str] = []

        def instances(self) -> dict[str, list[dict[str, str]]]:
            return {"instances": [{"instance": n, "package": n.split("-")[0]} for n in self._names]}

        def stop(self, name: str) -> dict[str, str]:
            self.stopped.append(name)
            return {"stopped": name}

    # 0 running -> clean no-op
    r0 = FakeRemote([])
    assert stop_instances(r0, None, False) == []
    assert r0.stopped == []

    # 1 running -> stops the sole instance
    r1 = FakeRemote(["cs2-7777"])
    assert stop_instances(r1, None, False) == {"stopped": "cs2-7777"}
    assert r1.stopped == ["cs2-7777"]

    # >1 running -> asks to disambiguate
    r2 = FakeRemote(["cs2-7777", "balatro-7778"])
    with pytest.raises(ValueError, match="multiple instances running"):
        stop_instances(r2, None, False)
    assert r2.stopped == []


def test_manifest_rejects_excessive_timeouts(tmp_path):
    from pathlib import Path

    from vidyagym.package.manifest import ManifestError, load_manifest

    def write_yaml(extra: str) -> Path:
        pkg = tmp_path / f"pkg-{abs(hash(extra))}"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "vidyagym.yaml").write_text(
            "id: demo\nplatform: any\nport: 7777\ntasks:\n  main: demo\n" + extra,
            encoding="utf-8",
        )
        return pkg

    # Valid upper bounds pass.
    m = load_manifest(write_yaml("ready_timeout_s: 600\nreset_timeout_s: 300\nstep_timeout_s: 120\n"))
    assert m.reset_timeout_s == 300

    # Excessive reset_timeout_s (e.g. 600s) is rejected immediately.
    with pytest.raises(ManifestError, match="reset_timeout_s"):
        load_manifest(write_yaml("reset_timeout_s: 600\n"))
    with pytest.raises(ManifestError, match="ready_timeout_s"):
        load_manifest(write_yaml("ready_timeout_s: 900\n"))
    with pytest.raises(ManifestError, match="step_timeout_s"):
        load_manifest(write_yaml("step_timeout_s: 200\n"))


def test_gate_build_requires_live_bridge_check_when_launch_declared(tmp_path, monkeypatch):
    import subprocess

    from vidyagym.builder.steps import gate_build

    pkg = tmp_path / "vidyagym-demo"
    pkg.mkdir()
    (pkg / "vidyagym.yaml").write_text(
        "id: demo\nplatform: any\nport: 7777\nlaunch: ['python', 'bridge.py']\n"
        "ready_timeout_s: 60\nreset_timeout_s: 90\ntasks:\n  main: demo\n",
        encoding="utf-8",
    )

    monkeypatch.setattr("vidyagym.runtime.host.host", lambda: object())
    monkeypatch.setattr(
        "vidyagym.runtime.host.doctor.stop_instances",
        lambda remote, inst, all_=False: [],
    )

    seen_cmds: list[list[str]] = []

    def fake_run_fail(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, stdout="FAILED reset: timeout\n", stderr="")

    monkeypatch.setattr("vidyagym.builder.steps.subprocess.run", fake_run_fail)
    res_fail = gate_build(tmp_path)
    assert not res_fail.ok
    assert "bridge check demo" in res_fail.detail
    assert "FAILED reset: timeout" in res_fail.detail
    assert any(cmd[-3:] == ["bridge", "check", "demo"] for cmd in seen_cmds)

    def fake_run_ok(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="BRIDGE OK\n", stderr="")

    monkeypatch.setattr("vidyagym.builder.steps.subprocess.run", fake_run_ok)
    res_ok = gate_build(tmp_path)
    assert res_ok.ok
    assert "bridge check OK" in res_ok.detail


def test_bridge_checks_forwards_reset_timeout():
    from vidyagym.runtime.bridge.check import BridgeChecks

    seen: dict[str, Any] = {}

    class FakeClient:
        def reset(self, seed, options, *, timeout=None):
            seen["timeout"] = timeout
            return {"epoch": 1, "tick": 0, "fingerprint": "abc123", "state": {}}

    checks = BridgeChecks("127.0.0.1", 7777, reset_timeout_s=95.0, step_timeout_s=15.0)
    checks.client = FakeClient()  # type: ignore[assignment]
    reply = checks._reset()
    assert reply["epoch"] == 1
    assert seen["timeout"] == 95.0


def test_prompts_require_live_bridge_check_and_payload_inspection(tmp_path):
    build_prompt = build_stage_prompt("build", "build cs2", workspace=tmp_path)
    assert "Timebox live probing to 3–5 minutes max" in build_prompt
    assert "BRIDGE OK" in build_prompt
    assert "inspect one real live sample" in build_prompt
    assert "never inflate `reset_timeout_s`" in build_prompt

    repair_prompt = build_stage_prompt(
        "verify_structural", "build cs2", workspace=tmp_path, diagnosis="reset timed out"
    )
    assert "Never hand back a blind, unverified edit" in repair_prompt
    assert "vidyagym bridge check" in repair_prompt
    assert "BRIDGE OK" in repair_prompt


def test_repair_share_pool_excludes_spent_main_step_share(tmp_path):
    pipe = StagedBuildPipeline(tmp_path, require_solvable=True, log=lambda m: None)
    steps = pipe.workflow_spec.steps
    build_idx = next(i for i, s in enumerate(steps) if s.id == "build")
    build_main = steps[build_idx].timeout_share
    assert build_main > 0
    full_pool = pipe._remaining_shares(steps, build_idx, ["explore"], attr="timeout_share")
    repair_pool = pipe._remaining_shares(
        steps, build_idx, ["explore"], attr="timeout_share", in_repair=True
    )
    assert repair_pool == pytest.approx(full_pool - build_main)
    assert steps[build_idx].repair is not None
    assert steps[build_idx].repair.max_attempts == 2


def test_bridge_connection_waits_for_already_booting_instance(monkeypatch):
    from vidyagym.runtime.bridge import connection as conn_mod
    from vidyagym.runtime.specs import BridgeSpec

    calls: list[str] = []

    class FakeClient:
        def __init__(self, host, port):
            self.host, self.port = host, port
            self.connected = False

        def try_connect(self):
            calls.append("try_connect")
            return False

        def connect(self, timeout, alive=None):
            calls.append(f"connect:{timeout}:{alive() if alive else None}")
            self.connected = True

        def hello(self):
            calls.append("hello")
            return {"game": "cs2", "capabilities": {}}

        def close(self):
            self.connected = False

    class FakeOps:
        def is_running(self, port: int) -> bool:
            return port == 7777

        def launch(self, options):
            raise AssertionError("must not call launch() when instance is already booting")

        def capture(self, options):
            raise NotImplementedError

    monkeypatch.setattr(conn_mod, "BridgeClient", FakeClient)
    spec = BridgeSpec(
        id="cs2",
        port=7777,
        ready_timeout_s=30.0,
        reset_timeout_s=30.0,
        step_timeout_s=10.0,
        frame=(128, 128),
    )
    conn = conn_mod.BridgeConnection.open(spec, FakeOps(), attach="auto")
    assert conn.game is None
    assert calls == ["try_connect", "connect:30.0:True", "hello"]


def test_reconcile_launch_slot_preserves_healthy_running_state(tmp_path, monkeypatch):
    import json
    from vidyagym.runtime.launch import game as game_mod
    from vidyagym.runtime.launch.run import RUNNING, RunTransaction

    monkeypatch.setattr(game_mod, "games_dir", lambda: tmp_path)
    pidfile = game_mod.state_file("cs2", 7777, "pid")
    pidfile.write_text("424242\n", encoding="utf-8")
    run_path = game_mod.state_file("cs2", 7777, "run.json")
    run = RunTransaction.create(
        run_path, adapter_id="cs2", port=7777, method="native", command=["cs2"], log=tmp_path / "l.log"
    )
    run.update(RUNNING, pid=424242)

    monkeypatch.setattr(game_mod, "_running", lambda pid: pid == 424242)
    monkeypatch.setattr(game_mod, "_process_state", lambda _pid: "S")

    with pytest.raises(game_mod.LaunchError, match="already running"):
        game_mod._reconcile_launch_slot("cs2", 7777)

    saved = json.loads(run_path.read_text(encoding="utf-8"))
    assert saved["state"] == RUNNING


def test_solve_prompt_instructs_warm_game_reuse(tmp_path):
    solve_prompt = build_stage_prompt("solve", "build cs2", environment="cs2/aimbotz", workspace=tmp_path)
    assert "Keep the game warm" in solve_prompt
    assert "vidyagym host launch" in solve_prompt
    assert "env.reset()" in solve_prompt
    assert "--episodes 1" in solve_prompt


@pytest.mark.parametrize(
    ("terminated", "truncated", "reason", "info_success", "expected"),
    [
        (True, False, "goal", True, True),
        (False, True, "time_limit", True, True),
        (False, True, "time_limit", False, False),
        (False, True, "adapter_error", True, False),
        (False, True, "step_timeout", True, False),
        (False, True, "timing", True, False),
    ],
)
def test_rollout_and_record_handle_time_limit_success_edge_cases(
    tmp_path, terminated, truncated, reason, info_success, expected
):
    import json
    from types import SimpleNamespace
    import gymnasium as gym
    import numpy as np
    from vidyagym.gym.rollout import Rollout
    from vidyagym.gym.timing import Timing
    from vidyagym.gym.wrappers import Record
    from vidyagym.schemas import CapabilitySet

    class OneStepEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Dict(
                {
                    "pixels": gym.spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8),
                    "state": gym.spaces.Box(0.0, 10.0, shape=(1,), dtype=np.float32),
                }
            )
            self.action_space = gym.spaces.Discrete(2)
            self.timing_config = Timing(step_hz=10.0, until="period")
            self.capabilities = CapabilitySet()
            self.task = SimpleNamespace(max_steps=1)

        def reset(self, *, seed=None, options=None):
            return {"pixels": np.zeros((4, 4, 3), dtype=np.uint8), "state": np.zeros((1,), dtype=np.float32)}, {}

        def step(self, action):
            info = {"success": info_success}
            if terminated:
                info["terminal_reason"] = reason
            if truncated:
                info["truncation_reason"] = reason
            return (
                {"pixels": np.zeros((4, 4, 3), dtype=np.uint8), "state": np.ones((1,), dtype=np.float32)},
                1.0,
                terminated,
                truncated,
                info,
            )

    rec_dir = tmp_path / "runs"
    env = Record(
        OneStepEnv(),
        directory=rec_dir,
        environment="demo/timed",
        recorded_by="vidyagym play",
        frames=False,
    )
    ep = Rollout(env).run(lambda: 0, seed=0, cap=5)
    assert ep.success is expected
    assert env.saved
    payload = json.loads(env.saved[-1].read_text(encoding="utf-8"))
    assert payload["success"] is expected


def test_has_verified_winning_run_detects_json_recordings_and_rejects_broken_index(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace
    from vidyagym.builder.steps import has_verified_winning_run
    from vidyagym.gym.traces import verify as verify_mod

    runs_dir = tmp_path / "evidence" / "runs"
    runs_dir.mkdir(parents=True)
    win_file = runs_dir / "cs2-aimbotz-seed0.json"
    win_file.write_text(
        json.dumps(
            {
                "environment": "cs2/aimbotz",
                "success": True,
                "recorded_by": "vidyagym play",
                "trace": [],
            }
        ),
        encoding="utf-8",
    )
    (runs_dir / "index.jsonl").write_text(
        json.dumps({"file": win_file.name, "environment": "cs2/aimbotz"}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        verify_mod,
        "verify_trace",
        lambda path, frames=False: SimpleNamespace(passed=True),
    )
    assert has_verified_winning_run(tmp_path) is True

    # Non-winning run returns False
    win_file.write_text(
        json.dumps(
            {
                "environment": "cs2/aimbotz",
                "success": False,
                "recorded_by": "vidyagym play",
                "trace": [],
            }
        ),
        encoding="utf-8",
    )
    assert has_verified_winning_run(tmp_path) is False


def test_package_clean_content_verifies_evidence_frames_and_rejects_fakes(tmp_path):
    import json
    import numpy as np
    from vidyagym.checks import Fail
    from vidyagym.gym.frames import frame_digest
    from vidyagym.integrity import sha256_file
    from vidyagym.package.check import PackageChecks

    runs = tmp_path / "evidence" / "runs"
    runs.mkdir(parents=True)

    # 1. Valid trace + matching .frames.npz + valid index.jsonl SHA-256 passes
    frame = np.full((8, 8, 3), 42, dtype=np.uint8)
    digest = str(frame_digest(frame, length=16))
    trace_file = runs / "cs2-aimbotz-seed0.json"
    trace_file.write_text(
        json.dumps(
            {
                "environment": "cs2/aimbotz",
                "trace": [
                    {"type": "header", "environment": "cs2/aimbotz"},
                    {"type": "reset", "frame": digest},
                ],
            }
        ),
        encoding="utf-8",
    )
    np.savez_compressed(runs / "cs2-aimbotz-seed0.frames.npz", **{digest: frame})
    (runs / "index.jsonl").write_text(
        json.dumps(
            {
                "file": trace_file.name,
                "environment": "cs2/aimbotz",
                "sha256": sha256_file(trace_file),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    checks = PackageChecks(tmp_path, require_qualification=False)
    assert "3 files scanned" in checks.clean_content()

    # 2. Tampered pixel array under the same hash key is rejected
    bad_frame = np.full((8, 8, 3), 99, dtype=np.uint8)
    np.savez_compressed(runs / "cs2-aimbotz-seed0.frames.npz", **{digest: bad_frame})
    with pytest.raises(Fail, match="digest mismatch"):
        checks.clean_content()

    # 3. Orphan / disguised non-npz blob named *.frames.npz is rejected
    (runs / "cs2-aimbotz-seed0.frames.npz").unlink()
    (runs / "fake.frames.npz").write_bytes(b"not-a-real-npz")
    with pytest.raises(Fail, match="orphan .frames.npz"):
        checks.clean_content()


def test_claude_harness_passes_resume_flag_and_non_resumable_ignores_it(tmp_path):
    from vidyagym.builder.harnesses import get_harness
    from vidyagym.builder.workspace import WorkspaceBuilder

    claude = get_harness("claude")
    codex = get_harness("codex")
    assert claude.supports_resume is True
    assert codex.supports_resume is False

    wb = WorkspaceBuilder(tmp_path, harnesses=[claude, codex])
    cmd_claude = wb.command(
        "claude",
        prompt="continue fixing reset",
        interactive=False,
        resume_session_id="sess-1234",
    )
    assert "--resume" in cmd_claude
    assert cmd_claude[cmd_claude.index("--resume") + 1] == "sess-1234"

    cmd_codex = wb.command(
        "codex",
        prompt="continue fixing reset",
        interactive=False,
        resume_session_id="sess-1234",
    )
    assert "--resume" not in cmd_codex


def test_shared_agent_session_resumed_across_steps_repairs_and_fresh_audit(tmp_path, monkeypatch):
    monkeypatch.setattr("vidyagym.builder.pipeline._stop_all_host_instances", lambda: None)
    invocations: list[tuple[str, str | None, str]] = []
    verify_calls = 0

    def fake_invoke(
        self,
        stage,
        prompt,
        *,
        max_budget_usd=None,
        timeout_s=None,
        resume_session_id=None,
    ):
        invocations.append((stage, resume_session_id, prompt))
        runs_dir = tmp_path / ".vidyagym" / "build-runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        idx = len(invocations)
        sid = "audit-fresh-999" if stage == "audit" else "builder-sess-001"
        (runs_dir / f"turn-{idx}.jsonl").write_text(
            json.dumps(
                {
                    "type": "result",
                    "session_id": sid,
                    "result": f"done {stage}",
                    "total_cost_usd": 0.10,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        if stage == "build":
            pkg = tmp_path / "vidyagym-demo"
            pkg.mkdir(parents=True, exist_ok=True)
            (pkg / "vidyagym.yaml").write_text(
                "id: demo\nplatform: any\nport: 7777\ntasks:\n  main: demo task\n",
                encoding="utf-8",
            )
        return 0

    def fake_verify(workspace, *, require_solvable=True, episodes=5, validity=True, on_progress=None):
        nonlocal verify_calls
        verify_calls += 1
        if verify_calls == 1:
            return GateResult(
                ok=False,
                detail="demo/main failed checks: reset",
                route_to="build",
                failed_checks=("reset",),
                diagnosis="reset: player not at start spot",
            )
        return GateResult(ok=True, detail="demo/main QUALIFIED")

    monkeypatch.setattr(StagedBuildPipeline, "_invoke_agent", fake_invoke)
    monkeypatch.setattr("vidyagym.builder.steps.gate_verify", fake_verify)
    monkeypatch.setattr(
        "vidyagym.builder.steps.gate_package",
        lambda ws: GateResult(ok=True, detail="vidyagym-demo: package check OK"),
    )

    pipe = StagedBuildPipeline(tmp_path, workflow="default", max_repairs=2, log=lambda m: None)
    state = pipe.run("build demo aimbotz")
    assert state.status == "passed"
    assert state.session_id == "builder-sess-001"
    assert [(stage, sid) for stage, sid, _ in invocations] == [
        ("build", None),
        ("audit", None),
        ("verify", "builder-sess-001"),
    ]
    # Build used unified single-session prompt (explore + build + smoke test), repair used concise resumed prompt.
    assert "BUILD ENVIRONMENT" in invocations[0][2]
    assert "vidyagym run" in invocations[0][2]
    assert "policies/baseline.py" not in invocations[0][2]
    assert "INDEPENDENT CODE & ENVIRONMENT REVIEW" in invocations[1][2]
    assert "Fix the root cause in this same session" in invocations[2][2]
    assert "Do NOT run `vidyagym qualify` inside repair" in invocations[2][2]


def test_bridge_checks_enforces_start_matches_single_shot_seq_events_and_pacing():
    from vidyagym.checks import Fail
    from vidyagym.runtime.bridge.check import BridgeChecks

    # 1. start_matches failure caught immediately on _reset()
    class _ResetClient:
        def reset(self, seed, options, *, timeout=None):
            return {"epoch": 1, "tick": 0, "fingerprint": "abc", "state": {"x": -1200.0}}

    chk = BridgeChecks(
        "127.0.0.1",
        7777,
        start_matches=lambda s: True if s["x"] > 0 else "player stuck at T-spawn",
    )
    chk.client = _ResetClient()  # type: ignore[assignment]
    with pytest.raises(Fail, match="player stuck at T-spawn"):
        chk._reset()

    # 2. Single-shot stale action_seq caught under until="period" + step_hz
    class _StaleSeqClient:
        def act(self, seq, value):
            return None

        def observe(self):
            return {"epoch": 1, "seq": 0, "state": {}, "events": []}, 1.0

    chk_stale = BridgeChecks(
        "127.0.0.1",
        7777,
        action={"fire": 1},
        steps=3,
        until="period",
        step_hz=200.0,
    )
    chk_stale.capabilities = CapabilitySet()
    chk_stale.epoch = 1
    chk_stale.reset_t = 0.0
    chk_stale.client = _StaleSeqClient()  # type: ignore[assignment]
    with pytest.raises(Fail, match="after act 1:"):
        chk_stale.stepping()

    # 3. Event timestamp outside (prev_t, obs_t] caught immediately
    class _BadEventClient:
        def __init__(self):
            self.seq = -1

        def act(self, seq, value):
            self.seq = seq

        def observe(self):
            import time

            now_t = time.perf_counter()
            # Event claims age_ms=5000ms (5s old!), outside the 5ms step window.
            return {
                "epoch": 1,
                "seq": self.seq,
                "state": {},
                "events": [{"seq": 1, "kind": "damage", "age_ms": 5000.0}],
            }, now_t

    chk_ev = BridgeChecks(
        "127.0.0.1",
        7777,
        action={"fire": 1},
        steps=2,
        until="period",
        step_hz=200.0,
    )
    chk_ev.capabilities = CapabilitySet()
    chk_ev.epoch = 1
    chk_ev.client = _BadEventClient()  # type: ignore[assignment]
    with pytest.raises(Fail, match="outside this step"):
        chk_ev.stepping()

    # 4. Slow act+observe exceeding step_hz period fails pacing check
    class _SlowClient:
        def __init__(self):
            self.seq = -1

        def act(self, seq, value):
            import time

            time.sleep(0.03)
            self.seq = seq

        def observe(self):
            import time

            return {"epoch": 1, "seq": self.seq, "state": {}, "events": []}, time.perf_counter()

    chk_slow = BridgeChecks(
        "127.0.0.1",
        7777,
        action={"fire": 1},
        steps=4,
        until="period",
        step_hz=100.0,  # 10ms period, but act() sleeps 30ms
    )
    chk_slow.capabilities = CapabilitySet()
    chk_slow.epoch = 1
    chk_slow.client = _SlowClient()  # type: ignore[assignment]
    with pytest.raises(Fail, match="missed the 10 ms period at step_hz=100"):
        chk_slow.stepping()


def test_gate_verify_reuses_structural_report_when_fingerprints_match_and_invalidates_on_edit(
    tmp_path, monkeypatch
):
    import subprocess
    from pathlib import Path
    from vidyagym.builder.steps import _structural_cache_path, gate_verify
    from vidyagym.checks import report_json
    from vidyagym.package.bundle import EnvBundle
    from vidyagym.schemas import QualificationReport

    pkg = tmp_path / "vidyagym-demo"
    (pkg / "src" / "vidyagym_demo").mkdir(parents=True)
    (pkg / "vidyagym.yaml").write_text(
        "id: demo\nplatform: any\nport: 7777\ntasks:\n  main: demo\n",
        encoding="utf-8",
    )
    (pkg / "src" / "vidyagym_demo" / "tasks.py").write_text("X = 1\n", encoding="utf-8")

    identity = EnvBundle.load(pkg).qualification_identity()
    structural_path = _structural_cache_path(tmp_path, "demo", "main")
    structural_path.parent.mkdir(parents=True, exist_ok=True)
    structural_report = QualificationReport(
        adapter_id="demo",
        task="main",
        checks=[
            CheckResult(name="reset", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED),
            CheckResult(name="action_effect", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED),
            CheckResult(name="game_untouched", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED),
        ],
        capabilities=CapabilitySet(),
        identity=identity,
    )
    structural_path.write_text(
        json.dumps(report_json(structural_report), indent=2, default=str),
        encoding="utf-8",
    )

    monkeypatch.setattr("vidyagym.runtime.host.host", lambda: object())
    monkeypatch.setattr(
        "vidyagym.runtime.host.doctor.stop_instances",
        lambda remote, inst, all_=False: [],
    )
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("--output") + 1])
        cur_id = EnvBundle.load(pkg).qualification_identity()
        delta = QualificationReport(
            adapter_id="demo",
            task="main",
            checks=[
                CheckResult(name="random_signal", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED),
                CheckResult(name="agent_runs", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED),
                CheckResult(name="game_untouched", status=CheckStatus.PASSED, tier=CheckTier.REQUIRED),
            ],
            capabilities=CapabilitySet(),
            identity=cur_id,
        )
        out_path.write_text(
            json.dumps(report_json(delta), indent=2, default=str),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="QUALIFIED\n", stderr="")

    monkeypatch.setattr("vidyagym.builder.steps.subprocess.run", fake_run)

    # 1. Fingerprints match -> runs validity-only delta and merges all checks into final report!
    res = gate_verify(tmp_path, validity=True, require_solvable=True)
    assert res.ok
    assert "--only" in seen_cmds[0]
    final_path = pkg / "evidence" / "qualification" / "main.json"
    merged = json.loads(final_path.read_text(encoding="utf-8"))
    check_names = [c["name"] for c in merged["checks"]]
    assert "reset" in check_names
    assert "action_effect" in check_names
    assert "random_signal" in check_names
    assert "agent_runs" in check_names
    assert check_names.count("game_untouched") == 1

    # 2. Editing a package source file invalidates source_fingerprint -> runs full qualify (no --only)!
    (pkg / "src" / "vidyagym_demo" / "tasks.py").write_text("X = 2\n", encoding="utf-8")
    res2 = gate_verify(tmp_path, validity=True, require_solvable=True)
    assert res2.ok
    assert "--only" not in seen_cmds[1]


def test_vidya_env_propagates_success_on_time_limit_truncation():
    class TimedSuccessTask(CounterTask):
        max_steps = 3

        def evaluate(self, transition: Transition) -> TaskResult:
            # Never sets terminated=True; leaves episode end to max_steps truncation.
            return TaskResult(
                reward_terms={"hit": 1.0},
                terminated=False,
                progress=1.0,
                success=True,
            )

    cfg = AdapterConfig(game="dummy", task="timed", timing=TIMING)
    env = VidyaEnv(DummyAdapter(cfg), TimedSuccessTask(target=10), cfg, capabilities=CAPABILITIES)
    env.reset(seed=0)
    last_info: dict[str, Any] = {}
    terminated = truncated = False
    for _ in range(3):
        _, _, terminated, truncated, last_info = env.step(1)
    assert not terminated
    assert truncated
    assert last_info["truncation_reason"] == "time_limit"
    assert last_info["success"] is True


def test_build_step_skips_duplicate_cold_bridge_check_before_verify(tmp_path):
    from vidyagym.builder.pipeline import PipelineState
    from vidyagym.builder.steps import BuildStep, StepContext
    from vidyagym.builder.workflow import load_workflow

    wf_default = load_workflow("default")
    ctx_default = StepContext(
        workspace=tmp_path,
        state=PipelineState(run_id="r1", prompt="p", harness="claude"),
        step=wf_default.get_step("build"),  # type: ignore[arg-type]
        workflow=wf_default,
        require_solvable=True,
        prototypes=[],
        log=lambda m: None,
        _invoke_fn=lambda p, b, t: None,  # type: ignore[arg-type,return-value]
        _remaining_budget_fn=lambda: None,
        _remaining_timeout_fn=lambda: None,
    )
    assert BuildStep.should_check_bridge(ctx_default) is False


def test_steam_environment_adds_linux_steam_runtime_libs(tmp_path, monkeypatch):
    from vidyagym.runtime.launch import game as game_mod
    from vidyagym.runtime.launch.launchers import NativeLauncher, ProtonLauncher
    from vidyagym.runtime.specs import LaunchSpec
    from vidyagym.schemas import Platform

    steam_root = tmp_path / "Steam"
    (steam_root / "ubuntu12_64").mkdir(parents=True)
    (steam_root / "linux64").mkdir(parents=True)
    game_dir = steam_root / "steamapps" / "common" / "SomeGame"
    game_dir.mkdir(parents=True)
    spec = LaunchSpec(
        id="somegame",
        root=tmp_path,
        platform=Platform.LINUX,
        steam_app=730,
        command=("./run",),
        window=(1280, 720),
        port=7777,
        game_dirs=(game_dir,),
        game_writes=(),
        settings_dirs=(),
        fps_cap_args=None,
        ready_timeout_s=60.0,
    )
    monkeypatch.setattr(game_mod, "host_os", lambda: Platform.LINUX)

    env = game_mod.steam_environment(
        spec,
        NativeLauncher(),
        game_dir=game_dir,
        base_env={"LD_LIBRARY_PATH": "/custom/game/lib"},
    )
    assert env["SteamAppId"] == "730"
    assert env["LD_LIBRARY_PATH"].split(":") == [
        "/custom/game/lib",
        str((steam_root / "ubuntu12_64").resolve()),
        str((steam_root / "linux64").resolve()),
    ]
    # Proton launches must not inject host Linux Steam libs into LD_LIBRARY_PATH.
    penv = game_mod.steam_environment(spec, ProtonLauncher(), game_dir=game_dir, base_env={})
    assert "LD_LIBRARY_PATH" not in penv
    assert penv["GAMEID"] == "umu-730"


def test_install_skips_stop_leftovers_for_pure_task_edits_and_restarts_on_bridge_change(tmp_path):
    from vidyagym.package.fingerprints import source_fingerprint
    from vidyagym.package.install import _install_requires_game_restart
    from vidyagym.package.manifest import load_manifest
    from vidyagym.package.receipt import InstallReceipt, ReceiptGame, ReceiptSource

    pkg = tmp_path / "vidyagym-demo"
    (pkg / "bridge").mkdir(parents=True)
    (pkg / "src" / "vidyagym_demo").mkdir(parents=True)
    (pkg / "bridge" / "srv.py").write_text("V = 1\n", encoding="utf-8")
    (pkg / "src" / "vidyagym_demo" / "tasks.py").write_text("T = 1\n", encoding="utf-8")
    (pkg / "vidyagym.yaml").write_text(
        "id: demo\n"
        "platform: any\n"
        "port: 7777\n"
        "launch: ['{python}', 'bridge/srv.py', '--port', '{port}']\n"
        "timing: {step_hz: 4, until: period}\n"
        "tasks: {play: Play}\n",
        encoding="utf-8",
    )
    manifest = load_manifest(pkg)
    fp1 = source_fingerprint(pkg)
    prev = InstallReceipt(
        adapter_id="demo",
        install_id="i1",
        generation=1,
        state="committed",
        created_at="2026-01-01T00:00:00+0000",
        installed_at="2026-01-01T00:00:00+0000",
        manifest_snapshot=manifest.model_dump(mode="json", by_alias=True),
        source_identity=ReceiptSource(fingerprint=fp1, display_path=str(pkg)),
        game_identity=ReceiptGame(root=None, fingerprint=None),
        id="demo",
        source=str(pkg),
        manifest=str(pkg / "vidyagym.yaml"),
        launcher="native",
    )

    # First install (no previous) or preflight needed -> must restart.
    assert _install_requires_game_restart(manifest, [], None, fp1) is True
    assert _install_requires_game_restart(manifest, [], prev, fp1, needs_preflight=True) is True

    # Editing tasks.py and timing.step_hz only -> keep warm game running!
    (pkg / "src" / "vidyagym_demo" / "tasks.py").write_text("T = 2\n", encoding="utf-8")
    (pkg / "vidyagym.yaml").write_text(
        "id: demo\n"
        "platform: any\n"
        "port: 7777\n"
        "launch: ['{python}', 'bridge/srv.py', '--port', '{port}']\n"
        "timing: {step_hz: 2, until: period}\n"
        "tasks: {play: Play}\n",
        encoding="utf-8",
    )
    manifest2 = load_manifest(pkg)
    fp2 = source_fingerprint(pkg)
    assert _install_requires_game_restart(manifest2, [], prev, fp2) is False

    # Editing bridge/srv.py -> must restart!
    (pkg / "bridge" / "srv.py").write_text("V = 2\n", encoding="utf-8")
    fp3 = source_fingerprint(pkg)
    assert _install_requires_game_restart(manifest2, [], prev, fp3) is True


def test_build_step_on_timeout_enforces_live_bridge_check(tmp_path, monkeypatch):
    from vidyagym.builder import steps as steps_mod
    from vidyagym.builder.pipeline import PipelineState
    from vidyagym.builder.steps import AgentRunResult, BuildStep, GateResult, StepContext
    from vidyagym.builder.workflow import load_workflow

    seen_check_bridge: list[bool] = []

    def fake_gate_build(ws, *, check_bridge=False, on_progress=None):
        seen_check_bridge.append(check_bridge)
        return GateResult(ok=False, detail="bridge check failed: bots did not spawn")

    monkeypatch.setattr(steps_mod, "gate_build", fake_gate_build)
    wf = load_workflow("default")
    ctx = StepContext(
        workspace=tmp_path,
        state=PipelineState(run_id="r1", prompt="p", harness="claude", session_id="sid-1"),
        step=wf.get_step("build"),  # type: ignore[arg-type]
        workflow=wf,
        require_solvable=True,
        prototypes=[],
        log=lambda m: None,
        _invoke_fn=lambda p, b, t: None,  # type: ignore[arg-type,return-value]
        _remaining_budget_fn=lambda: None,
        _remaining_timeout_fn=lambda: None,
    )
    res = BuildStep().on_timeout(ctx, AgentRunResult(exit_code=124, elapsed_s=2310.0))
    assert seen_check_bridge == [True]
    assert res.ok is False
    assert res.repair_prompt is not None


def test_pipeline_repair_timeout_fairly_split_and_reserves_verify_buffer(tmp_path, monkeypatch):
    from vidyagym.builder import pipeline as pipeline_mod
    from vidyagym.builder import steps as steps_mod
    from vidyagym.builder.pipeline import StagedBuildPipeline
    from vidyagym.builder.steps import GateResult

    seen_timeouts: list[tuple[str, float | None]] = []

    def fake_invoke(self, stage, prompt, *, max_budget_usd=None, timeout_s=None, resume_session_id=None):
        seen_timeouts.append((stage, timeout_s))
        return 0

    monkeypatch.setattr(StagedBuildPipeline, "_invoke_agent", fake_invoke)
    monkeypatch.setattr(pipeline_mod, "_stop_all_host_instances", lambda: None)
    monkeypatch.setattr(steps_mod, "gate_build", lambda *a, **kw: GateResult(ok=True, detail="ok"))
    monkeypatch.setattr(
        steps_mod,
        "gate_verify",
        lambda *a, **kw: GateResult(
            ok=False,
            detail="failed reset",
            diagnosis="failed reset",
            failed_checks=("reset",),
        ),
    )

    pipe = StagedBuildPipeline(
        tmp_path,
        workflow="default",
        max_repairs=3,
        timeout_s=1000.0,
        sandbox=False,
    )
    state = pipe.run("test goal")
    assert state.status == "failed"
    verify_timeouts = [t for stage, t in seen_timeouts if stage == "verify"]
    assert len(verify_timeouts) == 3
    # Per-phase reservation: build reserves wall-clock buffer for audit + verify; verify (last LLM step) uses remaining budget.
    build_timeouts = [t for stage, t in seen_timeouts if stage == "build"]
    assert build_timeouts and build_timeouts[0] is not None and 400.0 <= build_timeouts[0] <= 700.0
    for t in verify_timeouts:
        assert t is not None and t > 0.0
    assert verify_timeouts[0] <= verify_timeouts[-1]


def test_check_suite_fail_fast_stage_skips_sibling_checks_on_required_failure():
    from vidyagym.checks import CheckSuite, check

    called: list[str] = []

    class Suite(CheckSuite):
        fail_fast_stages = frozenset({"api"})

        @check("api", tier=CheckTier.REQUIRED)
        def first_req(self) -> None:
            called.append("first_req")
            raise AssertionError("broken reset")

        @check("api", tier=CheckTier.ADVISORY)
        def second_adv(self) -> None:
            called.append("second_adv")

        @check("api", tier=CheckTier.REQUIRED)
        def third_req(self) -> None:
            called.append("third_req")

    report = Suite().run()
    by_name = {c.name: c for c in report.checks}
    assert called == ["first_req"]
    assert by_name["first_req"].status == CheckStatus.FAILED
    assert by_name["second_adv"].status == CheckStatus.SKIPPED
    assert by_name["third_req"].status == CheckStatus.SKIPPED


def test_format_calibration_reports_written_host_override_path():
    from vidyagym.gym.calibrate import format_calibration

    lines = format_calibration(
        {
            "sources": ["defaults", "manifest"],
            "measured": {
                "get_obs_p95_ms": 98.2,
                "observes": 32,
                "send_control_p95_ms": 0.6,
                "frame_age_p95_ms": 12.0,
            },
            "suggestion": {"fits": False, "declared_step_hz": 4, "suggested_step_hz": 2},
            "written": "/home/user/.vidyagym/timing.yaml",
        }
    )
    assert any("SUGGEST: step_hz 2" in line for line in lines)
    assert any("WROTE: /home/user/.vidyagym/timing.yaml" in line for line in lines)








