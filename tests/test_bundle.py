"""Tests for `vidyagym.make` / `VidyaEnv` bundle integration, scoped mod lifecycle,
creation traces, and qualification identity."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

import vidyagym
from vidyagym.checks import Checklist as RawChecklist
from vidyagym.cli import app
from vidyagym.gym.qualification.runner import Qualification
from vidyagym.ownership import (
    BUILD_JOURNAL_ENV,
    BUILD_RUN_ENV,
    create_journal,
)
from vidyagym.package.bundle import EnvBundle, bundle
from vidyagym.package.check import check_package
from vidyagym.package.install import finalize_build_run
from vidyagym.package.manifest import qualification_path
from vidyagym.package.scaffold import scaffold
from vidyagym.schemas import BundleSnapshot


def _make_fake_game_and_bundle(
    tmp_path: Path,
    adapter_id: str = "fakebundle",
    *,
    in_memory_adapter: bool = False,
) -> tuple[Path, Path]:
    """Create a fake game directory + scaffolded package with build, install, and launch."""

    game_dir = tmp_path / "FakeGame"
    (game_dir / "mods").mkdir(parents=True)
    runner = game_dir / "run_game.py"
    runner.write_text(
        textwrap.dedent(
            """\
            import signal, sys, time
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                time.sleep(0.05)
            """
        ),
        encoding="utf-8",
    )

    pkg_dir = tmp_path / f"vidyagym-{adapter_id}"
    scaffold(
        adapter_id,
        pkg_dir,
        platform="any",
        port=18765,
        task="arena",
        display_name="Fake Bundle Game",
    )
    (pkg_dir / "bridge" / "make_mod.py").write_text(
        textwrap.dedent(
            """\
            from pathlib import Path
            out = Path("bridge/dist")
            out.mkdir(parents=True, exist_ok=True)
            (out / "vidyagym_bridge.mod").write_bytes(b"bridge-v1")
            """
        ),
        encoding="utf-8",
    )
    manifest_yaml = pkg_dir / "vidyagym.yaml"
    manifest_yaml.write_text(
        textwrap.dedent(
            f"""\
            id: {adapter_id}
            display_name: Fake Bundle Game
            platform: any
            game_dir:
              - {json.dumps(str(game_dir))}
            port: 18765
            build:
              - python3
              - bridge/make_mod.py
            install:
              - from: bridge/dist/vidyagym_bridge.mod
                to: mods
            launch:
              - "{{python}}"
              - "{{game_dir}}/run_game.py"
              - "{{port}}"
            ready_timeout_s: 2.0
            tasks:
              arena: Beat the fake arena.
            """
        ),
        encoding="utf-8",
    )
    if in_memory_adapter:
        module_dir = pkg_dir / "src" / f"vidyagym_{adapter_id}"
        (module_dir / "plugin.py").write_text(
            textwrap.dedent(
                """\
                from pathlib import Path
                import gymnasium as gym
                import numpy as np
                from vidyagym.package.plugin import plugin_from_manifest
                from vidyagym.schemas import Observed, ResetResult
                from .tasks import TASKS

                MANIFEST = Path(__file__).resolve().parents[2] / "vidyagym.yaml"
                OBSERVATION_SPACE = gym.spaces.Dict(
                    {
                        "pixels": gym.spaces.Box(0, 255, shape=(16, 16, 3), dtype=np.uint8),
                        "state": gym.spaces.Dict(
                            {"x": gym.spaces.Box(-np.inf, np.inf, shape=(), dtype=np.float32)}
                        ),
                    }
                )
                ACTION_SPACE = gym.spaces.Dict({"move": gym.spaces.Discrete(3)})

                class _FakeAdapter:
                    observation_space = OBSERVATION_SPACE
                    action_space = ACTION_SPACE

                    def __init__(self, config):
                        self.config = config
                        self.seq = -1

                    def reset(self, seed=None, options=None):
                        if (options or {}).get("fail_reset"):
                            raise RuntimeError("simulated reset failure")
                        self.seq = -1
                        obs = {
                            "pixels": np.zeros((16, 16, 3), dtype=np.uint8),
                            "state": {"x": np.float32(0.0)},
                        }
                        return ResetResult(observation=obs, epoch=1)

                    def act(self, action):
                        self.seq += 1
                        return self.seq

                    def observe(self, *, ready_after=None, pixels=True):
                        obs = {
                            "pixels": np.zeros((16, 16, 3), dtype=np.uint8),
                            "state": {"x": np.float32(max(0, self.seq))},
                        }
                        return Observed(observation=obs, epoch=1, action_seq=self.seq)

                    def close(self):
                        pass

                plugin = plugin_from_manifest(
                    MANIFEST,
                    observation_space=OBSERVATION_SPACE,
                    action_space=ACTION_SPACE,
                    tasks=TASKS,
                    adapter=_FakeAdapter,
                    noop_action={"move": 0},
                )
                """
            ),
            encoding="utf-8",
        )
    # docs generation removed; no-op
    return game_dir, pkg_dir


def _write_qualified_report(env_bundle: EnvBundle, task: str = "arena") -> Path:
    report_path = env_bundle.root / qualification_path(task)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "qualification_schema_version": 2,
        "adapter_id": env_bundle.id,
        "task": task,
        "vidyagym_version": vidyagym.__version__,
        "identity": env_bundle.qualification_identity().model_dump(mode="json"),
        "checks": [{"name": "reset", "stage": "protocol", "status": "passed", "detail": "ok"}],
    }
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    # docs generation removed; no-op
    return report_path


def test_make_is_single_public_surface_with_scoped_mod_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    assert not hasattr(vidyagym, "bundle")
    assert not hasattr(vidyagym, "EnvBundle")

    game_dir, pkg_dir = _make_fake_game_and_bundle(
        tmp_path, adapter_id="scopedenv", in_memory_adapter=True
    )
    target_mod = game_dir / "mods" / "vidyagym_bridge.mod"
    target_mod.write_bytes(b"original-user-mod")

    # Pass a folder/task path straight to vidyagym.make() without pip-installing!
    with vidyagym.make(f"{pkg_dir}/arena", record=False) as env:
        assert env.root == pkg_dir.resolve()
        assert env.game_dir == game_dir.resolve()
        assert env.attachment is None
        assert env.mods[0].status == "missing_source"

        # reset() auto-builds + auto-attaches for the lifetime of `env`, backing up original file.
        obs, _ = env.reset(seed=0)
        assert isinstance(obs["agent_0"]["pixels"], np.ndarray)
        assert target_mod.read_bytes() == b"bridge-v1"
        assert env.attachment is not None and env.attachment.is_attached
        snap = env.inspect()
        assert isinstance(snap, BundleSnapshot)
        assert [s.stage for s in snap.trace.steps] == ["scaffold", "build", "attach"]

        obs, _, _, _, _ = env.step(env.action_space.sample())
        assert isinstance(obs["agent_0"]["text"], str)

    # Exiting `with vidyagym.make(...) as env:` stops the env AND auto-detaches the scoped mod!
    assert target_mod.read_bytes() == b"original-user-mod"
    after = vidyagym.make(pkg_dir, task="arena", record=False)
    assert after.attachment is None
    assert [s.stage for s in after.trace.steps] == ["scaffold", "build", "attach", "detach"]
    after.close()


def test_make_failed_reset_rolls_back_scoped_mod_attachment(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    game_dir, pkg_dir = _make_fake_game_and_bundle(
        tmp_path, adapter_id="failreset", in_memory_adapter=True
    )
    target_mod = game_dir / "mods" / "vidyagym_bridge.mod"

    env = vidyagym.make(pkg_dir, record=False)
    with pytest.raises(RuntimeError, match="simulated reset failure"):
        env.reset(seed=0, options={"fail_reset": True})
    assert not target_mod.exists()
    assert env.attachment is None
    env.close()


def test_env_explicit_attach_persists_across_close_until_env_detach(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    game_dir, pkg_dir = _make_fake_game_and_bundle(
        tmp_path, adapter_id="persistenv", in_memory_adapter=True
    )
    target_mod = game_dir / "mods" / "vidyagym_bridge.mod"

    env = vidyagym.make(pkg_dir)  # wrapped in Record + presentation wrappers
    att = env.attach(build=True)
    assert att.is_attached
    assert target_mod.read_bytes() == b"bridge-v1"

    env.reset(seed=0)
    env.close()

    # Because env.attach() was called explicitly, close() keeps the mod attached!
    assert target_mod.read_bytes() == b"bridge-v1"
    assert env.attachment is not None and env.attachment.is_attached

    # External user edit is detected on env.mods and preserved on env.detach()!
    target_mod.write_bytes(b"user-edited-after-attach")
    assert env.mods[0].status == "modified"
    report = env.detach()
    assert report.removed == ()
    assert str(target_mod.resolve()) in report.preserved
    assert target_mod.read_bytes() == b"user-edited-after-attach"


def test_internal_bundle_launch_session_and_cli_inspect_attach_detach(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    game_dir, pkg_dir = _make_fake_game_and_bundle(tmp_path, adapter_id="clitest")
    b = bundle(pkg_dir)
    b.build()

    with b.launch() as handle:
        sess = b.session
        assert sess is not None
        assert sess.alive is True
        assert sess.pid == handle.pid
        assert sess.state == "RUNNING"
    after = b.session
    assert after is not None
    assert after.alive is False
    assert after.state == "CLEAN"

    cli = CliRunner()
    attached_res = cli.invoke(app, ["attach", str(pkg_dir), "--no-pip", "--json"])
    assert attached_res.exit_code == 0, attached_res.output
    attached_json = json.loads(attached_res.stdout)
    assert attached_json["state"] == "committed"
    assert (game_dir / "mods" / "vidyagym_bridge.mod").is_file()

    inspect_res = cli.invoke(app, ["inspect", b.id, "--json"])
    assert inspect_res.exit_code == 0, inspect_res.output
    snap_json = json.loads(inspect_res.stdout)
    assert snap_json["id"] == b.id
    assert snap_json["attachment"]["state"] == "committed"
    assert snap_json["mods"][0]["status"] == "attached"

    detach_res = cli.invoke(app, ["detach", b.id, "--json"])
    assert detach_res.exit_code == 0, detach_res.output
    assert not (game_dir / "mods" / "vidyagym_bridge.mod").exists()


def test_creation_trace_records_build_run_preflight_provisional_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    game_dir, pkg_dir = _make_fake_game_and_bundle(tmp_path, adapter_id="tracetest")
    b = bundle(pkg_dir)
    b.build()

    run_id, journal = create_journal(
        tmp_path, prompt="Build an arena RL env", harness="claude"
    )
    monkeypatch.setenv(BUILD_RUN_ENV, run_id)
    monkeypatch.setenv(BUILD_JOURNAL_ENV, str(journal))

    att = b.attach(pip=False)
    assert att.provisional is True
    assert (game_dir / "mods" / "vidyagym_bridge.mod").is_file()

    finalize_build_run(False, reason="agent cancelled")
    assert not (game_dir / "mods" / "vidyagym_bridge.mod").exists()
    assert b.attachment is None

    trace = b.trace
    assert trace is not None
    assert trace.build_run_id == run_id
    assert trace.prompt == "Build an arena RL env"
    assert trace.harness == "claude"
    assert [s.stage for s in trace.steps] == [
        "scaffold",
        "build",
        "preflight",
        "attach",
        "rollback",
    ]


def test_qualification_identity_detects_source_artifact_game_and_protocol_drift(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("VIDYAGYM_HOME", str(tmp_path / "home"))
    game_dir, pkg_dir = _make_fake_game_and_bundle(tmp_path, adapter_id="qualid")
    b = bundle(pkg_dir)
    b.build()
    b.attach(pip=False)
    report_path = _write_qualified_report(b)

    ok_report = check_package(pkg_dir)
    assert not ok_report.failed(), [(c.name, c.detail) for c in ok_report.failed()]

    # docs generation removed; no-op
    assert not check_package(pkg_dir).failed()

    # 1) Mutate Python adapter source -> stale source_fingerprint.
    tasks_py = pkg_dir / "src" / f"vidyagym_{b.id}" / "tasks.py"
    original_tasks = tasks_py.read_text(encoding="utf-8")
    tasks_py.write_text(original_tasks + "\n# mutated reward logic\n", encoding="utf-8")
    stale_src = check_package(pkg_dir)
    assert any(
        c.name == "qualification" and "source_fingerprint" in (c.detail or "")
        for c in stale_src.failed()
    )
    tasks_py.write_text(original_tasks, encoding="utf-8")
    assert not check_package(pkg_dir).failed()

    # 2) Mutate built bridge artifact -> stale artifact digest.
    mod_src = pkg_dir / "bridge" / "dist" / "vidyagym_bridge.mod"
    mod_src.write_bytes(b"bridge-v2-unqualified")
    stale_art = check_package(pkg_dir)
    assert any(
        c.name == "qualification" and "artifact digests" in (c.detail or "")
        for c in stale_art.failed()
    )
    mod_src.write_bytes(b"bridge-v1")
    assert not check_package(pkg_dir).failed()

    # 3) Mutate installed game executable -> stale game_fingerprint.
    runner = game_dir / "run_game.py"
    original_runner = runner.read_text(encoding="utf-8")
    runner.write_text(original_runner + "\n# patched game update\n", encoding="utf-8")
    stale_game = check_package(pkg_dir)
    assert any(
        c.name == "qualification" and "game_fingerprint" in (c.detail or "")
        for c in stale_game.failed()
    )
    runner.write_text(original_runner, encoding="utf-8")
    assert not check_package(pkg_dir).failed()

    # 4) Protocol version mismatch -> stale qualification.
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    saved["identity"]["protocol_version"] = "99.0"
    report_path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    # docs generation removed; no-op
    stale_proto = check_package(pkg_dir)
    assert any(
        c.name == "qualification" and "protocol_version" in (c.detail or "")
        for c in stale_proto.failed()
    )

    # 5) Legacy report lacking `identity` while an install receipt is active -> rejected.
    saved.pop("identity", None)
    saved.pop("qualification_schema_version", None)
    report_path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    # docs generation removed; no-op
    missing_id = check_package(pkg_dir)
    assert any(
        c.name == "qualification" and "lacks v2 identity binding" in (c.detail or "")
        for c in missing_id.failed()
    )


def test_qualification_teardown_fails_when_game_stop_leaves_process_alive():
    suite = Qualification("dummy/counter", validity=False)
    suite.game = SimpleNamespace(
        stop=lambda: {"alive": True, "terminal_state": "REBOOT_REQUIRED"},
        guard_report=None,
    )
    checklist = RawChecklist()
    suite.teardown(checklist)
    failed = [c for c in checklist.checks if c.status.value == "failed"]
    assert len(failed) == 1
    assert failed[0].name == "game_untouched"
    assert "REBOOT_REQUIRED" in (failed[0].detail or "")
