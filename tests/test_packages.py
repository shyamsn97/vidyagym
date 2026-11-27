"""Generated packages: manifest schema, scaffold, docs, check, install receipts, traces."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vidyagym.adapters.dummy.plugin import CounterTask
from vidyagym.cli import app
from vidyagym.package import ManifestError, load_manifest
from vidyagym.package.check import check_package
from vidyagym.package.docs import write_docs
from vidyagym.package.install import InstallError, install, read_receipt, uninstall
from vidyagym.package.manifest import json_schema
from vidyagym.package.package import Package
from vidyagym.package.scaffold import scaffold
from vidyagym.package.traces import record, replay

ROOT = Path(__file__).resolve().parents[1]


def failing(report):
    return {c.name: c.detail for c in report.failed()}


def test_exported_schema_is_current():
    exported = json.loads(
        (ROOT / "vidyagym" / "schemas" / "vidyagym.schema.json").read_text()
    )
    assert (
        exported == json_schema()
    ), "run `vidyagym schema --output vidyagym/schemas/vidyagym.schema.json`"


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("id: Bad Id\nplatform: any\nport: 1\ntasks: {a: b}\n", "id"),
        ("id: ok\nplatform: amiga\nport: 1\ntasks: {a: b}\n", "platform"),
        ("id: ok\nplatform: any\nport: 1\ntasks: {}\n", "tasks"),
        ("id: ok\nplatform: any\nport: 1\ntasks: {a: b}\nsurprise: 1\n", "surprise"),
        ("id: ok\nplatform: any\nport: 1\ntasks: {a: b}\nactions: {bins: 1}\n", "bins"),
    ],
)
def test_manifest_rejects_invalid(tmp_path, body, match):
    (tmp_path / "vidyagym.yaml").write_text(body)
    with pytest.raises(ManifestError, match=match):
        load_manifest(tmp_path)


def test_manifest_game_dir_expands_and_finds(tmp_path, monkeypatch):
    game = tmp_path / "game"
    game.mkdir()
    monkeypatch.setenv("GAME_ROOT", str(tmp_path))
    (tmp_path / "vidyagym.yaml").write_text(
        "id: g\nplatform: any\nport: 1\ntasks: {a: b}\ngame_dir: [/nope, $GAME_ROOT/game]\n"
    )
    assert load_manifest(tmp_path).find_game_dir() == game


def test_scaffold_passes_check_and_docs_are_generated(tmp_path):
    root = tmp_path / "vidyagym-scaffoldtest"
    scaffold(
        "scaffoldtest",
        root,
        platform="windows",
        task="cross",
        display_name="Scaffold Test",
    )
    for name in (
        "vidyagym.yaml",
        "pyproject.toml",
        "README.md",
        "INSTALLATION.md",
        "AGENTS.md",
        "src/vidyagym_scaffoldtest/plugin.py",
        "src/vidyagym_scaffoldtest/tasks.py",
        "bridge/PROTOCOL.md",
        "tests/test_tasks.py",
        "tests/test_live.py",
        "evidence/traces/.gitkeep",
        ".vidyagym/NOTES.md",
    ):
        assert (root / name).exists(), name
    assert failing(check_package(root, require_qualification=False)) == {}
    assert "qualification" in failing(check_package(root))

    installation = (root / "INSTALLATION.md").read_text()
    assert "CrossOver" in installation and "### E_GAME_NOT_FOUND" in installation
    assert "`scaffoldtest/cross`" in (root / "README.md").read_text()

    with pytest.raises(FileExistsError):
        scaffold("scaffoldtest", root)


def test_check_catches_stale_docs_secrets_and_game_files(tmp_path):
    root = tmp_path / "vidyagym-dirty"
    scaffold("dirty", root)
    manifest = root / "vidyagym.yaml"
    manifest.write_text(manifest.read_text().replace("notes: []", "notes: [new note]"))
    assert "docs_current" in failing(check_package(root, require_qualification=False))
    write_docs(root)
    assert failing(check_package(root, require_qualification=False)) == {}

    (root / "bridge" / "Game.exe").write_bytes(b"MZ")
    (root / "bridge" / "config.json").write_text(
        '{"key": "sk-ant-abcdefghijklmnopqrstuvwxyz"}'
    )
    (root / "bridge" / "paths.txt").write_text("/Users/someone/Games/thing")
    problems = failing(check_package(root, require_qualification=False))[
        "clean_content"
    ]
    assert (
        "Game.exe" in problems and "secret" in problems and "absolute path" in problems
    )


def test_check_reads_qualification_evidence(tmp_path):
    root = tmp_path / "vidyagym-qual"
    scaffold("qual", root)
    report = {
        "adapter_id": "qual",
        "task": "main",
        "checks": [{"name": "x", "status": "failed"}],
    }
    path = root / "evidence" / "qualification" / "main.json"
    path.parent.mkdir()
    path.write_text(json.dumps(report))
    assert "qualification" in failing(check_package(root))
    report["checks"][0]["status"] = "passed"
    path.write_text(json.dumps(report))
    assert "docs_current" in failing(check_package(root))
    write_docs(root)
    assert failing(check_package(root)) == {}
    assert (
        "Qualified" in (root / "README.md").read_text()
        or "passed" in (root / "README.md").read_text()
    )


def test_new_from_copies_a_package_under_a_new_id(tmp_path):
    source = tmp_path / "vidyagym-variant"
    scaffold("variant", source)
    manifest = source / "vidyagym.yaml"
    manifest.write_text(
        manifest.read_text().replace(
            "# install: {}",
            'install: {from: "bridge/a.jar", to: "vidyagym-variant/mods/"}',
        )
    )
    passed = {"adapter_id": "variant", "task": "main", "checks": []}
    (source / "evidence" / "qualification").mkdir()
    (source / "evidence" / "qualification" / "main.json").write_text(json.dumps(passed))
    write_docs(source)
    assert failing(check_package(source)) == {}

    result = CliRunner().invoke(app, ["new", "variant-hard", "--from", str(source)])
    assert result.exit_code == 0, result.stdout
    copy = tmp_path / "vidyagym-variant-hard"
    assert "vidyagym.yaml:" in result.stdout.split("still named after the source")[1]
    assert load_manifest(copy).port == load_manifest(source).port + 1
    assert Package.load(copy).plugin().descriptor.id == "variant-hard"
    assert not (copy / "evidence" / "qualification").exists()
    assert set(failing(check_package(copy))) == {"qualification"}
    assert failing(check_package(source)) == {}

    again = CliRunner().invoke(app, ["new", "variant-hard", "--from", str(source)])
    assert again.exit_code == 1


def _mod_package(tmp_path: Path) -> Path:
    root = tmp_path / "vidyagym-modded"
    scaffold("modded", root)
    manifest = root / "vidyagym.yaml"
    build = json.dumps(
        [
            sys.executable,
            "-c",
            "import pathlib; p = pathlib.Path('bridge/out'); "
            "p.mkdir(exist_ok=True); (p / 'bridge-1.0.jar').write_bytes(b'jar')",
        ]
    )
    manifest.write_text(
        manifest.read_text()
        .replace("game_dir: []", f"game_dir: [{tmp_path / 'game'}]")
        .replace("# build: []", f"build: {build}")
        .replace("# install: {}", "install: {from: bridge/out/*.jar, to: mods/}")
    )
    return root


def test_install_and_uninstall_with_receipt(tmp_path):
    root = _mod_package(tmp_path)
    game = tmp_path / "game"
    with pytest.raises(InstallError) as missing:
        install(root, pip=False)
    assert missing.value.code == "E_GAME_NOT_FOUND"

    (game / "mods").mkdir(parents=True)
    (game / "mods" / "bridge-1.0.jar").write_bytes(b"user's own file")
    result = install(root, pip=False)
    placed = game / "mods" / "bridge-1.0.jar"
    assert result["ok"] and placed.read_bytes() == b"jar"
    assert read_receipt("modded")["game_dir"] == str(game)

    reinstalled = install(root, pip=False)
    assert reinstalled["files"][0]["backup"] == result["files"][0]["backup"]

    removed = uninstall("modded", pip=False)
    assert removed["removed"] == [str(placed)]
    assert placed.read_bytes() == b"user's own file"
    assert read_receipt("modded") is None
    with pytest.raises(InstallError) as again:
        uninstall("modded", pip=False)
    assert again.value.code == "E_NOT_INSTALLED"


def test_install_inside_sandbox_places_files_through_host_service(
    tmp_path, monkeypatch
):
    from vidyagym.host import HostServer, auto_approve

    root = _mod_package(tmp_path)
    (tmp_path / "game" / "mods").mkdir(parents=True)
    server = HostServer(tmp_path, approve=auto_approve, log=lambda message: None).start()
    try:
        monkeypatch.setenv("VIDYAGYM_HOST_URL", server.url)
        monkeypatch.setenv("VIDYAGYM_HOST_TOKEN", server.token)
        result = install(root, pip=False)
    finally:
        server.stop()
    assert result["ok"] and result["via_host"]
    assert (tmp_path / "game" / "mods" / "bridge-1.0.jar").read_bytes() == b"jar"


def test_install_verify_launches_game_and_reads_hello(tmp_path, monkeypatch):
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    (tmp_path / "vidyagym.yaml").write_text(
        "id: verifyme\nplatform: any\n"
        'launch: ["{python}", "-m", "vidyagym.bridge.fake", "--port", "{port}"]\n'
        f"port: {port}\nready_timeout_s: 20\ntasks: {{a: b}}\n"
    )
    monkeypatch.setenv("VIDYAGYM_BRIDGE_HOST", "127.0.0.1")
    result = install(tmp_path, pip=False, verify=True)
    assert result["verified"]["game"] == "fake-jump"


def test_new_with_game_dir_detects_platform_and_writes_portable_path(
    tmp_path, monkeypatch
):
    fake_home = tmp_path / "home-dir"
    game = fake_home / "Games" / "Thing"
    game.mkdir(parents=True)
    (game / "Game.exe").write_bytes(b"MZ" + b"\0" * 200)
    monkeypatch.setenv("HOME", str(fake_home))
    root = tmp_path / "pkg"
    result = CliRunner().invoke(
        app, ["new", "detected", "--dir", str(root), "--game-dir", str(game)]
    )
    assert result.exit_code == 0, result.stdout
    assert "detected platform windows" in result.stdout
    assert load_manifest(root).platform.value == "windows"
    assert load_manifest(root).game_dir == ["~/Games/Thing"]


def test_install_errors_have_stable_codes_and_json(tmp_path):
    (tmp_path / "vidyagym.yaml").write_text("id: x\n")
    result = CliRunner().invoke(app, ["install", str(tmp_path), "--no-pip", "--json"])
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["ok"] is False and data["code"] == "E_MANIFEST_INVALID" and data["fix"]

    (tmp_path / "vidyagym.yaml").write_text(
        "id: x\nplatform: any\nport: 1\ntasks: {a: b}\nrequires: [definitely-not-a-tool>=3]\n"
    )
    data = json.loads(
        CliRunner().invoke(app, ["install", str(tmp_path), "--json"]).stdout
    )
    assert data["code"] == "E_REQUIREMENT_MISSING"


def test_record_and_replay_trace(tmp_path):
    trace = record("dummy/counter", tmp_path / "trace.jsonl", steps=8, seed=3, episodes=2)
    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    header, reset = lines[0], lines[1]
    assert header["type"] == "header" and header["timing"]["step_hz"] == 100
    assert header["timing_sources"] == ["defaults", "manifest"] and header["host"]["os"]
    assert reset["type"] == "reset" and "pixels" not in reset["observation"]
    steps = [line for line in lines if line["type"] == "step"]
    assert all(set(line["timing"]) >= {"time_step_duration", "late", "ok"} for line in steps)
    results = replay(CounterTask(), trace)
    assert [r.reward for r in results] == [line["reward"] for line in steps]


def test_cli_new_docs_check(tmp_path):
    runner = CliRunner()
    root = tmp_path / "pkg"
    assert (
        runner.invoke(
            app, ["new", "clitest", "--dir", str(root), "--task", "run"]
        ).exit_code
        == 0
    )
    assert runner.invoke(app, ["docs", str(root)]).exit_code == 0
    assert runner.invoke(app, ["docs", str(root), "--check"]).exit_code == 0
    checked = runner.invoke(
        app, ["package", "check", str(root), "--allow-unqualified", "--json"]
    )
    assert checked.exit_code == 0, checked.stdout
    assert json.loads(checked.stdout)["ok"]
    assert runner.invoke(app, ["schema"]).exit_code == 0
    assert "hello" in runner.invoke(app, ["bridge", "spec"]).stdout
    (root / "README.md").write_text("edited\n")
    stale = runner.invoke(app, ["docs", str(root), "--check"])
    assert stale.exit_code == 1 and "README.md" in stale.output
