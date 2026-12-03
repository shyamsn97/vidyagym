"""`vidyagym new`: start an environment package from the template, or copy an existing one.

The template (`package/template/`) is a real, working package with id `template` and one task,
`template-task` (class `TemplateTask`). Scaffolding copies it under a new id, the same way
`vidyagym new --from` copies any package, then renames the task.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from vidyagym._version import __version__
from vidyagym.package.manifest import MANIFEST_NAME, Manifest, load_manifest
from vidyagym.package.package import module_name

TEMPLATE = Path(__file__).resolve().parent / "template"
TEMPLATE_TASK = "template-task"
TEMPLATE_TASK_CLASS = "TemplateTask"
NOTES = "# Build notes\n\nWorking notes and experiments. Never packaged.\n"
GENERATED = {"README.md", "INSTALLATION.md", "AGENTS.md"}


def _class_name(task: str) -> str:
    return (
        "".join(part.capitalize() for part in task.replace("-", "_").split("_"))
        or "Task"
    )


def portable_path(path: str) -> str:
    """`/Users/me/Games/X` -> `~/Games/X`, so manifests carry no personal absolute paths.

    Also folds resolved targets of standard `$HOME` Steam symlink roots (e.g. a cloud volume
    mounted at `/mnt/...` and symlinked from `~/.local/share/Steam`) back into `~/...`.
    """

    home_path = Path.home()
    home = str(home_path)
    expanded = os.path.expanduser(path)
    if expanded == home or expanded.startswith(home + os.sep):
        return "~" + expanded[len(home) :]
    try:
        resolved = Path(expanded).resolve()
    except OSError:
        return path
    for rel_root in (
        ".local/share/Steam",
        ".steam/steam",
        ".var/app/com.valvesoftware.Steam/.local/share/Steam",
        "Library/Application Support/Steam",
    ):
        cand = home_path / rel_root
        try:
            cand_resolved = cand.resolve()
        except OSError:
            continue
        if not cand_resolved.is_dir():
            continue
        try:
            tail = resolved.relative_to(cand_resolved)
        except ValueError:
            continue
        logical = cand / tail
        return "~" + str(logical)[len(home) :]
    return path


def _word(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")


def _rename(root: Path, names: dict[str, str]) -> None:
    """Rename identifiers (module, task, class names) in the package's Python and config files."""

    files = [
        *root.glob("src/**/*.py"),
        *root.glob("tests/**/*.py"),
        root / "pyproject.toml",
        root / MANIFEST_NAME,
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for old, new in names.items():
            text = _word(old).sub(new, text)
        path.write_text(text, encoding="utf-8")


def _yaml(value: Any) -> str:
    return (
        yaml.safe_dump(value, default_flow_style=True, width=10_000)
        .removesuffix("...\n")
        .strip()
    )


def _set(
    path: Path, values: dict[str, Any], dump: Callable[[Any], str] = _yaml
) -> None:
    """Set top-level `key: value` (YAML) or `key = value` (TOML) lines, keeping the comments;
    a commented-out `# key: ...` example line is replaced when the key isn't set."""

    text = path.read_text(encoding="utf-8")
    for key, value in values.items():
        line = re.compile(rf"(?m)^{re.escape(key)}(\s*[:=]\s*).*$")
        if not line.search(text):
            line = re.compile(rf"(?m)^# {re.escape(key)}(\s*[:=]\s*).*$")
        if not line.search(text):
            raise ValueError(f"{path.name} has no top-level {key!r}")
        text = line.sub(lambda m: f"{key}{m.group(1)}{dump(value)}", text, count=1)
    path.write_text(text, encoding="utf-8")


def _copy_as(
    old: Manifest, adapter_id: str, target: Path, *, exist_ok: bool = False
) -> None:
    """Copy the package at `old.root` to `target` as `adapter_id` (module, project, entry point)."""

    from vidyagym.package.check import IGNORED_DIRS

    old_module, new_module = module_name(old.id), module_name(adapter_id)

    def ignore(directory: str, names: list[str]) -> list[str]:
        top = Path(directory) == old.root
        skipped = IGNORED_DIRS | (GENERATED | {"evidence"} if top else set())
        return [n for n in names if n in skipped or n.endswith(".egg-info")]

    shutil.copytree(old.root, target, ignore=ignore, dirs_exist_ok=exist_ok)
    if old_module != new_module:
        source_dir, module_dir = (
            target / "src" / old_module,
            target / "src" / new_module,
        )
        shutil.copytree(source_dir, module_dir, dirs_exist_ok=True)
        shutil.rmtree(source_dir)
    (target / "evidence" / "traces").mkdir(parents=True, exist_ok=True)
    (target / "evidence" / "traces" / ".gitkeep").write_text("")
    _rename(target, {old_module: new_module})
    pyproject = target / "pyproject.toml"
    _set(pyproject, {"name": f"vidyagym-{adapter_id}"}, json.dumps)
    entry = re.compile(rf"(?m)^{re.escape(old.id)}(?= = )")
    pyproject.write_text(
        entry.sub(adapter_id, pyproject.read_text(encoding="utf-8")), encoding="utf-8"
    )
    _set(target / MANIFEST_NAME, {"id": adapter_id})


def _detect_platform(adapter_id: str, game_dir: str, log: Callable[[str], None]) -> str:
    from vidyagym.runtime.launch.detect import detect_game

    in_sandbox = importlib.import_module("vidyagym.runtime.host").in_sandbox
    if in_sandbox():
        log(
            f"note: the game is on the host; run `vidyagym platform --game {adapter_id}` "
            "and set `platform` in vidyagym.yaml"
        )
        return "any"
    found = detect_game(game_dir)
    platform = found["platform"] or "any"
    evidence = ", ".join(f"{e['path']} ({e['kind']})" for e in found["evidence"][:3])
    log(
        f"detected platform {platform} (confidence {found['confidence']}): "
        f"{evidence or 'no executables found'}"
    )
    return platform


def scan_via_host(query: str, log: Callable[[str], None] = print) -> dict[str, Any] | None:
    """`vidyagym games scan` of the game (on the host in the sandbox), or None if it fails."""

    from vidyagym.runtime.launch.game import LaunchError

    host = importlib.import_module("vidyagym.runtime.host").host
    try:
        return host().scan(query)
    except LaunchError as exc:
        log(f"note: could not scan {query}: {exc}")
        return None


def scanned_fields(report: dict[str, Any]) -> dict[str, Any]:
    """The vidyagym.yaml fields a `games scan` report determines."""

    draft_manifest = importlib.import_module("vidyagym.builder.discovery").draft_manifest
    draft = draft_manifest(report)
    fields: dict[str, Any] = {}
    if draft.steam_app is not None:
        fields["steam_app"] = draft.steam_app
    if draft.launch:
        fields["launch"] = draft.launch
    if draft.settings_dirs:
        fields["settings_dirs"] = draft.settings_dirs
    if report.get("recommended_method"):
        fields["launch_via"] = report["recommended_method"]
    return fields


def scaffold(
    adapter_id: str,
    directory: str | Path,
    *,
    platform: str | None = None,
    port: int = 7777,
    task: str = "main",
    display_name: str | None = None,
    game_dir: str | None = None,
    game: str | None = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Start a package from the template. With `game` (a name, app id or install folder) or
    `game_dir`, the game is scanned and the manifest gets its install folder, platform,
    steam_app, launch command, settings_dirs and recommended launch method."""

    root = Path(directory).expanduser().resolve()
    if (root / MANIFEST_NAME).exists() and not force:
        raise FileExistsError(f"{root / MANIFEST_NAME} already exists")
    explicit_game_dir = game_dir
    report = scan_via_host(game or game_dir, log) if (game or game_dir) else None
    if game and report is None:
        raise FileNotFoundError(f"no installed game matches {game!r}; try `vidyagym games list`")
    if report is not None and report.get("host_supported") is False:
        from vidyagym.runtime.launch.launchers import UnsupportedPlatform

        raise UnsupportedPlatform(report["host_support_error"])
    fields: dict[str, Any] = {}
    if report is not None:
        game_dir = game_dir or report["path"]
        platform = platform or report["platform"]
        display_name = display_name or report["name"]
        fields = scanned_fields(report)
        log(
            f"scanned {report['name']}: detected platform {report['platform']} "
            f"(confidence {report['platform_confidence']})"
        )
        for key, value in fields.items():
            log(f"  {key}: {value}")
    if platform is None:
        platform = _detect_platform(adapter_id, game_dir, log) if game_dir else "any"
    from vidyagym.runtime.bridge import __file__ as bridge_init
    from vidyagym.package.docs import write_docs

    manifest_game_dir = (
        [portable_path(explicit_game_dir)]
        if explicit_game_dir
        else []
        if fields.get("steam_app") is not None
        else [portable_path(game_dir)]
        if game_dir
        else []
    )
    _copy_as(load_manifest(TEMPLATE), adapter_id, root, exist_ok=True)
    _rename(root, {TEMPLATE_TASK_CLASS: _class_name(task), TEMPLATE_TASK: task})
    _set(
        root / MANIFEST_NAME,
        {
            "display_name": display_name or adapter_id,
            "platform": platform,
            "game_dir": manifest_game_dir,
            "port": port,
            **fields,
        },
    )
    _set(
        root / "pyproject.toml",
        {"dependencies": [f"vidyagym>={__version__}"]},
        json.dumps,
    )
    shutil.copy2(
        Path(bridge_init).parent / "PROTOCOL.md", root / "bridge" / "PROTOCOL.md"
    )
    load_manifest(root)
    from vidyagym.package.bundle import record_creation_step

    record_creation_step(
        root,
        adapter_id,
        "scaffold",
        f"scaffolded {adapter_id} (platform={platform}, task={task})",
    )
    written = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.name not in GENERATED
    )
    return written + write_docs(root)


def copy_package(
    source: str | Path,
    adapter_id: str,
    directory: str | Path | None = None,
    *,
    port: int | None = None,
    display_name: str | None = None,
) -> tuple[Path, list[str]]:
    """Copy a package as a new environment with id `adapter_id`; Python names are renamed.

    Returns the new root and the `file:line` places that still mention the old id: game-side
    names (mod id, instance folder, install paths) only the bridge's author can rename.
    """

    from vidyagym.package.docs import write_docs

    old = load_manifest(source)
    target = Path(directory or old.root.parent / f"vidyagym-{adapter_id}")
    target = target.expanduser().resolve()
    if target.exists():
        raise FileExistsError(target)
    _copy_as(old, adapter_id, target)
    values: dict[str, Any] = {"port": port or old.port + 1}
    if display_name:
        values["display_name"] = display_name
    _set(target / MANIFEST_NAME, values)
    load_manifest(target)
    write_docs(target)

    new_module = module_name(adapter_id)

    mentions = re.compile(rf"vidyagym[-_]{re.escape(old.id).replace('-', '[-_]')}\b")
    remaining = []
    for path in sorted(target.rglob("*")):
        rel = path.relative_to(target)
        if not path.is_file() or rel.name in GENERATED | {"NOTES.md"}:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        remaining += [
            f"{rel}:{n}"
            for n, line in enumerate(lines, 1)
            if mentions.search(
                line.replace(f"vidyagym-{adapter_id}", "").replace(new_module, "")
            )
        ]
    from vidyagym.package.bundle import record_creation_step

    record_creation_step(
        target,
        adapter_id,
        "scaffold",
        f"copied from {old.id}",
    )
    return target, remaining


def create_package(
    adapter_id: str,
    *,
    directory: Path | None = None,
    platform: str | None = None,
    game: str | None = None,
    game_dir: str | None = None,
    port: int | None = None,
    task: str = "main",
    display_name: str | None = None,
    source: Path | None = None,
    force: bool = False,
    log: Callable[[str], None] = lambda _line: None,
) -> list[str]:
    """Scaffold a new package or copy from an existing one; return output lines."""
    if source is not None:
        root, remaining = copy_package(
            source, adapter_id, directory, port=port, display_name=display_name
        )
        lines = [str(root)]
        if remaining:
            lines.append("still named after the source:\n  " + "\n  ".join(remaining))
        return lines
    try:
        written = scaffold(
            adapter_id,
            directory or Path(f"vidyagym-{adapter_id}"),
            platform=platform,
            port=port or 7777,
            task=task,
            display_name=display_name,
            game_dir=game_dir,
            game=game,
            force=force,
            log=log,
        )
    except FileExistsError as exc:
        raise FileExistsError(f"{exc} (use --force)") from exc
    return [str(path) for path in written]
