"""`vidyagym new`: start an environment package from the template, or copy an existing one.

The template (`package/template/`) is a real, working package with id `template` and one task,
`template-task` (class `TemplateTask`). Scaffolding copies it under a new id, the same way
`vidyagym new --from` copies any package, then renames the task.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from vidyagym import __version__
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
    """`/Users/me/Games/X` -> `~/Games/X`, so manifests carry no personal absolute paths."""

    home = str(Path.home())
    expanded = os.path.expanduser(path)
    if expanded == home or expanded.startswith(home + os.sep):
        return "~" + expanded[len(home) :]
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
    notes = old.root / ".vidyagym" / "NOTES.md"
    (target / ".vidyagym").mkdir(exist_ok=True)
    (target / ".vidyagym" / "NOTES.md").write_text(
        notes.read_text(encoding="utf-8") if notes.is_file() else NOTES,
        encoding="utf-8",
    )
    _rename(target, {old_module: new_module})
    pyproject = target / "pyproject.toml"
    _set(pyproject, {"name": f"vidyagym-{adapter_id}"}, json.dumps)
    entry = re.compile(rf"(?m)^{re.escape(old.id)}(?= = )")
    pyproject.write_text(
        entry.sub(adapter_id, pyproject.read_text(encoding="utf-8")), encoding="utf-8"
    )
    _set(target / MANIFEST_NAME, {"id": adapter_id})


def _detect_platform(adapter_id: str, game_dir: str, log: Callable[[str], None]) -> str:
    from vidyagym.host import in_sandbox
    from vidyagym.launch.detect import detect_game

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


def scan_game(query: str, log: Callable[[str], None] = print) -> dict[str, Any] | None:
    """`vidyagym games scan` of the game (on the host in the sandbox), or None if it fails."""

    from vidyagym.host import host
    from vidyagym.launch.game import LaunchError

    try:
        return host().scan(query)
    except LaunchError as exc:
        log(f"note: could not scan {query}: {exc}")
        return None


def scanned_fields(report: dict[str, Any]) -> dict[str, Any]:
    """The vidyagym.yaml fields a `games scan` report determines."""

    from vidyagym.games import draft_manifest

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
    report = scan_game(game or game_dir, log) if (game or game_dir) else None
    if game and report is None:
        raise FileNotFoundError(f"no installed game matches {game!r}; try `vidyagym games list`")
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
    from vidyagym.bridge import __file__ as bridge_init
    from vidyagym.package.docs import write_docs

    _copy_as(load_manifest(TEMPLATE), adapter_id, root, exist_ok=True)
    _rename(root, {TEMPLATE_TASK_CLASS: _class_name(task), TEMPLATE_TASK: task})
    _set(
        root / MANIFEST_NAME,
        {
            "display_name": display_name or adapter_id,
            "platform": platform,
            "game_dir": [portable_path(game_dir)] if game_dir else [],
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
    return target, remaining
