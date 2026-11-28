"""Shared CLI types and presentation helpers."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Annotated, Any

import typer
import yaml

JsonFlag = Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")]
OptionList = Annotated[
    list[str] | None,
    typer.Option("--option", "-o", help="Adapter option key=value (repeatable)."),
]


def dump(value: Any) -> str:
    return json.dumps(value, indent=2, default=str)


def emit_lines(lines: Iterable[str]) -> None:
    for line in lines:
        typer.echo(line)


def emit(data: Any, lines: Iterable[str], as_json: bool) -> None:
    typer.echo(dump(data)) if as_json else emit_lines(lines)


def fail(message: str, code: int = 1) -> None:
    typer.echo(f"ERROR: {message}", err=True)
    raise typer.Exit(code)


def run_guarded(
    fn: Callable[..., Any], *args: Any, errors: tuple[type[Exception], ...], code: int = 1, **kwargs: Any
) -> Any:
    try:
        return fn(*args, **kwargs)
    except errors as exc:
        fail(str(exc), code=code)


def parse_options(values: list[str] | None) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for item in values or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"expected key=value, got {item!r}")
        options[key] = yaml.safe_load(raw)
    return options


def print_report(report: Any, as_json: bool, verdict: tuple[str, str]) -> None:
    from vidyagym.checks import format_report, report_json

    if report.passed:
        warned = report.warned() if hasattr(report, "warned") else []
        label = (
            f"{verdict[0]} ({len(warned)} warning{'s' if len(warned) != 1 else ''})"
            if warned
            else verdict[0]
        )
    else:
        label = verdict[1]
    emit(report_json(report), [*format_report(report), label], as_json)
    if not report.passed:
        raise typer.Exit(1)


def host_call(operation: Any, *args: Any, **kwargs: Any) -> Any:
    from vidyagym.runtime.launch.game import LaunchError

    return run_guarded(operation, *args, errors=(LaunchError,), **kwargs)


def current_host() -> Any:
    from vidyagym.runtime.host import host

    return host_call(host)
