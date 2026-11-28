"""Workspace orchestration shared by `vidyagym build`, `vidyagym sandbox`, and `skills install`."""

from __future__ import annotations

import json
import os
import re
import selectors
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vidyagym.builder.harnesses import (
    AgentHarness,
    RunSpec,
    SkillBundle,
    briefing,
    default_skill_bundle,
    get_harness,
    resolve_harnesses,
    write_agents_section,
)


def parse_timeout(value: str | float | int | None) -> float | None:
    """Parse a duration like '30m', '1.5h', '900s', or '600' into seconds."""

    if value is None:
        return None
    if isinstance(value, (int, float)):
        if value <= 0:
            raise ValueError("timeout must be positive")
        return float(value)
    text = value.strip().lower()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smh]?)", text)
    if not match:
        raise ValueError(f"invalid timeout {value!r}; expected e.g. '30m', '1h', '900s'")
    amount = float(match.group(1))
    if amount <= 0:
        raise ValueError("timeout must be positive")
    unit = match.group(2)
    scale = {"": 1.0, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    return amount * scale


def _vidyagym_library_hashes() -> dict[str, str]:
    """SHA-256 digest of every Python file in the installed `vidyagym` package."""
    from vidyagym.integrity import sha256_file

    pkg_root = Path(__file__).resolve().parents[1]
    hashes: dict[str, str] = {}
    for path in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        hashes[path.relative_to(pkg_root).as_posix()] = sha256_file(path)
    return hashes


def _diff_library_hashes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    changed = [k for k in sorted(set(before) | set(after)) if before.get(k) != after.get(k)]
    return changed


def _stop_all_host_instances() -> None:
    """Stop every game instance tracked by the host; warn on stderr if cleanup fails."""
    try:
        from vidyagym.runtime.host import host
        from vidyagym.runtime.host.doctor import stop_instances

        stop_instances(host(), None, True)
    except Exception as exc:
        print(
            f"vidyagym: warning: failed to stop running game instances: {exc}",
            file=sys.stderr,
        )


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _format_stream_event(event: dict[str, Any]) -> list[str]:
    """Turn one Claude `stream-json` event into concise human-readable log lines."""
    etype = event.get("type")
    lines: list[str] = []
    if etype == "assistant":
        msg = event.get("message") or {}
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_use":
                    name = str(block.get("name") or "tool")
                    inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                    if name == "Bash":
                        cmd = str(inp.get("command") or "").strip().splitlines()
                        summary = (cmd[0] if cmd else "")[:120]
                    elif "file_path" in inp:
                        summary = str(inp["file_path"])
                    elif "path" in inp:
                        summary = str(inp["path"])
                    elif "pattern" in inp:
                        summary = str(inp["pattern"])[:100]
                    else:
                        summary = json.dumps(inp, ensure_ascii=False)[:100] if inp else ""
                    lines.append(f"{name}: {summary}" if summary else name)
                elif btype == "text":
                    text = str(block.get("text") or "").strip()
                    if text:
                        first = " ".join(text.splitlines()[0].split())[:160]
                        lines.append(f"agent: {first}")
    elif etype == "result":
        subtype = event.get("subtype") or ("error" if event.get("is_error") else "done")
        parts = [f"result: {subtype}"]
        if event.get("num_turns") is not None:
            parts.append(f"turns={event['num_turns']}")
        if event.get("total_cost_usd") is not None:
            parts.append(f"cost=${float(event['total_cost_usd']):.2f}")
        if event.get("duration_ms") is not None:
            parts.append(f"duration={float(event['duration_ms']) / 1000:.0f}s")
        lines.append(" ".join(parts))
    return lines


def _run_with_log_trail(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float | None,
    run_id: str,
    log_path: Path,
    raw_log_path: Path,
) -> int:
    """Run a streaming-JSON harness, echoing a clean timestamped trail and saving logs."""
    started = time.monotonic()
    deadline = None if timeout_s is None else started + timeout_s
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    with (
        log_path.open("a", encoding="utf-8") as log_f,
        raw_log_path.open("a", encoding="utf-8") as raw_f,
    ):
        def emit(msg: str) -> None:
            line = f"[{_format_elapsed(time.monotonic() - started)}] {msg}"
            print(line, flush=True)
            log_f.write(line + "\n")
            log_f.flush()

        emit(f"build {run_id} started (log: {log_path})")
        try:
            while True:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        emit(f"timeout reached ({timeout_s:g}s); stopping agent")
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_s)
                    wait_s = min(0.5, remaining)
                else:
                    wait_s = 0.5
                ready = sel.select(timeout=wait_s)
                if ready:
                    raw_line = proc.stdout.readline()
                    if not raw_line:
                        if proc.poll() is not None:
                            break
                        continue
                    raw_f.write(raw_line)
                    raw_f.flush()
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError:
                        emit(stripped[:160])
                        continue
                    if isinstance(parsed, dict):
                        for msg in _format_stream_event(parsed):
                            emit(msg)
                elif proc.poll() is not None:
                    # Drain any remaining buffered lines after exit.
                    for raw_line in proc.stdout:
                        raw_f.write(raw_line)
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        try:
                            parsed = json.loads(stripped)
                        except json.JSONDecodeError:
                            emit(stripped[:160])
                            continue
                        if isinstance(parsed, dict):
                            for msg in _format_stream_event(parsed):
                                emit(msg)
                    raw_f.flush()
                    break
        finally:
            sel.close()
            proc.stdout.close()
    return proc.wait()


class WorkspaceBuilder:
    """Prepares a builder workspace for one or more harnesses and launches a build run."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        harnesses: Sequence[AgentHarness] | None = None,
        bundle: SkillBundle | None = None,
    ):
        self.workspace = Path(workspace).expanduser().resolve()
        self.harnesses = list(harnesses) if harnesses is not None else resolve_harnesses("all")
        self.bundle = bundle or default_skill_bundle(include_vendor=True)

    def prepare(self, *, interactive: bool = False) -> list[Path]:
        """Install/sync skills and workspace instructions for every configured harness."""

        self.workspace.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        seen_dirs: set[Path] = set()
        for harness in self.harnesses:
            target = (self.workspace / harness.project_skill_dir).resolve()
            if target not in seen_dirs:
                written.extend(
                    harness.install_skills(self.bundle, project=self.workspace, force=True)
                )
                seen_dirs.add(target)
        agents = self.workspace / "AGENTS.md"
        write_agents_section(agents, briefing(self.bundle, interactive=interactive))
        written.append(agents)
        if any(h.name == "claude" for h in self.harnesses):
            claude_md = self.workspace / "CLAUDE.md"
            if not claude_md.exists():
                claude_md.write_text("@AGENTS.md\n", encoding="utf-8")
                written.append(claude_md)
        return written

    def run_spec(
        self,
        *,
        prompt: str | None = None,
        interactive: bool = True,
        env: dict[str, str] | None = None,
        max_budget_usd: float | None = None,
    ) -> RunSpec:
        merged_env = dict(env or {})
        if interactive:
            merged_env.setdefault("VIDYAGYM_INTERACTIVE", "1")
        return RunSpec(
            workspace=self.workspace,
            prompt=prompt,
            interactive=interactive,
            env=merged_env,
            max_budget_usd=max_budget_usd,
        )

    def command(
        self,
        harness_name: str,
        *,
        prompt: str | None = None,
        interactive: bool = True,
        max_budget_usd: float | None = None,
    ) -> list[str]:
        harness = get_harness(harness_name)
        return harness.command(
            self.run_spec(
                prompt=prompt, interactive=interactive, max_budget_usd=max_budget_usd
            )
        )

    def launch(
        self,
        harness_name: str,
        *,
        prompt: str | None = None,
        interactive: bool = True,
        sandbox: bool = False,
        max_budget_usd: float | None = None,
        timeout_s: float | None = None,
    ) -> int:
        """Prepare the workspace and invoke the chosen harness (directly or in the sandbox)."""

        from vidyagym.builder.ownership import (
            BUILD_JOURNAL_ENV,
            BUILD_RUN_ENV,
            create_journal,
        )
        from vidyagym.package.install import finalize_build_run
        from vidyagym.package.package import Package

        harness = get_harness(harness_name)
        run_id, journal = create_journal(
            self.workspace, prompt=prompt, harness=harness.name
        )
        build_env = {
            BUILD_RUN_ENV: run_id,
            BUILD_JOURNAL_ENV: str(journal),
        }
        spec = self.run_spec(
            prompt=prompt,
            interactive=interactive,
            env=build_env,
            max_budget_usd=max_budget_usd,
        )
        cmd = harness.command(spec)
        if sandbox:
            from vidyagym.builder.sandbox.run import run_sandbox

            return run_sandbox(
                self.workspace,
                command=cmd,
                interactive=interactive,
                build_run_id=run_id,
                build_journal=journal,
            )
        self.prepare(interactive=interactive)
        lib_before = _vidyagym_library_hashes()
        env = {**os.environ, **spec.env}
        old = {name: os.environ.get(name) for name in build_env}
        os.environ.update(build_env)
        try:
            try:
                if not interactive and "stream-json" in cmd:
                    code = _run_with_log_trail(
                        cmd,
                        cwd=self.workspace,
                        env=env,
                        timeout_s=timeout_s,
                        run_id=run_id,
                        log_path=journal.with_suffix(".log"),
                        raw_log_path=journal.with_suffix(".jsonl"),
                    )
                else:
                    code = subprocess.run(
                        cmd, cwd=self.workspace, env=env, timeout=timeout_s
                    ).returncode
            except subprocess.TimeoutExpired:
                _stop_all_host_instances()
                finalize_build_run(
                    False, reason=f"budget_exhausted: timed out after {timeout_s:g}s"
                )
                return 124
            lib_changed = _diff_library_hashes(lib_before, _vidyagym_library_hashes())
            if lib_changed:
                reason = (
                    "build agent modified VidyaGym library files (forbidden): "
                    + ", ".join(lib_changed[:5])
                )
                finalize_build_run(False, reason=reason)
                return 1
            failed = (
                []
                if code
                else [
                    package.id
                    for package in Package.discover(self.workspace).values()
                    if package.check().failed()
                ]
            )
            success = code == 0 and not failed
            finalize_build_run(
                success,
                reason=(
                    f"agent exited {code}"
                    if code
                    else f"package checks failed: {', '.join(failed)}"
                    if failed
                    else None
                ),
            )
            return 0 if success else code or 1
        except BaseException as exc:
            _stop_all_host_instances()
            finalize_build_run(False, reason=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
