"""Template-backed prompt builder for VidyaGym's staged build/modify/repair pipeline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from vidyagym.builder.workspace_state import WorkspaceInspector, WorkspaceSnapshot

_TEMPLATES_DIR = Path(__file__).resolve().parent / "prompt_templates"


@lru_cache(maxsize=32)
def _load_template(name: str) -> str:
    return (_TEMPLATES_DIR / name).read_text(encoding="utf-8")


def _format_prototypes(prototypes: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> str:
    if not prototypes:
        return "  (none found)"
    return "\n".join(
        f"  - {p['id']} ({p['platform']}, tasks={p['tasks']}, path={p['path']})"
        for p in prototypes
    )


def _solve_block(*, enabled: bool = False, target_env: str = "<id>/<task>") -> str:
    del enabled
    return (
        f"   - **Quick sanity smoke test on the SAME warm game instance:** run "
        f"`vidyagym run {target_env} --max-steps 30` (random actions) and confirm "
        "observations, events, and reward terms fire as expected (do NOT hand-code "
        "a winning policy or solver — actual RL/VLA training evaluates solvability).\n"
    )


class PromptBuilder:
    """Renders focused Markdown stage briefs grounded in a `WorkspaceSnapshot`."""

    def __init__(self, inspector: WorkspaceInspector | None = None) -> None:
        self.inspector = inspector or WorkspaceInspector()

    def for_explore(self, goal: str, snapshot: WorkspaceSnapshot) -> str:
        existing_hint = ""
        if snapshot.existing is not None:
            existing_hint = (
                "An existing package is already present in this workspace:\n"
                f"{snapshot.existing.format_summary()}\n"
                "Inspect the existing package and bridge first instead of starting from zero.\n\n"
            )
        return _load_template("explore.md").format(
            goal=goal,
            existing_hint=existing_hint,
            prototypes=_format_prototypes(snapshot.prototypes),
        )

    def for_build(
        self,
        goal: str,
        snapshot: WorkspaceSnapshot,
        *,
        explore_summary: str | None = None,
        resumed: bool = False,
        include_explore: bool = False,
        include_solve: bool = False,
        require_solvable: bool = False,
    ) -> str:
        invariants = _load_template("_invariants.md").strip()
        contract = _load_template("_contract.md").strip()
        want_solve = include_solve and require_solvable

        # Auto-detect existing package in workspace -> native Modify / Extend mode!
        if snapshot.existing is not None and not resumed:
            existing = snapshot.existing
            first_task = next(iter(existing.tasks), "<task>")
            target_env = f"{existing.id}/{first_task}"
            return _load_template("build_modify.md").format(
                goal=goal,
                existing_summary=existing.format_summary(),
                existing_dir=existing.relative_dir,
                package_id=existing.id,
                module_id=existing.id.replace("-", "_"),
                invariants=invariants,
                solve_block=_solve_block(enabled=want_solve, target_env=target_env),
            )

        if include_explore:
            return _load_template("build_fresh.md").format(
                goal=goal,
                invariants=invariants,
                contract=contract,
                solve_block=_solve_block(enabled=want_solve),
                prototypes=_format_prototypes(snapshot.prototypes),
            )

        if resumed:
            return (
                "Step 1 (Explore) passed. Continuing in this same session — now build the environment package:\n"
                "1. Timebox live probing to 3–5 minutes max and author the package early (`vidyagym.yaml`, "
                "`plugin.py`, `tasks.py`, reusable game-wide `bridge/`, and offline tests).\n"
                f"2. Architecture & reliability invariants:\n{invariants}\n"
                "3. Run `vidyagym install <pkg>`, offline `pytest -q -m 'not live'`, "
                "`vidyagym bridge check <id>` until `BRIDGE OK`, and `vidyagym timing calibrate <env> --write`, "
                "then `vidyagym host stop --all`.\n"
                "4. Do NOT run full `vidyagym qualify` or `vidyagym package check` here — the next steps run them.\n"
            )

        context_blocks: list[str] = []
        if snapshot.notes:
            listed = ", ".join(f"`{p.relative_to(snapshot.workspace)}`" for p in snapshot.notes[:5])
            context_blocks.append(f"Workspace notes from exploration: {listed}.")
        if explore_summary:
            context_blocks.append(f"Summary from Explore:\n{explore_summary.strip()}")
        context = ("\n\n".join(context_blocks) + "\n\n") if context_blocks else ""
        return (
            f"STAGE: BUILD — Goal: {goal}\n\n"
            f"{context}"
            "1. Timebox live probing to 3–5 minutes max and author the package early (`vidyagym.yaml`, "
            "`plugin.py`, `tasks.py`, reusable `bridge/`, and offline tests).\n"
            f"2. Architecture & reliability invariants:\n{invariants}\n"
            "3. Run `vidyagym install <pkg>`, offline `pytest -q -m 'not live'`, live "
            "`vidyagym bridge check <id>` until `BRIDGE OK`, and `vidyagym timing calibrate <env> --write`, "
            "then stop the game (`vidyagym host stop --all`).\n"
            "4. Do NOT run full `vidyagym qualify` or `vidyagym package check` here — the next steps run them.\n"
        )

    def for_solve(
        self, goal: str, *, environment: str | None = None, resumed: bool = False
    ) -> str:
        env_label = environment or "<id>/<task>"
        if resumed:
            return (
                f"Structural verification passed for `{env_label}`. Continuing in this same session — "
                "now record at least one verified winning episode in `evidence/runs/`:\n"
                "1. Write an observation-only baseline policy at workspace root (`policies/baseline.py`). "
                "Remember `DiscreteActions` expects integer bin indices or `env.encode({...})`.\n"
                "2. Keep the game warm via `vidyagym host launch <id>` ONCE, run a 20–30 step smoke check, "
                f"then `vidyagym play {env_label} --policy policies/baseline.py:make_policy --episodes 1` "
                "(or `--policy jev`), confirm `success=True` and `vidyagym trace verify` prints `TRACES OK`, "
                "and finish with `vidyagym host stop --all`.\n"
            )
        return _load_template("solve.md").format(goal=goal, environment=env_label)

    def for_repair(
        self,
        stage: str,
        goal: str,
        *,
        diagnosis: str | None = None,
        target_env: str | None = None,
        resumed: bool = False,
    ) -> str:
        scope = (
            "Cold-boot structural/timing verification (`qualify --no-validity`)"
            if stage == "verify_structural"
            else "Build gate"
            if stage == "build_repair"
            else "Cold-boot qualification (`vidyagym qualify`)"
        )
        env_label = target_env or "<id>/<task>"
        diag = diagnosis or "(no diagnosis provided)"
        if resumed:
            return (
                f"{scope} failed with:\n{diag}\n\n"
                "Fix the root cause in this same session:\n"
                "- For launch/reset/protocol/timing/control/validity failures: fix root cause, run "
                "`vidyagym install <pkg>`, offline `pytest -q -m 'not live'`, live "
                "`vidyagym bridge check <id>` until `BRIDGE OK`, then `vidyagym host stop --all`.\n"
                "- **Do NOT run `vidyagym qualify` inside repair** — the pipeline re-runs verification "
                "automatically as soon as you exit. Do NOT delete `evidence/runs/` files.\n"
            )
        return _load_template("repair.md").format(
            stage_label=stage.upper(),
            goal=goal,
            scope=scope,
            diagnosis=diag,
            target_env=env_label,
        )

    def for_critic(
        self,
        goal: str,
        *,
        package_dir: Path | str,
        environment: str,
        contact_sheet: Path | None = None,
        qual_summary: str = "(not available)",
        allow_edits: bool = False,
    ) -> str:
        sheet_note = (
            f"`{contact_sheet}` (OPEN AND INSPECT THIS IMAGE)"
            if contact_sheet is not None
            else "(no frame archive available; inspect code & qualification report)"
        )
        edit_policy = (
            "If you find clear, minimal defects, you may apply targeted fixes, run `vidyagym install`, "
            "and leave the game stopped."
            if allow_edits
            else "Do NOT edit files during critique — return only your grounded verdict and concrete findings."
        )
        return _load_template("critic.md").format(
            goal=goal,
            package_dir=str(package_dir),
            environment=environment,
            contact_sheet_note=sheet_note,
            qual_summary=qual_summary,
            contract=_load_template("_contract.md").strip(),
            edit_policy=edit_policy,
        )


def build_stage_prompt(
    stage: str,
    user_prompt: str,
    *,
    workspace: Path,
    prototypes: list[dict[str, Any]] = (),
    diagnosis: str | None = None,
    explore_summary: str | None = None,
    environment: str | None = None,
    resumed: bool = False,
    include_explore: bool = False,
    include_solve: bool = False,
    require_solvable: bool = False,
) -> str:
    """Backwards-compatible façade over `PromptBuilder`."""
    inspector = WorkspaceInspector()
    snapshot = inspector.inspect(workspace, prototypes=prototypes)
    builder = PromptBuilder(inspector)

    if stage == "explore":
        return builder.for_explore(user_prompt, snapshot)
    if stage == "build":
        return builder.for_build(
            user_prompt,
            snapshot,
            explore_summary=explore_summary,
            resumed=resumed,
            include_explore=include_explore,
            include_solve=include_solve,
            require_solvable=require_solvable,
        )
    if stage == "solve":
        return builder.for_solve(user_prompt, environment=environment, resumed=resumed)
    if stage in ("verify", "verify_structural", "verify_full", "build_repair"):
        return builder.for_repair(
            stage,
            user_prompt,
            diagnosis=diagnosis,
            target_env=environment,
            resumed=resumed,
        )
    if stage == "audit":
        pkg_dir = snapshot.existing.package.root if snapshot.existing else workspace
        env_name = environment or (
            f"{snapshot.existing.id}/{next(iter(snapshot.existing.tasks))}"
            if snapshot.existing and snapshot.existing.tasks
            else "<id>/<task>"
        )
        return builder.for_critic(
            user_prompt,
            package_dir=pkg_dir,
            environment=env_name,
            allow_edits=True,
        )
    return ""


__all__ = ["PromptBuilder", "build_stage_prompt"]
