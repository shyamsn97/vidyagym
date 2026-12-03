# Architecture

VidyaGym has one product path: a builder creates an environment package, a host operates the
game, the runtime exposes it as Gymnasium, and qualification checks the result. The package is
the durable boundary between building and running.

## Domains

- **Schemas** (`vidyagym/schemas`) are the dependency floor: shared platform, resolution, and
  public data models.
- **Gym** (`vidyagym/gym`) owns `make()`, the environment contract, `VidyaEnv`, wrappers,
  timing, policies, sessions, traces, and qualification.
- **Runtime** (`vidyagym/runtime`) owns real-game operations: `bridge/`, `host/`, `launch/`,
  and `capture/`. It consumes small runtime specifications instead of interpreting package YAML.
- **Package** (`vidyagym/package`) loads manifests, projects runtime inputs, composes plugins,
  installs bridges, and owns generated package documentation and templates.
- **Builder** (`vidyagym/builder`) owns game discovery, pluggable coding-agent harnesses
  (`harnesses/`, `workspace.py`), declarative modular workflows (`workflow.py`, `workflows/*.yaml`,
  `steps.py`, `pipeline.py`), the Docker sandbox, and agent skills. A finished environment
  does not depend on builder behavior. Workspace build artifacts (`notes/`, `.vidyagym/workflow.yaml`,
  `.vidyagym/build-runs/`) live at the workspace root, keeping `vidyagym-<id>/` clean and directly
  shippable.
- **CLI** (`vidyagym/cli`) wires commands to library calls and renders output.

The enforced dependency direction (`import-linter`) is:

```text
schemas
  ↑       ↑
 gym    runtime
   ↑      ↑
     package
        ↑
      builder
```

## Typed seams

`Manifest` is the source schema, while runtime code receives immutable projections:
`BridgeSpec`, `LaunchSpec`, `LaunchOptions`, and `CaptureOptions` from
`vidyagym.runtime.specs`.

`GameOperations` binds `launch()` and `capture()` to one approved package.
`vidyagym.package.plugin.plugin_from_manifest()` is the composition root: it loads the manifest,
builds the plugin descriptor, creates the runtime specs and bound operations, and constructs
`BridgeAdapter`.

For sandboxed or remote work, `PackageCatalog` resolves a package ID to trusted specs on the
host. Requests carry the ID and typed per-call options (`vidyagym.runtime.host.models`), never
an arbitrary root or launch command. Local, remote, and server host implementations remain
separate security and transport components sharing those typed models.

The canonical wire specification is
[`vidyagym/runtime/bridge/PROTOCOL.md`](../vidyagym/runtime/bridge/PROTOCOL.md).

The supported launch paths are native execution on a matching host and Proton for Windows games
on Linux. Host guards restore game and settings files after a run; the host service enforces
workspace package approval.

## End-to-end flow

Every builder entry point (Claude Code plugin, Codex plugin, Pi/Cursor skills, `vidyagym build`,
or `vidyagym sandbox shell`) converges onto the same skills and `vidyagym` CLI, producing a
standalone package (`vidyagym-<id>/`). At runtime, `vidyagym.make()` loads that package with no
LLM involved.

```mermaid
flowchart TB
    subgraph ENTRY["Build-Time Entry Points (all take a plain-English prompt)"]
        P1["Claude Code / Codex Plugin\n.claude-plugin/plugin.json"]
        P2["Pi / Cursor / Global Skills\nvidyagym skills install --harness pi -g"]
        P3["One-Command CLI\nvidyagym build '<prompt>' --harness claude|pi|codex"]
        P4["Docker Sandbox Shell\nvidyagym sandbox shell --workspace <dir>"]
    end

    subgraph BUILDER["vidyagym/builder/"]
        WB["workspace.py: WorkspaceBuilder\n+ harnesses/base.py: SkillBundle.sync()"]
        WF["workflow.py + steps.py + pipeline.py\n(declarative YAML workflows & PipelineStep plugins)"]
        AH["harnesses/{claude,codex,pi,cursor}.py\nAgentHarness.command(RunSpec)"]
        SB["sandbox/run.py: run_sandbox()\n(optional --sandbox: Docker + HostServer)"]
    end

    AGENT["Coding Agent Process\n(claude / codex / pi / cursor)\nreads vidyagym/builder/skills/"]

    subgraph CLI["vidyagym/cli/ (thin wiring)"]
        C_SCAN["games scan / new / install / package check"]
        C_LIVE["host launch / bridge check / session / qualify"]
    end

    PKG[("Generated Package\nvidyagym-sts2/\n• vidyagym.yaml\n• bridge/ (game mod)\n• plugin.py + tasks.py\n• evidence/")]

    subgraph RUNTIME_CALL["Run-Time (Zero LLM)"]
        USER_PY["vidyagym.make('sts2/boss')\nvidyagym/gym/api.py:make()"]
        REG["vidyagym/gym/registry.py:get_plugin()\nentry point 'vidyagym.adapters'"]
        COMP["vidyagym/package/plugin.py\nplugin_from_manifest()"]
        ENV["vidyagym/gym/env.py:VidyaEnv\n+ gym/wrappers.py (Record, DiscreteActions)"]
    end

    subgraph HOST_LAYER["vidyagym/runtime/ (Operating the Real Game)"]
        BA["bridge/adapter.py: BridgeAdapter\n+ bridge/connection.py + bridge/client.py"]
        OPS["package/plugin.py: BoundGameOperations\n→ runtime/host/{local,remote,server}.py"]
        LAUNCH["launch/game.py: Game.launch()\n+ launch/guard.py: Guard.take()/restore()"]
        CAP["capture/core.py: WindowCapture"]
        GAME(("Real Game + Mod Bridge\nTCP JSONL on localhost:<port>"))
    end

    P1 --> AGENT
    P2 --> WB --> AGENT
    P3 --> WB --> AH --> AGENT
    P3 -. "--sandbox" .-> SB --> AGENT
    P4 --> WB --> SB --> AGENT

    AGENT --> C_SCAN --> PKG
    AGENT --> C_LIVE --> BA

    PKG -. "pip install -e ." .-> REG
    USER_PY --> REG --> COMP --> ENV
    COMP --> BA
    COMP --> OPS
    ENV -->|"reset() / step()"| BA
    BA -->|"launch() / capture()"| OPS
    OPS --> LAUNCH --> GAME
    OPS --> CAP --> GAME
    BA <-->|"TCP JSONL\nhello / reset / act / observe"| GAME
```

### Build-time code path

1. Entry script or user command invokes `vidyagym build "<plain-English prompt>" --dir <dir>`
   (or opens Claude Code / Codex / Pi / Cursor directly with VidyaGym's plugin/skills loaded).
2. `vidyagym/cli/build.py:build_environment()` resolves the harness via
   `vidyagym/builder/harnesses/registry.py:get_harness()` and calls
   `vidyagym/builder/workspace.py:WorkspaceBuilder.launch()`.
3. `WorkspaceBuilder.prepare()` syncs versioned skills (`SkillBundle.sync()`, combining
   `vidyagym/builder/skills/` and curated `vidyagym/vendor/universal_modder/skills/`) and writes
   the managed `AGENTS.md` / `CLAUDE.md` briefing.
4. `AgentHarness.command(RunSpec)` builds the invocation (`claude`, `pi`, `codex`) and runs it
   directly on the host—or inside Docker via `vidyagym/builder/sandbox/run.py:run_sandbox()` when
   `--sandbox` is passed.
5. The coding agent follows `build-learning-environment/SKILL.md` and calls `vidyagym`:
   - `vidyagym games scan` → `vidyagym/builder/discovery.py:scan_game()`
   - `vidyagym new` → `vidyagym/package/scaffold.py:create_package()`
   - `vidyagym install` → `vidyagym/package/install.py:install()`
   - `vidyagym bridge check` → `vidyagym/runtime/bridge/check.py:check_bridge()`
   - `vidyagym session` → `vidyagym/gym/session.py:Session`
   - `vidyagym qualify` → `vidyagym/gym/qualification/runner.py:qualify()`
   - `vidyagym package check` → `vidyagym/package/check.py:check_package()`

### Run-time code path (zero LLM)

1. `vidyagym.make("<id>/<task>")` enters `vidyagym/gym/api.py:make()`.
2. `vidyagym/gym/registry.py:get_plugin()` loads the package's `vidyagym.adapters` entry point.
3. The plugin is assembled by `vidyagym/package/plugin.py:plugin_from_manifest()`, which loads
   `vidyagym.yaml`, projects `BridgeSpec` / `LaunchSpec` (`vidyagym/runtime/specs.py`), binds
   `BoundGameOperations`, and constructs `BridgeAdapter` (`vidyagym/runtime/bridge/adapter.py`).
4. `make()` builds `VidyaEnv` (`vidyagym/gym/env.py`) and applies configured wrappers from
   `vidyagym/gym/wrappers.py` (`DiscreteActions`, `Record`, etc.).
5. `env.reset(seed=...)` opens `BridgeConnection` → `BoundGameOperations.launch()` →
   `LocalHost` / `RemoteHost` → `Game.launch()` (taking a `Guard` snapshot first) → TCP JSONL
   `reset` + `WindowCapture` frame.
6. `env.step(action)` sends `act` + `observe`, validates ordering (`vidyagym/gym/validation.py`),
   evaluates `Task.evaluate()`, and records timing/traces.
7. `env.close()` closes the bridge, stops the tracked game PID/process group, and runs
   `Guard.restore()` to restore game and settings files.

### Example tracing both paths

```bash
# 1. Build from a plain-English prompt (builder/ -> harnesses/ -> coding agent -> cli/)
./examples/sts2/build.sh --harness claude
```

```python
# 2. Run the resulting package (gym/api.py -> package/plugin.py -> runtime/)
import vidyagym
from vidyagym.gym.policies import legal_policy

env = vidyagym.make("sts2/boss")
policy = legal_policy(env, seed=0)
try:
    obs, info = env.reset(seed=0)
    for _ in range(50):
        obs, reward, terminated, truncated, info = env.step(policy(obs, info))
        if terminated or truncated:
            break
finally:
    env.close()
```
