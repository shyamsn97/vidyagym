# VidyaGym

VidyaGym turns a game you own into a qualified
[Gymnasium](https://gymnasium.farama.org/) environment. A coding agent builds the integration;
the finished package runs without an LLM.

---

## Install

Install the `vidyagym` CLI once (Python 3.11+):

```bash
# From GitHub (puts `vidyagym` on PATH)
uv tool install git+https://github.com/shyamsn97/vidyagym

# Or from a local clone
git clone https://github.com/shyamsn97/vidyagym
cd vidyagym
uv sync --extra dev
source .venv/bin/activate
```

Check your machine and installed harnesses:

```bash
vidyagym doctor
vidyagym harnesses
```

---

## Ways to Build an Environment

Every builder surface runs the **exact same skills and `vidyagym` CLI** underneath—you always give
a plain-English instruction (e.g. *"make a slay the spire 2 environment where we face a random
boss with a random deck of cards"*).

### 1. Claude Code Plugin

Install the plugin once inside Claude Code:

```text
/plugin marketplace add shyamsn97/vidyagym
/plugin install vidyagym@vidyagym
```

Or load directly from a local clone without installing:

```bash
claude --plugin-dir /path/to/vidyagym
```

Then just prompt Claude Code in any workspace folder:
> *"Make a Slay the Spire 2 environment where we face a random boss with a random deck of cards. Everything should be configurable through the environment."*

### 2. Codex Plugin

```bash
codex plugin marketplace add shyamsn97/vidyagym
codex plugin add vidyagym@vidyagym
```

Then run `codex` in your workspace and give the same plain-English prompt.

### 3. Pi, Cursor, or Any Agent (Global or Per-Workspace Skills)

Install VidyaGym's versioned skills (first-party + curated vendored `universal-modder` skills)
into your agent's skill directory:

```bash
# Pi (~/.pi/agent/skills)
vidyagym skills install --harness pi --global

# Cursor / Codex / generic (~/.agents/skills + ~/.claude/skills)
vidyagym skills install --global

# All harnesses into one project workspace
vidyagym skills install --project ~/vidyagym-envs --harness all
```

Re-running `vidyagym skills install` automatically refreshes skills whenever `vidyagym` or its
vendored revision updates (`--force` to overwrite immediately). Then open `pi`, Cursor, or your
agent and give your plain-English prompt.

### 4. Workspace Init & Staged Build CLI (`vidyagym init` + `vidyagym build`)

Initialize a clean builder workspace (`notes/`, `.vidyagym/workflow.yaml`, skills, `AGENTS.md`),
then run a checkpointed, verification-gated `--staged` build (`explore -> build ->
verify_structural -> solve -> verify_full -> package`) or a single-shot run:

```bash
# 1. Initialize a workspace (creates notes/, .vidyagym/workflow.yaml, skills, AGENTS.md)
vidyagym init ~/vidyagym-envs/sts2
# Optionally edit ~/vidyagym-envs/sts2/.vidyagym/workflow.yaml to customize steps/budgets

# 2. Run the gated modular staged pipeline with checkpoints & bounded repair
vidyagym build \
  "make a slay the spire 2 environment where we face a random boss with a random deck of cards" \
  --dir ~/vidyagym-envs/sts2 \
  --staged \
  --max-budget-usd 15 \
  --timeout 45m

# Pause after exploration, resume later, or jump straight to a step
vidyagym build "..." --dir ~/vidyagym-envs/sts2 --staged --pause-after explore
vidyagym build --dir ~/vidyagym-envs/sts2 --staged --resume
vidyagym build "..." --dir ~/vidyagym-envs/sts2 --staged --from-stage verify_structural

# Use a preset or custom YAML workflow (e.g. default, with-train, or path/to/workflow.yaml)
vidyagym build "..." --dir ~/vidyagym-envs/sts2 --workflow with-train

# Single-shot interactive or hands-off builds (with Claude, Pi, or Codex)
vidyagym build "make a slay the spire 2 boss fight environment" --dir ~/vidyagym-envs/sts2
vidyagym build "make a slay the spire 2 boss fight environment" --dir ~/vidyagym-envs/sts2 --harness pi
vidyagym build "make a slay the spire 2 boss fight environment" --dir ~/vidyagym-envs/sts2 --harness codex
vidyagym build "make a slay the spire 2 boss fight environment" --dir ~/vidyagym-envs/sts2 --hands-off

# Inside the Docker safety sandbox (Tier 1 JVM/.NET/C++/Lua RE + build toolchains included)
vidyagym build "make a slay the spire 2 boss fight environment" --dir ~/vidyagym-envs/sts2 --staged --sandbox

# Preview workspace setup and exact pipeline without launching
vidyagym build "make a slay the spire 2 boss fight environment" --dir ~/vidyagym-envs/sts2 --staged --dry-run
```

Every build keeps local scratchpads and pipeline artifacts at the workspace root (`notes/`,
`.vidyagym/workflow.yaml`, `.vidyagym/build-runs/`), leaving the generated package
(`vidyagym-<id>/`) completely clean and ready to `pip install`, `package check`, or publish.

See [`examples/sts2/build.sh`](examples/sts2/build.sh) for a ready-to-run script.

### 5. Docker Builder Sandbox Shell (`vidyagym sandbox shell`)

If you want a manual shell inside the isolated Linux Docker container (where `/workspace` is the
only mounted folder and all game launches/captures go through the authenticated host HTTP service):

```bash
vidyagym sandbox shell --workspace ~/vidyagym-envs
builder$ claude
> I own Minecraft Java. Build a parkour learning environment.
```

Outside the sandbox, VidyaGym's **launch guard** still snapshots your game install, Steam userdata,
and `settings_dirs` before every launch and restores them when the game stops.

---

## Ways to Run & Qualify a Finished Environment

Once an environment package (`vidyagym-<id>/`) exists, **no LLM is involved**.

### Python Gymnasium Interface

```python
import vidyagym
from vidyagym.gym.policies import legal_policy

env = vidyagym.make("minecraft/parkour")
policy = legal_policy(env, seed=0)
try:
    observation, info = env.reset(seed=0)
    for _ in range(200):
        observation, reward, terminated, truncated, info = env.step(
            policy(observation, info)
        )
        if terminated or truncated:
            break
finally:
    env.close()
```

### CLI Commands

```bash
# Install / uninstall / inspect / attach / detach an environment package and its game bridge
vidyagym install ./vidyagym-minecraft
vidyagym inspect ./vidyagym-minecraft
vidyagym attach ./vidyagym-minecraft
vidyagym detach minecraft
vidyagym uninstall minecraft

# Discover installed games, adapters, and host platform support
vidyagym games list
vidyagym games scan "Slay the Spire 2"
vidyagym adapters list
vidyagym platform

# Smoke-run or play with built-in / custom observation-only policies
vidyagym run minecraft/parkour --episodes 2 --max-steps 200
vidyagym play minecraft/parkour --policy legal
vidyagym play minecraft/parkour --policy ./baseline.py:make_policy --episodes 3

# Verify live bridge, package hygiene, and full qualification
vidyagym bridge check minecraft
vidyagym package check ./vidyagym-minecraft
vidyagym qualify minecraft/parkour --require-solvable

# Inspect, render, and verify recorded episode traces
vidyagym trace show trace.jsonl --stats
vidyagym trace render trace.jsonl --out sheet.png
vidyagym trace verify trace.jsonl
```

---

## Supported Host / Game Launch Matrix

| Game platform | macOS host | Windows host | Linux host |
|---|---|---|---|
| `macos` | native | unsupported | unsupported |
| `windows` | unsupported | native | Proton via umu-launcher |
| `linux` | unsupported | unsupported | native |
| `any` | native | native | native |

`vidyagym platform` reports your host and available launch paths; `vidyagym runtime check <id>`
reports missing prerequisites.

---

## Adding a Custom Agent Harness

Subclass `BaseHarness` (`vidyagym/builder/harnesses/base.py`) and register it via the
`vidyagym.harnesses` entry-point group (or in `vidyagym/builder/harnesses/registry.py`):

```python
from vidyagym.builder.harnesses import BaseHarness, RunSpec

class MyAgentHarness(BaseHarness):
    name = "my-agent"
    binary = "my-agent"
    project_skill_dir = ".my-agent/skills"
    global_skill_dir = "~/.my-agent/skills"

    def command(self, spec: RunSpec) -> list[str]:
        cmd = [self.binary]
        if spec.prompt:
            cmd += ["-p", spec.prompt] if not spec.interactive else [spec.prompt]
        return cmd
```

---

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run lint-imports
uv run pytest                  # fast suite (~10s)
uv run pytest -m slow          # real-time timing + qualification integration tests
uv run vidyagym qualify dummy/counter
```

Current documentation:

- [Architecture](docs/ARCHITECTURE.md)
- [Environment primitives](docs/ENVIRONMENT_PRIMITIVES.md)
- [Agent workflow](docs/AGENT_WORKFLOW.md)
- [Task validation](docs/TASK_VALIDATION.md)
- [Safety, legal, and distribution](docs/SAFETY_LEGAL_AND_DISTRIBUTION.md)
- [Bridge protocol](vidyagym/runtime/bridge/PROTOCOL.md)
- [Cloud & GPU deployment](vidyagym/deploy/README.md)
