# VidyaGym

Agent-built, qualified Gymnasium environments for games you own.

You describe the environment you want; a coding agent of your choice (Claude Code, Codex, pi, ...),
following VidyaGym's skills, writes the game-side bridge, the Python package, and the task, qualifies
it against the real game, and leaves a registered environment that `vidyagym.make()` returns.
Training and evaluation never need an LLM.

```bash
vidyagym sandbox shell --workspace ~/vidyagym-envs
builder$ claude          # preinstalled; or add others with --install "npm i -g @openai/codex"
> I have Minecraft Java on my Mac. Make a Minecraft parkour learning environment.
```

The agent runs in a Docker sandbox that sees only the workspace; VidyaGym writes the briefing to the
workspace `AGENTS.md` and the skills to `.agents/skills/`, so any agent finds them. Logins persist in
a Docker volume. Games run on your machine through a small host service that launches only packages
declared in that workspace. For a headless run, pass the agent's non-interactive command with `-c`
and forward its API key with `--env`; when it exits, the sandbox reports whether each package
passes `vidyagym package check`. You can also skip the sandbox: `vidyagym skills install`, then
run any agent in the workspace directly.

The result is a package directory with a generated `INSTALLATION.md` that any person or agent can
follow:

```python
import vidyagym

env = vidyagym.make("minecraft/parkour")             # launches the game if needed
obs, info = env.reset(seed=0)                        # {"pixels": HxWx3 uint8, "state": {...}}
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
env.close()                                          # stops the game
```

## What is in the library

- Three interfaces (`GameAdapter`, `Task`, `AdapterPlugin`) and `VidyaEnv`, which validates every
  observation (epochs, action sequence, events), steps the live game on a real-time decision clock
  configurable per call (`make(..., timing=...)`), and returns the Gymnasium five-tuple.
- Wrappers in `vidyagym.wrappers`. `make()` applies `Record`, which saves every episode to
  `~/.vidyagym/runs/<id>-<task>/` as the trace `vidyagym trace show`, `trace render`, and
  `qualify` read (`record=False` to turn it off, a directory to save elsewhere,
  `record_pixels=True` for frames). Sessions, `play`, and `trace record` record through it too.
- One [bridge protocol](docs/BRIDGE_PROTOCOL.md) for every game mod, with a generic `BridgeAdapter`,
  a reference fake bridge, and `vidyagym bridge check`.
- Launchers chosen from the game's platform and your OS: native, CrossOver (Windows games on macOS),
  or Proton via umu-launcher (Windows games on Linux).
- The generated package layout, manifest schema (`vidyagym schema`), `vidyagym new`, `install` /
  `uninstall` with receipts and stable error codes, generated docs, and `vidyagym package check`.
- Executable qualification (`vidyagym qualify`), including task validity: doing nothing, random
  play, and replayed runs of the building agent playing through `vidyagym session` show the reward
  is dense and honest and the task can be won ([docs/TASK_VALIDATION.md](docs/TASK_VALIDATION.md)).
- A deterministic dummy adapter with seeded faults.
- `vidyagym platform`: host OS and launchers, and a game's platform detected from executable headers.
- First-party agent skills as plain markdown, and curated universal-modder references (MIT).

```bash
uv sync --extra dev
uv run vidyagym doctor                 # host OS, launchers, Docker
uv run vidyagym qualify dummy/counter
uv run pytest
```

See [docs/ENVIRONMENT_PRIMITIVES.md](docs/ENVIRONMENT_PRIMITIVES.md) for how the pieces fit.
