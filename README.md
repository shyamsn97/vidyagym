# VidyaGym

Agent-built, qualified Gymnasium environments for games you own.

VidyaGym gives Claude Code first-party skills for creating game-side mods/bridges, separately installable
adapter plugins, task recipes, and evidence-backed Environment Bundles. Training and evaluation use a
deterministic runtime and never require an LLM.

The project is in early development. The first executable SDK slice includes:

- backend-neutral asynchronous adapter contracts;
- Python entry-point adapter discovery;
- a shared Gymnasium façade through `vidyagym.make()`;
- a deterministic dummy adapter with seeded synchronization, reset, event, and crash faults;
- executable qualification;
- project-scoped Claude Code skill installation;
- curated universal-modder tools and references vendored under the MIT license.

```bash
uv sync --extra dev
uv run vidyagym doctor
uv run vidyagym adapters list
uv run vidyagym qualify dummy/counter
uv run vidyagym skills install --project .
```

```python
import vidyagym

env = vidyagym.make("dummy/counter")
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(1)
env.close()
```

The target Builder experience is a request such as:

> I installed Minecraft on my Mac. Make a cool learning environment.

Claude follows VidyaGym's skills, generates a Minecraft mod/bridge and adapter plugin outside the core
package, qualifies it against the real game, and leaves an environment usable through
`vidyagym.make("minecraft", task="...")` after Claude exits.

See [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).