STAGE: SOLVE — Goal: {goal}

Structural verification has passed for `{environment}`. Prove task solvability by recording at least one verified winning episode in `evidence/runs/`:
1. Write a clean, observation-only baseline policy factory `def make_policy(env): return lambda obs: ...` at the **workspace root** (`policies/baseline.py`, outside `vidyagym-<id>/` so package source fingerprints stay unchanged), using ONLY the public `obs` dict (`obs['state']`, `obs['pixels']`, `obs['text']`). Note: `vidyagym.make()` wraps scalar `Box` axes with `DiscreteActions` by default — return integer bin indices or convert continuous values via `env.encode({{...}})`.
2. **Keep the game warm:** launch the game ONCE up front (`vidyagym host launch <id>`); `vidyagym.make()` and `vidyagym play` automatically attach to that running instance and reset in-game via `env.reset()`.
3. Run a quick 20–30 step smoke test printing `(obs['state'], reward, info['events'])` to confirm spawns, line-of-sight, controls, events, and positive rewards fire as expected.
4. Run `vidyagym play {environment} --policy policies/baseline.py:make_policy --episodes 2` (or `--episodes N` in one call if the baseline is stochastic — NEVER cold-boot the game repeatedly in a shell `for` loop with `--episodes 1`!), confirm `success=True` and `vidyagym trace verify <trace.json>` prints `TRACES OK`.
5. Do NOT delete `evidence/runs/` files — `RunStore` automatically prioritizes your current-code recordings.
6. Stop the game (`vidyagym host stop --all`) once a verified winning run is recorded.
