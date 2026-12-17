# Policies, Trajectory Recording & Training Reference

## 1. Built-in & Custom Policies (`vidyagym play`)

`vidyagym play <id>/<task> --policy <spec> --episodes 3` accepts:
- `"random"` — uniform valid actions (`vidyagym.gym.policies:random_policy`)
- `"legal"` — uniform over dynamic `env.legal_actions` (`vidyagym.gym.policies:legal_policy`)
- `"jev"` — System-1 / VLM policy (`vidyagym.gym.policies.jev:jev`, requires `pip install "vidyagym[jev]"`)
- `"pkg.teacher:make_teacher"` or `"path/to/policy.py:factory"` — any custom Python policy factory `factory(env, **kwargs)`
- `"path/to/policy.pt"` — trained pure-PyTorch checkpoint (`vidyagym.train.policy:load_checkpoint_policy`)

---

## 2. Trajectory Recording (`Record` Wrapper & `vidyagym trace`)

`vidyagym.make("<id>/<task>", record=True, record_pixels=True)` wraps the env with `Record`:
- Natively supports both single-agent scalar rewards and **multi-agent dict rewards** (`{aid: float}`).
- With `record_pixels=True`, stores deduplicated per-agent frame digests (`line["frames"] = {aid: hash}`) and writes all RGB frames (including all `N` POVs for multi-agent envs) into `<trace>.frames.npz`.
- Verify recorded rollouts offline without launching the game:
  ```bash
  vidyagym trace verify path/to/trace.json --frames
  ```
- Load recorded `.json` + `.frames.npz` traces directly in PyTorch via `vidyagym.train.TraceDataset.from_traces(paths, codec)`.

---

## 3. Pure-PyTorch BC + PPO Training (`vidyagym train`)

Requires `pip install "vidyagym[train]"` (`torch>=2.2`, zero SB3). Works identically for **1-agent and N-agent** (`N`-POV parameter-sharing) environments across `Discrete`, `MultiDiscrete`, `MultiBinary`, `Box`, and `Dict` action spaces.

```bash
# Teacher BC warm-start + CleanRL-style PPO fine-tuning + checkpoint reload + 1x held-out eval
vidyagym train <id>/<task> --teacher auto --train-seeds 1101,1102 --ppo-seeds 1201 \
  --val-seeds 6101 --eval-seeds 9101 --out runs/<id>-smoke

# Evaluate a saved .pt checkpoint on held-out seeds
vidyagym train-eval <id>/<task> runs/<id>-smoke/policy.pt --seeds 9101,9102
```

**3-tier seed discipline:** Keep seed ranges strictly disjoint across:
- **Train / BC demos:** e.g. `1000..4999`
- **Validation / `qualify` / `forensics`:** e.g. `5000..7999`
- **Locked final eval (1x real-time):** e.g. `9000..9999`
