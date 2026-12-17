# Developing teacher candidates

Use the same method for build and collection. The objective differs: **build**
selects a competent default, **collection** retains any qualified variant
that adds needed experience. Keep the verified package immutable during
collection. Do not edit rewards, native objectives or reset semantics to win.

1. Read the task, reset options, controls, teacher and recorded evidence.
   Note what the teacher sees that a pixel policy cannot. Establish an
   incumbent and keep evaluation lean: **1–2 dev seeds** for fast iteration
   and **1–2 held-out seeds** only after dev passes (relying on
   `vidyagym verify`'s cold unseen seeds as the final gate).
2. Use ordinary Python: `make_teacher(env)` returns a callable or an
   object with `act(obs, info)` and optional `reset(obs, info)`. Keep
   recurrent state local to the instance. Return the complete action for
   each controlled agent. Reuse working navigation, input and camera
   helpers where useful. A small teacher can remain one function.
3. State a hypothesis, change one decision, and pilot against the incumbent
   at the same cadence, scenarios and budget. Prefer supported reset
   variation before rewriting a competent controller. Record native effects
   and inspect sample clips. Same seed is not proof of identical starts.
4. For **every build trial** run `vidyagym forensics <id>/<task> --seed 501`.
   Use `-o key=value` for adapter options and separate `--out` directories per task/profile.
   The default is the task horizon. Use `--max-steps` for a capped pilot, `--speed` to override
   the matching `performance.json` recommendation. In builds (`VIDYAGYM_DEV_DIR` set),
   the first attached package-teacher trial benchmarks if missing, falling back to 1× on failure.
   Check `trials.jsonl` for outcome, peak progress, return, throughput and timing;
   inspect the latest `teacher_forensics.json` timeline and `teacher_first.mp4`,
   `teacher_best.mp4`, `teacher_final.mp4` (latest playable trial, even a loss).
   Clips use the observations at decision Hz, not wall speed. Keep matching game,
   bridge and teacher source with the results and note visual quality.
5. For build, rank native wins before progress before return, keep the
   incumbent on ties and follow the [checkpoint and verification rules](qualify-and-forensics.md).
   For collection, compare new useful events per accepted minute against
   accumulated coverage. A specialist may be useful without winning. Keep
   diagnostics, verification and locked evaluations out of training.

## Diagnose a policy

```bash
vidyagym forensics <id>/<task> --policy noop --max-steps 60 --speed 1 --json
vidyagym forensics <id>/<task> --policy random --seed 501 --max-steps 60
vidyagym forensics <id>/<task> --policy notes/candidate.py:make_teacher --seed 501
```

These probes use the same recorder but skip automatic benchmarking and keep separate
histories under `policies/` in the development directory. `noop` requires a declared
no-op action. `teacher` is the default. Only load trusted local factories.
Inspect `first_positive_step`, `reward_term_totals` and `reward_term_hits`, then the
timeline for actions, nonzero terms, event kinds and progress. For a failed idle check,
start with `measurements.do_nothing` in the verification report: it describes the
actual scored episode, which may have a different seed or length than your probe.
