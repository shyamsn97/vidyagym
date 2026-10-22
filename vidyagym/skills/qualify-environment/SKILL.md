---
name: vidyagym-qualify-environment
description: Qualify a VidyaGym environment against the live game and record evidence, including task validity (valid and solvable without solving it). Use after the bridge, plugin, and task work, before packaging or calling it done.
---

# Qualify an environment

Qualification is executable; never write its results by hand.

```bash
vidyagym bridge check <id> --wait 600     # protocol: handshake, reset fingerprint, step seq/ticks
vidyagym qualify <id>/<task> --output vidyagym-<id>/evidence/qualification.json
cd vidyagym-<id> && pytest && pytest -m live
```

Stop any instance you started (`vidyagym host stop`) first: `qualify` then launches the game once,
which proves a cold start, reuses it for every check, and stops it at the end. Run it in the
foreground with your shell tool's timeout at its maximum, and read the result before doing
anything else. It prints a `[qualify]` line as each check and search finishes, with the
measured `steps/s`; task validity is capped by `--time-budget` (default 360 s), so the whole run
fits in under ten minutes. If the step rate is low (tens per second), fix the bridge's stepping
first (`vidyagym-build-game-bridge`, Timing): a slow bridge gets a cut-short search.

## Stages

Checks run in stages; a stage runs only if the earlier ones passed, so a failure points at one
layer.

1. **Protocol:** reset works and the observation fits the spaces.
2. **API:** Gymnasium conformance, reset fingerprints, idempotent close, and determinism when
   `hello` claims it. `spec_drives_world` resets with the task's specs for two seeds: different
   specs must build different worlds (different fingerprints) and `info.built` must match what
   was sent. A failure means task data is hardcoded in the bridge; move it into `tasks.py` and
   build what `reset` sends. It is skipped only if the task ignores the seed.
3. **Frames:** under random play, `frames_change` (frames are not all identical) and
   `frames_follow_state` (the frame changes on steps where the state changes). A failure means
   the bridge sends a placeholder or a stale frame; render after the action and send that.
4. **Rollouts:** each step's reward terms sum to the reward.
5. **Task validity**, run twice with fresh seeds (`--repeats`); both runs must pass:
   - `progress_reported`: the task returns `progress` every step.
   - `do_nothing`: the plugin's `noop_action` never succeeds, earns nothing, and makes no progress.
   - `random_signal`: values are finite, episodes end, and the reward is not constant.
   - `progress_truth`: progress is 1.0 exactly on success, and `start=p` begins near `p`.
   - `dense_reward`: enough steps carry reward, steps that make progress earn more than steps that
     don't, and return rises with the progress an episode reached.
   - `policy_ranking`: something beats doing nothing, and search beats random play.
   - `success_beats_failure`: from the same start, every win out-earns every loss.
   - `not_trivial`: random play doesn't win too often from the real start.
   - `stretches_witnessed`: the task is split by start point, and each stretch is crossed by a
     witness. Search is used when the bridge claims `snapshot` or `deterministic`; otherwise
     random play. Recorded witnesses in `evidence/witnesses/` also count.

Passing checks print their measurements (success rates, reward density, rank correlation).

## When a check fails

The detail says where: "nothing crossed 0.60 to 0.80", "a failed episode earned 5, a successful one
only 2.5". Fix that place:

1. `dense_reward`: measure progress from a continuous quantity (distance to the goal), not
   milestones, and pay its increase every step (`vidyagym-design-task-and-reward`);
2. `stretches_witnessed` with `witness: random`: implement `snapshot`/`restore` in the bridge so
   search runs (`vidyagym-construct-and-verify-reset`), then rerun;
3. the reward, the progress measure, or the `start` option in `tasks.py`;
4. the course in `tasks.py` (an impossible gap is a real bug), or how the bridge builds it;
5. capability claims in `hello`, lowered to what was measured.

Only if those fail, witness the stretch yourself with a fixed action plan:

```bash
vidyagym play <id>/<task> --start 0.6 --plan plan.json --record evidence/witnesses/s3.json
```

`plan.json` is a list of `{"action": ..., "repeat": N}` segments. This is a budgeted check, not a
controller to develop: at most three attempts per stretch. If none crosses it, report the stretch
as unwitnessed instead of tuning further. Recorded witnesses are replayed by `qualify` when the
game is deterministic.

Never write a solver, delete a failing test, edit `evidence/` by hand, or claim a capability to
make a check pass or skip.
