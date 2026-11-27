---
name: vidyagym-qualify-environment
description: Qualify a VidyaGym environment against the live game and record evidence: protocol and API checks, do-nothing and random play, and recorded runs of you playing the task. Use after the bridge, plugin, and task work, before packaging or calling it done.
---

# Qualify an environment

Qualification is executable; never write its results by hand.

```bash
vidyagym bridge check <id>     # protocol checks; launches the game if it isn't running
# play the task yourself (below), then:
vidyagym qualify <id>/<task> --output vidyagym-<id>/evidence/qualification/<task>.json
cd vidyagym-<id> && pytest && pytest -m live
```

Keep the game running: every command reuses it, and only reinstalling the mod restarts it.
`qualify` takes a minute or two; run it in the foreground and read the result before doing
anything else. It prints a `[qualify]` line per check. Before qualifying on a new machine, run
`vidyagym timing calibrate <id>/<task>`: if the declared `step_hz` doesn't fit, lower it in
`vidyagym.yaml` (or `--write` it for this host only) rather than letting steps run late.

## Play the task

`qualify` needs proof that the task can be won: recordings of you playing it. A session keeps
the environment open between your commands; each step prints the reward, the task's text
observation, and the path to the frame.

```bash
vidyagym session start <id>/<task> --seed 0
vidyagym session step '{"move": 1, "jump": 0}' --repeat 10
#   step 10  reward +0.0250  total +0.2500
#   text: You are at x=10. The next gap is 2 blocks ahead, 3 wide. The goal is 30 ahead.
#   frame: .vidyagym/session/step0010.png
vidyagym session step '{"move": 1, "jump": 1}' --repeat 4
#   step 14  ...  END fell success=False
vidyagym session reset              # saves that attempt, starts again in about a second
#   saved: evidence/runs/<id>-<task>-seed0.json
vidyagym session reset --seed 1     # or try another layout
vidyagym session end                # saves the last attempt; the game keeps running
```

- Decide each action from the text; open the frame when the text isn't enough or something looks
  wrong. If the text doesn't tell you what you need to play, fix `describe` in `tasks.py`.
- Retry with `session reset`, never by ending and starting a new session. Every attempt is
  saved; never move or delete files in `evidence/runs/`.
- `session reset` also picks up edits to the package's Python code, and takes `--option` to
  try other settings (`--option 'task_kwargs={ante: 3}'`), without restarting the game. Only
  runs made with the current code and the options `qualify` uses count; older ones are listed
  as ignored.
- A dict action can leave out keys; they take their do-nothing value
  (`vidyagym session step '{"kind": 1}'`).
- Try out a new mechanic (how high a jump goes, what an item does, how long an animation runs)
  in the session too. Don't open your own socket to the bridge or write a test script; if the
  session can't show what you need, add it to the observation `text` or `info`.
- Win it yourself step by step first. Then `vidyagym play` records further attempts without a
  turn per step: `--policy legal` (random legal moves, a baseline), `--policy jev` (a fast model
  choosing among the task's `legal_actions`; needs DecisionWorld), or
  `--policy policies/win.py:factory`, where `factory(env)` returns `act(observation)`. Use it to
  re-record wins after a code change. Keep policy files outside `src/`.
- If about ten attempts over up to three seeds can't win, stop and report the task as
  unwitnessed, with what blocked you (an impossible gap, a broken control, a reward that ends
  the episode early).
- Recordings are tied to a hash of every `.py` file in the package's Python package. Finish the
  Python before recording wins; edits to the manifest, docs, or bridge don't invalidate them.

Recordings are written only by `vidyagym session` and `vidyagym play`, which log each one in
`evidence/runs/index.jsonl`. `qualify` reads exactly the logged recordings, fails if any is
missing or edited, and runs `vidyagym trace verify` on each one's timed trace (clock, limits,
sequence, fresh frames, rewards replayed offline). Check a recording yourself with
`vidyagym trace verify evidence/runs/<file>.json --frames`.

Look at traces and recordings with these commands rather than your own scripts:

```bash
vidyagym trace show <trace>                         # per episode: steps, return, end, errors
vidyagym trace show <trace> --errors                # each failed step with its error message
vidyagym trace show <trace> --step 1:27             # one step in full (1:0 is episode 1's reset)
vidyagym trace show <trace> --stats --by action.kind
vidyagym trace render <recording> --out /tmp/run.png    # contact sheet of frames; .apng/.mp4/.gif to watch
vidyagym qualify --show evidence/qualification/<task>.json
```

Only the adapter's `act` and `observe` are guarded: an exception there ends the episode as
`adapter_error`, with the message in the step's `error` (`trace show --errors`). An exception in
task code (`describe`, `evaluate`) raises normally. A trace whose episodes ran on a new bridge
connection says so: the game restarted or was relaunched mid-recording.

## Stages

Checks run in stages; a stage runs only if the earlier ones passed, so a failure points at one
layer.

1. **Protocol:** reset works and the observation fits the spaces.
2. **API:** Gymnasium conformance, reset fingerprints, idempotent close, and determinism when
   `hello` claims it. `spec_drives_world` resets with the task's specs for two seeds: different
   specs must build different worlds (different fingerprints) and `info.built` must match what
   was sent. A failure means task data is hardcoded in the bridge; move it into `tasks.py` and
   build what `reset` sends.
3. **Observations:** under random play, `frames_change` (frames are not all identical),
   `frames_follow_state` (the frame changes when the state changes), and `text_follows_state`
   (`describe` changes when the state changes). A frame failure means the window capture shows
   the wrong window or a game that stopped drawing (covered, minimized, a menu over the view); a text failure means `describe` doesn't use the state.
4. **Rollouts:** each step's reward terms sum to the reward.
5. **Timing** (the game runs live; see `docs/REAL_TIME_STEPPING.md`):
   - `schedule`: periods hold their length and few steps are late.
   - `frame_rate`: the game renders at least `min_fps` (3 x `step_hz` by default).
   - `frame_age`: observations are younger than a period.
   - `latency`: the plugin's `probe_action` shows up in `probe_region` (skipped without one).
   - `observe_is_latest`: observe replies are as fresh as they claim.
   - `fps_dependent_physics`: the game moves the same at 30 and 60 fps (needs `physics_probe`).
   The report's `timing_profile` (p50/p99 per measurement) goes into `EVIDENCE.md`.
6. **Task validity:**
   - `do_nothing`: the plugin's `noop_action` never succeeds and earns nothing.
   - `random_signal`: values are finite, episodes end, and the reward is not constant.
   - `dense_reward`: at least 10% of random-play steps carry reward.
   - `not_trivial`: random play doesn't win too often.
   - `agent_runs`: a recorded run won, and every win out-earns every episode that didn't.
   - `decisions_matter`: at most half of the recorded steps are the do-nothing action.

## When a check fails

Fix the place the detail names, then rerun:

1. `do_nothing`: remove reward for staying alive or standing still.
2. `dense_reward`: pay progress toward the goal every step, from a continuous quantity
   (`vidyagym-design-task-and-reward`).
3. `not_trivial`: make the task longer or harder in `tasks.py`.
4. `agent_runs` "success must out-earn every failure": a reward that can be farmed; cap progress
   at the best reached so far and make success worth more.
5. `decisions_matter`: steps return before the game accepts input; set
   `timing: {until: ready}` and report `ready` from the bridge (`vidyagym-build-game-bridge`,
   Timing).
6. `schedule` or `frame_rate`: the machine can't keep up. Lower `step_hz` (calibrate suggests
   one), close other programs, or cap the game's frame rate with `timing: {fps_cap: N}`.
7. `frame_age` or `observe_is_latest`: the bridge replies with an old frame; keep the newest
   frame from a capture hook and report its real age.
8. `agent_runs` "trace verify failed": the named check failed on that recording; rerun
   `vidyagym trace verify` on it for the detail.
9. Capability claims in `hello`, lowered to what was measured.

Never delete a failing test, edit `evidence/` by hand, or claim a capability to make a check pass
or skip.
