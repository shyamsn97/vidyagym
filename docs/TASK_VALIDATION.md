# Task validation: do nothing, random play, and agent runs

**Status:** implemented in `vidyagym/qualification/validity.py`, October 21, 2026. Defaults: 5
random episodes of up to 1,000 steps, a 60-step do-nothing episode, at least 10% of random-play
steps rewarded, and at most 50% random success. The episode count is a `vidyagym qualify` option;
the thresholds are fields of `ValidityConfig`.

A VidyaGym environment can pass every protocol check and still teach nothing. The reward might pay
for standing still, success might be unreachable, or a farmable shaping term might outweigh finishing.
This doc collects how other work catches these problems in generated tasks, and describes the checks
`vidyagym qualify` runs.

## Playing is not scripting

The tempting way to show a task is solvable is to script a controller, tune it until it reaches
the goal, and keep the script as evidence. That goes wrong:

- **It loops.** A controller that fails on one seed invites tuning the controller, then the course,
  then the controller again. That effort says nothing about whether the environment is correct.
- **It hardcodes the game.** Movement logic ends up in the skills or the package.
- **It proves the wrong thing.** A controller with exact positions can succeed even when the
  observation an RL agent sees doesn't contain enough information.

Instead the building agent plays the task itself, one decision per step, from the same
observations a policy gets (the `text` observation and the `pixels` frame), and the library records
it. If the agent can't play from the observation, the observation is the bug.

## How other work does it

| Work | How it rejects broken tasks | What shows the task can be solved |
|---|---|---|
| [Absolute Zero](https://arxiv.org/abs/2505.03335) | A proposed task must execute, and must give the same output when run twice. | The model's own solve rate over several attempts. Tasks solved never or always get zero proposer reward; otherwise the reward is 1 − solve rate. |
| [Terminal-Bench](https://deaimer.github.io/tb-docs/validation/complete-task) | An agent that does nothing must score 0.0, twice, from clean starts. | A reference solution written by the task author must score 1.0, twice. |
| [Agentic Benchmark Checklist](https://arxiv.org/abs/2507.02825) | Defines task validity (success requires the target skill) and outcome validity (the check reflects real success). Requires reporting trivial-agent scores. A do-nothing agent passed 38% of τ-bench Airline tasks. | Not prescribed; asks for a demonstrated solution path. |
| [GenSim](https://arxiv.org/abs/2310.01361) | Staged gates: syntax, then runtime errors, then a rollout. | A scripted demonstration using full simulator state must reach full reward. |
| [OMNI-EPIC](https://arxiv.org/abs/2405.15568) | Success is checked by a separate function, not by the shaped reward, so reward hacking doesn't fool it. | An RL agent is trained; untrained tasks are retried or archived as failed. |
| [AutoEnv](https://arxiv.org/abs/2511.19304) | A short rollout must not crash; each level passes a validator; stronger models must score higher than weaker ones. | The validator computes an upper bound on achievable reward. |
| [Endless Terminals](https://arxiv.org/abs/2601.16443) | Generated completion tests. | A strong model gets 16 attempts; keep the task only if at least one succeeds. |
| [MarioGPT](https://arxiv.org/abs/2302.05981) and game level-generation work | Structural checks on the level. | A generic search agent (A*) must finish the level. |

The shared pattern is a check from both sides:

1. **Nothing must not score.** A policy that does nothing must fail. This is the cheapest check and
   catches the most embarrassing bugs (Terminal-Bench, the checklist, τ-bench).
2. **Something independent must succeed.** A reference solution, a search agent, a strong model,
   or RL training.
3. **The score must agree with success.** Successful outcomes must score above failed ones
   (OMNI-EPIC, the checklist).

What varies is which witness each field can afford. Grid games can afford A*, but a generic search
over a real game's controls stops working once tasks need long, precise sequences. VidyaGym always
has a strong model on hand: the coding agent building the environment. Like Endless Terminals, it
gets a few attempts, and one win is the witness.

## The checks

`qualify` runs in stages, each only if the earlier ones passed: protocol, API (including
`spec_drives_world`), observations (frames and text follow the state), rollouts (reward terms sum
to the reward), then:

| Check | Passes when | Catches | From |
|---|---|---|---|
| `do_nothing` | The plugin's `noop_action` never succeeds and earns at most 0. | Success at reset, pay for standing still or surviving. | Terminal-Bench empty solution, checklist trivial agent |
| `random_signal` | Values are finite, episodes end, and the reward varies. | NaN, endless episodes, a reward with no signal. | Standard RL sanity checks |
| `dense_reward` | At least 10% of random-play steps carry reward. | Sparse rewards. | — |
| `not_trivial` | Random play wins at most 50% of the time. | Tasks that are free. | Absolute Zero learnability reward |
| `agent_runs` | A recorded agent run won, and every win out-earns every episode that didn't (random, do-nothing, and lost runs). | Unreachable goals, farmable shaping, penalties with the wrong sign. | Endless Terminals, checklist outcome validity |
| `decisions_matter` | At most half of the agent's recorded steps are the do-nothing action. | Steps that return mid-animation, so the player spends most steps waiting (`timing: {until: ready}` fixes it). | — |

Steps run in real time at the declared `step_hz`, so there is no step rate to chase. Before
validity, the timing stage checks that this machine keeps that schedule, renders enough frames
per decision, and delivers fresh observations. A task validated on a machine that could not keep
up says nothing about the task.

## Task and reward design rules

The task owns the initial-state family, policy-visible goal, success predicate, terminal failures,
truncation horizon, and reward. Training convenience must not redefine task success.

Bridge events are immutable facts about the transition, not rewards. A task evaluates the previous
and current state plus those events, then returns the reward, named reward terms, termination, and
metrics. Keeping those responsibilities separate lets one bridge support multiple tasks and lets
`trace verify` replay task evaluation offline.

Prefer the least gameable reward source that supports learning:

1. exact terminal success or failure;
2. game-owned events such as an objective completion;
3. bounded potential-based progress;
4. interpretable resource or time costs;
5. behavioral shaping only when its exploit risk is tested.

Displayed score is evidence, not automatically a suitable reward: it may include farming,
multipliers, or delayed accounting. For every transition, named reward terms must sum to the
reported reward; over an episode, the step rewards must agree with the replayed trace. Successful
outcomes must also outscore failed and trivial runs.

Reset validation uses a fingerprint of task-relevant start state, not only the first visible
frame. It should cover values that can leak between episodes—objective flags, inventory, RNG or
seed state, cooldowns, queued events, and held inputs where relevant. Repeated reset/action probes
must show that the declared seed and options produce the intended state and that different task
specifications actually change the world.

Semantic fields used for success need stronger evidence than shaping signals. Prefer native
events or named engine state, test inferred values across resets and contexts, and compare
terminal outcomes with an independent game-visible source when possible. Generated reward code
does not certify its own meaning; qualification evidence and human review remain necessary for
benchmark semantics.

## Agent runs

```bash
vidyagym session start <id>/<task> --seed 0 --record
vidyagym session step '{"move": 1, "jump": 0}' --repeat 10   # prints reward, text, frame path
vidyagym session end                                         # evidence/runs/<id>-<task>-seed0.json
```

A session is a background process holding one environment; each `step` is one decision by the
agent. The recording holds the seed, the reset fingerprint, the actions, and the rewards, and is
marked as written by `vidyagym session`. Each saved recording is also appended, with its hash, to
`evidence/runs/index.jsonl`. `qualify` reads exactly the logged recordings for the environment,
fails `agent_runs` if one is missing or changed (so losses can't be hidden), skips runs made with
older package code or other options (each recording stores a hash of the package's Python code
and its options), ignores files that aren't logged, and runs `vidyagym trace verify` on each
one's timed trace: the clock and limits flags agree with the recorded numbers, action and event
sequences have no gaps, frames are fresh, and the task fed the trace offline gives the same
rewards and terminations, so the numbers can't be edited. The skill limits the agent to three seeds and
forbids scripted controllers; if none can be won, the task is reported as unwitnessed.

## Cost

Five random episodes and one do-nothing episode run in real time: at 10 Hz and 200 steps an
episode that is about two minutes. Tasks with shorter `max_steps` or a faster `step_hz` take
proportionally less. Agent runs
are the only part that costs model time, and they are played once, before `qualify`.

## Not covered

- **Learnability.** One win by a strong model doesn't mean RL will learn the task. Only training
  answers that.
- **Every exploit.** `agent_runs` compares wins against the episodes that were played, not against
  exploits nobody stumbled into.
- **Whether pixels alone are enough.** The agent plays mostly from text; a pixel-only policy might
  lack information the text gave.
- **Nondeterministic games.** Recordings can't be re-run against the game there; `trace verify`
  replays the task on the recorded observations instead, which proves the rewards follow from
  what was observed but not that the game would produce the same observations again.
