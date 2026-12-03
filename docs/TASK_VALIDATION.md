# Task validation: do nothing, random play, and agent runs

**Status:** implemented in `vidyagym/gym/qualification/validity.py`. Defaults: up to 5 random
episodes (capped by wall-clock budget `max_random_seconds` for slow real-time tasks, with
`min_episodes=2`), a do-nothing rollout (reused from `TimingChecks` when timing also runs),
positive reward required on random play, and optional hard solvability gating via
`--require-solvable` (default in `--staged` builds).

A VidyaGym environment can pass every protocol check and still teach nothing. The reward might pay
for standing still, success might be unreachable, or a farmable shaping term might outweigh finishing.
This doc collects how other work catches these problems in generated tasks, and describes the checks
`vidyagym qualify` runs.

## Proving solvability cleanly (observation-only policies, not hand-playing)

Hand-playing step-by-step in `vidyagym session` is slow, expensive (hundreds of LLM turns), and
impractical on real-time games; meanwhile a cheat script that reads private simulator memory proves
nothing about whether the public observation carries enough signal.

Instead, VidyaGym verifies solvability through **`vidyagym play`**:

1. **Observation-only baseline policy** (`vidyagym play <env> --policy path/to/baseline.py:make_policy --episodes 3`):
   a small policy factory `def make_policy(env): return lambda obs: ...` that reads **only** the
   public `obs` dict (`obs["state"]`, `obs["pixels"]`, `obs["text"]`) and returns legal actions.
   Works on every machine with zero external API keys and runs at full step rate on real-time games.
2. **VLM policy (`--policy jev`)** when `vidyagym[jev]` is installed and step rate permits VLM latency.

Every `vidyagym play` recording is timed, hashed into `evidence/runs/index.jsonl`, and replayed
offline by `vidyagym trace verify` during qualification — forged or hand-edited traces fail.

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

| Check | Tier | Passes when | Catches |
|---|---|---|---|
| `reset` | Required | Cold launch succeeds and `task.start_matches(state)` passes (when defined). | Broken launch, main menu / unready start state, unspawned entities. |
| `action_effect` | Required | Every control key in a `Dict` action space causes a measurable response (`Δstate`, `Δevents`, or `Δpixels`) vs `noop_action`. | Dead/unwired buttons or aim axes, unfocused X11 window. |
| `game_untouched` | Required | Launch guard restores game install, Steam userdata, and `settings_dirs` cleanly after cold launch. | Unreverted edits or leaks into protected game directories. |
| `random_signal` | Required | Values are finite, episodes end, reward varies, and **at least some positive reward occurs** (negative costs alone fail). | NaN, endless episodes, flat or penalty-only reward. |
| `dense_reward` | Advisory | Positive reward terms fire across random-play steps. | Overly sparse rewards. |
| `agent_runs` | Advisory (Required with `--require-solvable`) | A verified `vidyagym play` run won, and every win out-earns every non-winning episode (random, do-nothing, and lost runs). | Unreachable goals, farmable shaping, penalties with the wrong sign. |
| `decisions_matter` | Advisory | At most half of the recorded steps are the do-nothing action. | Steps that return mid-animation (`timing: {until: ready}` fixes it). |

Non-gating measurements (`do_nothing_return`, `random_wins`, `random_mean_return`,
`positive_reward_steps`, `reward_term_hits`, `agent_best_return`, `observe_p99_ms`, `steps_per_s`)
are always recorded in the qualification report.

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
# Observation-only baseline policy (works on any machine, real-time or turn-based)
vidyagym play <id>/<task> --policy path/to/baseline.py:make_policy --episodes 3

# Or VLM policy when vidyagym[jev] is installed
vidyagym play <id>/<task> --policy jev --episodes 3
```

Each `vidyagym play` recording stores the seed, reset fingerprint, timed trace, actions, and
rewards, and is marked as written by `vidyagym play`. Each saved recording is appended, with its
hash, to `evidence/runs/index.jsonl`. `qualify` reads exactly the logged recordings for the
environment, fails `agent_runs` if one is missing or altered (so losses can't be hidden), skips
runs made with older package code or different options (each recording hashes the package's Python
code and options), ignores unlogged files, and runs `vidyagym trace verify` on each trace: clock
and limits agree with recorded numbers, action and event sequences have no gaps, frames are fresh,
and replaying the task offline reproduces the exact rewards and terminations so numbers can't be
forged.

## Cost

`TimingChecks` and `Qualification.frames` / `TaskValidity` share the same random and do-nothing
rollouts so the game is not stepped redundantly, and `action_effect` exits early per control axis
as soon as step 1 or 2 proves a response. Slow real-time (`until: period`) random rollouts are
also bounded by `ValidityConfig.max_random_seconds` (with `min_episodes=2`). In `--staged` builds,
structural checks (`qualify --no-validity`) run first before `solve` and full `qualify --require-solvable`.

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
