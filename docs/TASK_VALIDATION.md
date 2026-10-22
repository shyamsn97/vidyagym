# Task validation: proving a task is valid without solving it

**Status:** implemented in `vidyagym/qualification/validity.py`, October 21, 2026. Defaults: 10 random
episodes, 5 stretches, 3,000 search steps per stretch, 2 repeats, at least 10% of random-play
steps rewarded, at most 50% random success from the real start, and a rank correlation of at
least 0.5 between final progress and return. The budgets (episodes, stretches, steps, repeats) are
`vidyagym qualify` options; the thresholds are fields of `ValidityConfig`.

A VidyaGym environment can pass every protocol check and still teach nothing. The reward might pay
for standing still, success might be unreachable, or a farmable shaping term might outweigh finishing.
This doc collects how other work catches these problems in generated tasks, and proposes checks that
`vidyagym qualify` runs automatically. The building agent does not write any game-specific solver
or probe for them.

## The problem with "try to solve it"

The obvious way to show a task is solvable is to solve it: script a controller, tune it until it
reaches the goal, and keep the script as evidence. In practice this goes wrong for VidyaGym:

- **It loops.** A scripted controller that fails on one seed invites tuning the controller, then the
  course, then the controller again. That effort says nothing about whether the environment is
  correct.
- **It hardcodes the game.** Per-task probes ("start one block from the goal, press forward") put
  movement logic in the skills or the package, which breaks the rule that skills stay game-agnostic.
- **It proves the wrong thing.** A controller with access to exact positions can succeed even when
  the observation an RL agent sees doesn't contain enough information to succeed.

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

### The common thread

It is not "let the agent try to solve it a few times". Only some of these use repeated solve attempts
(Absolute Zero, Endless Terminals), and there the solver is the model being trained or evaluated, not
the person building the task. The shared pattern is a check from both sides:

1. **Nothing must not score.** A policy that does nothing, or nothing relevant, must fail. This is the
   cheapest check and catches the most embarrassing bugs (Terminal-Bench, the checklist, τ-bench).
2. **Something independent must succeed.** Success is witnessed by a policy that is not the reward
   function: a reference solution, a search agent, a strong model, or RL training.
3. **The score must agree with success.** Successful outcomes must score above failed ones, ideally
   checked by something other than the shaped reward (OMNI-EPIC, the checklist).

What varies is which witness each field can afford. Terminal tasks can afford a strong model. Grid
games can afford A*. VidyaGym needs a witness that works for any game, costs only environment steps,
and needs no task-specific code.

## Why dense rewards are not enough

A dense reward makes a task easier to learn, but it does not show the task can be solved. A progress
reward on a parkour course with one gap too wide to jump climbs smoothly up to that gap and then
stops. Every step looks informative, and the goal is still unreachable.

A progress measure is still the key ingredient, used differently: as a separate, normalized signal
that lets the task be checked one stretch at a time, so nobody has to solve it end to end.

## Task-validity checks in `vidyagym qualify`

`qualify` runs in stages, each only if the earlier ones passed: protocol (reset), API (Gymnasium
conformance, reset fingerprints, idempotent close, determinism when claimed), rollouts (reward terms
sum to the reward), then the task-validity checks below. The validity checks run twice with fresh
seeds and must pass both times, like Terminal-Bench running its oracle and empty solution twice.
The building agent writes no solver or probe for any of them.

### What the task provides

- **`progress`** in `TaskResult`, from 0.0 to 1.0 every step: distance along the course, items
  collected out of K, seconds survived out of N. It is 1.0 exactly on success. It is an evaluation
  signal kept separate from the reward, the way OMNI-EPIC keeps its success check separate.
- **`success`** in `TaskResult`, true on the winning step.
- **A `start` reset option**, `Task.reset_options(seed, start)`, that begins the episode at a progress
  point: `start=0.0` is the real task, `start=0.8` is close to the goal. A started episode must look
  like one that got there by playing (same position, a plausible velocity, the same remaining
  course).
- **`noop_action`** on the plugin, the action that does nothing. Without it the do-nothing check is
  skipped, because Gymnasium has no general notion of a no-op.
- **`snapshot` and `restore`** in the bridge protocol, so search can run. Required when the world is
  static during an episode or the task state is small; random play can't cross run-ups or timed
  jumps.

The building agent decides what progress means and how to start partway. It never decides how to
win.

### The checks

| Check | Passes when | Catches | From |
|---|---|---|---|
| `progress_reported` | Every step reports progress. | Tasks that can't be checked. | — |
| `do_nothing` | The no-op policy never succeeds, earns at most 0, and never raises progress. | Success at reset, pay for standing still or surviving. | Terminal-Bench empty solution, checklist trivial agent, τ-bench |
| `random_signal` | Values are finite, progress stays in [0, 1], episodes end, and the reward varies. | NaN, endless episodes, a reward with no signal. | Standard RL sanity checks |
| `progress_truth` | Progress is 1.0 exactly on success, and `start=p` begins within one stretch of p. | A progress measure or start option that lies, which the stretch check depends on. | OMNI-EPIC separate success check |
| `dense_reward` | At least 10% of random-play steps carry reward, steps that raise progress earn more on average than steps that don't, and return rank-correlates with final progress (at least 0.5). | Sparse rewards, rewards that don't follow progress, farmable shaping. | — |
| `policy_ranking` | The best policy beats doing nothing, and search beats random play's average. | A reward that doesn't measure skill. | AutoEnv differential testing |
| `success_beats_failure` | From the same start, every win out-earns every loss. | Shaping that outweighs finishing, farming loops, penalties with the wrong sign. | Checklist outcome validity |
| `not_trivial` | Random play wins at most 50% of the time from the real start. | Tasks that are free. | Absolute Zero learnability reward |
| `stretches_witnessed` | Every stretch of the task is crossed by a witness. | Impossible gaps, unreachable goals. | Reverse curriculum, A* playability, Endless Terminals |

Passing checks report their measurements (random success rate, reward density, rank correlation,
how much of the task was witnessed), so the report shows how dense and how hard the task is, not
just that it passed.

### How stretches are witnessed

Core splits the task into stretches by start point (by default 0.0, 0.2, …, 0.8) and measures where
each start really begins. A stretch is crossed when a witness that started at or before it reaches
the next start's progress, or success for the last stretch. If every stretch is crossed, and a
started episode is equivalent to having arrived there, the whole task can be solved, even though no
single run went end to end. This is the [reverse curriculum](https://arxiv.org/abs/1707.05300) idea
(start near the goal, then move the start back), used as evidence instead of for training.

A break is reported as a location, "nothing crossed 0.60 to 0.80 (witness: random)", which points
at the bug, such as an impossible gap, instead of at a controller.

Witnesses, strongest first:

1. **Search,** when the bridge claims `snapshot` or the game is deterministic (an action prefix is
   replayed instead). It is a [Go-Explore](https://arxiv.org/abs/1901.10995)-style search with
   progress buckets as cells: return to a rarely visited cell, explore with random actions, keep the
   furthest state per bucket. It first tries the whole task from the real start, then each
   uncovered stretch, on a fixed step budget. Game level generation uses this kind of agent for
   playability, and it is much stronger than random play at precise control.
2. **Random play** from each start, on a fixed episode budget, stopping once the stretch is crossed.
   Needs nothing from the bridge; the stretch size controls how far random play has to get.
3. **A recorded play** of a stretch nothing else crossed, made with
   `vidyagym play <id>/<task> --start p --plan plan.json --record evidence/witnesses/x.json`, where
   the plan is a fixed list of actions and repeat counts. This is where the coding agent's own
   attempts (Endless Terminals' strong-model check) or a human's fit, limited to at most three
   attempts per stretch by the skill. `qualify` replays recordings when the game is deterministic
   instead of trusting their numbers.

## What the skills say instead of probes

1. Report `progress` and `success` from `evaluate()`, support a `start` reset option that begins the
   episode at a progress point as if it had been played there, and declare a `noop_action`.
2. Expose save and restore in the bridge when the game allows it, so `qualify` can use search.
3. Never write a solver, scripted controller, or per-task movement probe. Solvability is shown by
   `qualify`'s stretch witnesses.
4. When a check fails, fix the signal, the reward, the progress measure, or the course at the place the
   report names. Do not tune a controller.

## Cost

Everything `qualify` runs spends only environment steps. With the defaults (ten random episodes,
three do-nothing episodes, five stretches of up to ten episodes each, two repeats) a run is a few
thousand to a few tens of thousands of steps, fewer when random play already crosses stretches. The
Minecraft parkour environment ran 200 random steps in 2.8 seconds, so that is minutes. Search costs
more steps but no model calls. Recorded plays are the only part that costs model time, and they are
only made for stretches search and random play failed to cross.

## Not covered

- **Learnability.** Every stretch being crossable doesn't mean RL will learn the whole task. Only
  training answers that.
- **Every exploit.** `success_beats_failure` and `dense_reward` catch exploits the witnesses stumble into, not ones that need precise
  play.
- **Whether pixels are enough.** Random play and search don't look at observations, so a pixel-only
  policy might lack information these checks never needed.
- **Starts that aren't faithful.** The stretch check assumes a started episode is equivalent to one that got
  there by playing. `progress_truth` verifies the starting progress, not everything (momentum, cooldowns, inventory), so the
  task must take care that the start is realistic.
- **Tasks without a natural progress measure,** such as open-ended sandbox goals. These fall back to
  a recorded demonstration.
- **Comparing policies of different strengths.** `policy_ranking` is a weak version of AutoEnv's
  check that stronger models score higher: it only has do-nothing, random play, and search to
  compare. A real version needs trained policies.

