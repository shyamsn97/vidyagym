# Reward, Task Semantics, and Validation

## 1. The hardest part is not `step()`

Sending input and returning an image is mechanical. The difficult questions are:

- What task is the agent actually solving?
- Which state is legitimately observable?
- When did an event happen relative to the action?
- Does reset produce the intended initial-state distribution?
- Can the policy increase reward without accomplishing the goal?
- Does success in the adapter correspond to success in the game?

The Builder therefore treats task semantics and validation as first-class artifacts.

## 2. Task contract

```yaml
id: minecraft.obtain_iron_pickaxe.v2
substrate: minecraft-java-1.21.x
instruction: "Obtain an iron pickaxe."
initial_state:
  generator: fresh_survival_spawn
  seed_distribution: held_out_world_seeds
  inventory: empty
observation_profile: structured_visible_v1
action_profile: human_keyboard_mouse_v1
horizon:
  max_game_ticks: 72000
success:
  predicate: inventory_contains("minecraft:iron_pickaxe", count>=1)
failure:
  terminal: [hardcore_death]
training_reward: rewards/obtain_item_shaped_v2.yaml
benchmark_evaluator: evaluators/obtain_item_shadow_v1.wasm
```

The contract distinguishes task-owned terminal semantics from training convenience.

## 3. Event-sourced reward

The game bridge emits immutable typed events:

```json
{
  "seq": 1942,
  "tick": 88031,
  "actor": "agent_0",
  "kind": "ItemCrafted",
  "payload": {"item_id": "minecraft:iron_pickaxe", "count": 1}
}
```

The evaluator consumes state snapshots plus events and emits:

```json
{
  "reward": 1.0,
  "terms": {"goal": 1.0, "time": -0.001},
  "terminated": true,
  "reason": "task_success",
  "metrics": {"ticks": 8831}
}
```

Benefits:

- transition interval is explicit;
- reward terms can be replayed offline;
- one bridge supports many tasks;
- reward changes do not require new game hooks;
- event totals can be checked against game score/replay/HUD;
- debugging can identify the exact event that paid reward.

## 4. Reward classes

Use the least gameable class that supports learning:

1. **Terminal task reward:** exact success/failure.
2. **Game-owned event reward:** objective complete, trick landed, enemy defeated.
3. **Potential-based shaping:** `gamma * Phi(s') - Phi(s)`, preserving optimal policy under standard
   assumptions.
4. **Resource/time cost:** bounded, interpretable penalties.
5. **Behavioral shaping:** style or intermediate events; highest semantic and exploit risk.
6. **Learned visual reward:** last resort, always uncertainty-scored and shadow-checked.

Displayed game score is not automatically a good reward. Scores often contain repeatable farming,
difficulty multipliers, combo exploits, or delayed accounting.

## 5. Reward DSL

Keep common rewards declarative:

```yaml
version: vidyagym.reward/v1
terms:
  - name: success
    when: event(kind="TrickLanded", trick_id=task.target_trick)
    value: 1.0
    once: episode
  - name: bail
    when: event(kind="Bail")
    value: -0.25
  - name: progress
    potential: -distance(state.player.position, task.landing_zone)
    gamma: 0.99
    clip: [-0.01, 0.01]
  - name: time
    every_step: -0.0005
terminate:
  success: event(kind="TrickLanded", trick_id=task.target_trick, in_target_zone=true)
  failure: event(kind="Bail") and task.bail_is_terminal
truncate:
  max_steps: 600
```

Compile the DSL to a restricted evaluator. Arbitrary generated Python should not run in the rollout process.

## 6. Separate training and evaluation

Training evaluator:

- visible to researchers;
- may contain dense shaping;
- runs online;
- optimized for low latency.

Shadow evaluator:

- owns benchmark success;
- uses independent state/events/replay where possible;
- is immutable during a benchmark version;
- runs in a separate process or offline over append-only traces;
- does not expose hidden fields through `info`.

The strongest arrangement uses different evidence:

- training reward from native events;
- benchmark success from resulting inventory/world state;
- or training reward from memory deltas;
- benchmark success from replay parser plus final screen.

Independence is more valuable than adding a second copy of the same generated predicate.

## 7. Required reward tests

[TASK_VALIDATION.md](TASK_VALIDATION.md) supersedes the scripted success and failure baselines below:
solvability is shown by search or random play crossing each stretch of the task, not by a per-task
solver.

### Sanity baselines

- no-op policy;
- random legal policy;
- repeat-one-action policies;
- scripted failure;
- scripted success;
- existing game bot or heuristic;
- human trajectory where available.

Expected ordering is declared before running tests.

### Metamorphic tests

Transform a valid trajectory while preserving or changing success predictably:

- translate/rotate a scene where task is invariant;
- change cosmetic loadout;
- reorder irrelevant inventory;
- delay with no-op actions;
- complete a subgoal twice;
- die after success versus before success;
- perform target animation outside target zone;
- display score without committing the underlying event.

### Counterfactual probes

- write or spoof one candidate memory variable while holding game state fixed;
- trigger the hook without the intended game outcome;
- produce the same HUD pixels from a menu/replay;
- drop bridge events and check reconciliation;
- duplicate/reorder events;
- restore a checkpoint with stale reward state.

### Reward accounting

For every episode:

```text
sum(step rewards)
  = sum(event term rewards)
  + sum(potential differences)
  + sum(step costs)
```

Recompute offline from the trace and require exact or tolerance-bounded agreement.

## 8. Reset validation

State fingerprint should cover more than the observation:

```yaml
player: [pose, velocity, health, stamina, inventory, animation]
task: [objective_flags, score, timer]
world: [relevant_entities, destructibles, projectiles, pickups]
ai: [targets, phase, blackboard_hash]
physics: [contacts, moving_platform_phase]
rng: [seed_or_state_hash]
bridge: [event_seq_zeroed, action_latches_clear]
```

Run repeated reset-action probes. Two resets that render the same initial frame can still differ in enemy
aggro, RNG, cooldown, or physics state.

## 9. Determinism profile

Report determinism, do not assert it:

```yaml
trace_test:
  trials: 100
  ticks: 1000
  exact_state_match_rate: 0.92
  tolerance_match_rate: 0.999
  first_divergence_tick_p50: 744
  divergent_fields: [ragdoll_contacts, particle_rng]
```

Provide at least:

- deterministic mode if technically real;
- standard stochastic mode;
- randomized initial-state distribution;
- action noise/sticky-action robustness mode where appropriate.

Following ALE, a deterministic environment should not allow benchmark success through memorizing one open
loop sequence. Sticky actions or held-out state randomization can test feedback use.

## 10. Reimplementation and recomp oracle

When training in an approximate backend:

1. define a canonical action trace format;
2. initialize corresponding checkpoints;
3. play the trace in original and alternate backend;
4. align ticks/events;
5. compare observables and task metrics;
6. localize first divergence;
7. classify harmless visual versus behaviorally relevant drift.

Metrics:

- position/velocity error;
- contact and collision disagreement;
- animation/state-machine transition disagreement;
- event precision/recall and timing;
- terminal outcome agreement;
- reward return disagreement;
- policy ranking correlation.

A backend is suitable for a task when policy rankings and relevant event/outcome semantics transfer, not
merely when screenshots look similar.

## 11. Semantic confidence

Every field and event carries:

```yaml
source: native_event | reflected_field | memory | derived_delta | vision
evidence_level: E0..E5
supported_builds: [...]
validation_tests: [...]
known_failure_modes: [...]
policy_visibility: human | structured_visible | privileged | debug
```

Environment qualification can require:

- observation-only fields: E2 or higher;
- shaping reward: E2 or higher with caps;
- terminal reward: E3 or higher;
- benchmark success: E4 preferred.

## 12. Agent-generated reward review

An LLM may:

- propose candidate events and shaping;
- generate DSL and tests;
- identify likely exploits;
- compare traces and localize inconsistencies.

It may not self-certify meaning. Acceptance requires executable evidence, independent checks, and human
approval for changes to benchmark semantics.

This is consistent with findings from LLM-generated reward/environment research such as
[Eureka](https://arxiv.org/abs/2310.12931),
[Text2Reward](https://arxiv.org/abs/2309.11489), and the workspace's
[survey](../LLM_GENERATED_LEARNING_ENVIRONMENTS_SURVEY.md): generated executable code can be useful while
still being semantically wrong or gameable.

