---
name: vidyagym-design-task-and-reward
description: Design a bounded VidyaGym Task Recipe, event-sourced training reward, and independent benchmark evaluator. Use after a game adapter has proven the signals and reset capabilities needed for a task.
---

# Design task and reward

A task declares:

- initial-state family and randomization;
- policy-visible goal;
- action and observation profiles;
- success and terminal failures;
- horizon and infrastructure truncations;
- training reward;
- independent evaluation metric.

Keep the reusable game bridge task-neutral. Reward is reduced from typed events and bounded transition
state, not accumulated inside hooks.

Use the least gameable reward that supports learning:

1. terminal success/failure;
2. game-owned events;
3. potential-based shaping;
4. bounded resource/time costs;
5. behavioral shaping;
6. learned visual reward only as a labeled last resort.

Build an independent shadow evaluator using different evidence where possible. Do not expose its hidden
fields through observations or `info`.

Required probes include no-op, random, repeated-one-action, scripted failure, scripted success, duplicate
or reordered events, success outside the valid zone, stale reward after reset, and any obvious farming
loop. Require online reward to replay exactly from the event trace.

For vague user requests, autonomously choose a bounded task that is visually understandable, resettable,
and independently verifiable. Do not ask the user to invent reward weights.
