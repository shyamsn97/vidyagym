---
name: vidyagym-construct-and-verify-reset
description: Construct and qualify episode reset for a VidyaGym task. Use when implementing checkpoints, fixture worlds, snapshots, savestates, scenario reset, save reload, or process restart and when testing leaked state.
---

# Construct and verify reset

Use the strongest available route:

1. game-native state constructor;
2. engine snapshot;
3. emulator savestate;
4. scenario/console reset;
5. dedicated lab save;
6. process restart plus menu automation.

Reset is a transaction:

1. quarantine input;
2. restore or construct the task state;
3. apply seed and allowed randomization;
4. clear actions and event ledger;
5. run declared settling ticks;
6. sample a state fingerprint;
7. verify it independently;
8. begin a new episode epoch.

Fingerprint more than policy observations: player pose/velocity/resources, task flags, relevant entities,
AI targets/phase, physics contacts, timers/cooldowns, RNG when available, menus, queued events, and input
latches.

Test reset after ordinary play, success, death, pause, timeout, and bridge failure. Repeat a fixed first
action after reset to expose hidden differences. Report success rate and latency; if exact reset is
impossible, define and test a distributional contract.

Never distribute a retail-derived save or memory snapshot. Bundle the construction recipe and expected
hash; keep bytes local.
