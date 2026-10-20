---
name: vidyagym-qualify-environment
description: Qualify a generated VidyaGym adapter and task with executable evidence. Use after the real-game vertical slice works and before packaging or claiming an environment is ready.
---

# Qualify an environment

Run qualification; do not write its result by hand. A compilation or plausible rollout is not evidence.

Required suites:

- Gymnasium API and declared spaces;
- action/tick/observation synchronization;
- ordered event intervals and reward replay;
- reset fingerprints, leakage, reliability, and latency;
- same-seed/action determinism profile;
- game/adapter or original/alternate-backend oracle comparison;
- no-op, random, scripted, metamorphic, and exploit reward probes;
- game crash, bridge loss, malformed message, timeout, and cleanup;
- long-running soak where practical.

Seed faults when developing a new route: stale frame, action applied one tick late, reset leak, duplicate
event, wrong tick count, and bridge crash. A useful qualification suite must reject each one.

Every failure either:

1. fixes code and reruns the bounded experiment;
2. lowers a capability claim with measured evidence;
3. changes the task to avoid unsupported semantics;
4. ends as `needs-review` or `unsupported`.

Never delete a failing test, widen a tolerance without evidence, or promote an inferred signal to verified
to complete the build.
