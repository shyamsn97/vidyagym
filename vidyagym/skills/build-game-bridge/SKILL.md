---
name: vidyagym-build-game-bridge
description: Build or adapt the game-side mod, plugin, emulator script, or native bridge for a VidyaGym adapter. Use after selecting a route, when implementing launch/connect, exact tick stepping, action application, observations, events, and reset commands.
---

# Build a game-side bridge

The bridge is thin game-specific integration, not a Gym environment and not a task evaluator.

## Protocol roles

Implement only typed operations required by the adapter:

- protocol/version negotiation and per-launch authentication;
- health and game-build identity;
- stage physical or semantic action;
- advance or observe a declared tick interval;
- capture typed sensor channels against the resulting receipt;
- drain ordered events;
- reset/restore and return a state fingerprint;
- close cleanly.

Bind local-only. Do not expose arbitrary memory, filesystem, shell, or code-execution methods to policies.

## Tick gate

For mod-loader/source routes, hook a stable update boundary:

```text
wait at barrier
→ receive action and tick count
→ apply action before update
→ run exactly N simulation ticks
→ allow the matching render when pixels are requested
→ capture state and event interval
→ return {epoch, start_tick, end_tick, action_seq}
```

Keep the OS message pump responsive. Force or correctly account for fixed timestep; do not resume with a
large wall-clock delta. Measure worker-thread, render-thread, and async-loading behavior.

The vendored Terraria `AgentBridge.cs` is a structural reference, not a correct VidyaGym implementation:
its original step path can return pre-action state while controls apply on later frames. The pulse test
must reject that off-by-one.

## Bridge evidence

Before adding task complexity, record repeated traces showing:

- action sequence and tick receipt;
- action-visible state change;
- no stale pixel/semantic mixture;
- ordered, interval-bounded events;
- reset epoch and fingerprint;
- disconnect, timeout, and crash behavior.

If exact stepping is impossible, declare `pause_poll` or `realtime` and report measured jitter.
