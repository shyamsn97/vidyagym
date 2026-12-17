# Unity: diagnosing slow lockstep decisions

Use this after confirming Unity and before tuning the teacher. First identify
where this game reads input, advances simulation, updates the camera and presents
the HUD. `FixedUpdate`, `Update` and rendered frames are not interchangeable.

## Establish the baseline

Run the [attached speed diagnostic](../qualify-and-forensics.md#attached-diagnostics).
Read `sim_per_wall` for actual game seconds per wall second. `wall_speedup` is
relative to the measured baseline; `recommended_speed` is a setting, not a result.
If game time is missing, report it as unknown and instrument the native clock.

At 5 decisions per game second, 4× real time requires **50 ms per decision on
average**. If a bridge waits until `game_seconds_per_step / speed` has elapsed
but the work already takes 140 ms, increasing `speed` from 4 to 8 saves nothing.

## Choose one experiment from the measured costs

- **`act` dominates.** Time queue wait, input handling, fixed updates, render/present
  and deliberate pacing separately. A timer around `yield return` includes frame
  waits, not just physics. Trace button edges, movement and camera deltas before
  removing any frozen input frame. Confirm each still takes effect on the intended tick.
- **Too many updates or renders.** Try batching native fixed ticks while preserving
  `Time.fixedDeltaTime`. Check `Time.maximumDeltaTime` for clamping. Test
  `OnDemandRendering.renderFrameInterval` for intermediate renders only. Count
  actual ticks, not requested ticks. Check that the final image has been presented,
  cooldowns advance normally, and the game stays frozen between decisions.
- **`observe_rpc` is slow but `capture_resize` is cheap.** If `observe` waits for
  the next `Update`, try publishing an immutable state snapshot for the completed
  frame. Read Unity objects on the main thread. Match epoch, action sequence, tick
  and displayed image; invalidate on reset and deliver events exactly once.
- **Frame pacing or CPU synchronization dominates.** Check VSync and frame caps.
  If supported by this Unity player and graphics backend, test `-job-worker-count 1`
  and `-force-gfx-direct` separately against the original launch. Restart between
  trials and verify each setting took effect. Either can slow another workload.

## Decide whether to keep it

Hold the host, scene, seed, cadence, window, RGB shape and gameplay settings fixed.
Replay identical active inputs for the same number of decisions when comparing
revisions. The short ladder can rerun the teacher, so equal step counts alone do
not prove equal inputs. Label unmatched comparisons exploratory. Repeat the
measurement, inspect every POV and rerun structural checks. Reject stale frames,
lost controls, timing drift or lower visual quality even if throughput improves.
Restore 1×, record results in `NOTES.md` and keep the last correct checkpoint.

**RoR2 example (Modal L4):** one build measured 1.38× real time at both 4× and 8×
requested. Another reported 4.58× at 12× requested on a different workload with
several changes. That motivates these tests; it does not establish which change helped.
