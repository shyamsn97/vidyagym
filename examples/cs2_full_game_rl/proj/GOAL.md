# GOAL: Bit-Exact Whole-Game RL for cs2aim (2026-12-03)

Train a policy that plays cs2aim end-to-end from true start (`t=0`) on fresh
held-out seeds and replays bit-for-bit inside the real game client
(CS2 client (aim_botz)).

- **Simulator track:** `clean-c-cuda`
- **Parity standard:** 0-ULP / bit-exact against real-client oracle tapes; fail
  closed (`UNIMPLEMENTED`) on every unported branch.
- **Evaluation standard:** Fresh held-out seeds from `t=0`, zero privileged
  actor inputs, zero macro assists, and real-client `END EQUAL` playback.

## Hard Rules (Non-Negotiable)

1. **Never weaken the verifier or edit frozen oracle tapes.** Every parity
   commit must keep 0 regressions on prior passing tapes.
2. **Freeze scripted macros as scaffolding only.** Once initial state banks and
   teachers work, freeze macro code so compute goes into training weights, not
   micro-patching heuristics.
3. **Legal obs for the actor, privileged state for the critic only.** Verify
   zero-crutch evaluation on every headline checkpoint.
4. **Measure before optimizing.** Every speedup requires a fixed-corpus `ABBA`
   benchmark with equal state digests (`scripts/abba_bench.py`).
5. **Clean-room IP hygiene.** No game binaries, decompiled source, or extracted
   assets in git; `setup` reconstructs local inputs from a legal install.

## Active Sequence

1. **Phase 0:** Verify hardware, toolchain, `setup` script, and `gpu_run.sh`.
2. **Phase 1:** Build the lockstep real-client oracle and record diverse golden
   tapes (`verify/golden/`).
3. **Phase 2:** Harden the `< 2 s` build + millisecond verifier + live
   intermediate diff oracle, then run parallel worktree lanes (`scripts/lane.sh`).
4. **Phase 3:** Measure CPU vs GPU compute placement with `scripts/abba_bench.py`
   and lock the training stack.
5. **Phase 4:** Harvest multi-seed seam banks, run winning-only co-distillation,
   closed-loop online DAgger, and RL waves verified in CS2 client (aim_botz).
