# SPEC — cs2aim

## 1. Simulator Contract
- Track: `clean-c-cuda`
- Real-client oracle: `CS2 client (aim_botz)`
- State layout target: flat, deterministic, zero-malloc-per-step (Track A) or
  isolated `fork()` memory image (Track B).
- Determinism invariants:
  - Sequential == parallel execution across worker counts
  - `step_ticks(N) == N x step_single_tick()`
  - Cross-path parity (CPU scalar path == GPU batch path, bitwise)

## 2. Oracle & Verifier Format
- Golden tapes live in `verify/golden/` (keep checked-in golden sets compact;
  pack TB-scale captures in `restic` cold storage).
- Packed binary frame schema: document every verified word, byte offset, and
  ULP tolerance (`0` by default).
- Fail-closed policy: unported branches call `UNIMPLEMENTED(tag)` and abort.

## 3. RL Interface (Asymmetric Actor-Critic)
- Actor observation (legal only):
- Privileged critic observation (training only, zeroed at eval):
- Action space & masking rules:
- Seed partitions:
  - Train seeds:
  - Validation seeds:
  - Locked held-out test seeds:

## 4. Acceptance Gates
- Fast smoke gate (`--tier 1`): `< 2 s` build + `< 5 ms` verify
- Full parity gate (`--tier 3`): 0 mismatches across all golden tapes +
  determinism check
- Headline RL gate: fresh held-out `t=0` seeds + real-client `END EQUAL` replay

## cs2aim sim interface (approximate, unverified vs client)
obs: float32[40] (8 bots x [dyaw/40, dpitch/10, angsize/3, cooldown, time_left]); action: [dyaw, dpitch, fire] ; 480 steps/episode. See DEVLOG.md for gaps.
