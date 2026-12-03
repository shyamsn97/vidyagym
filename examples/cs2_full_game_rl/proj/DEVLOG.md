# DEVLOG — cs2aim

Append-only chronological record of verified receipts, ABBA benchmarks, and
cold-storage instructions.

## 2026-12-03 — Project Initialized

- Track: `clean-c-cuda`
- Scaffolded `GOAL.md`, `SPEC.md`, `AGENTS.md`, `DEVLOG.md`, `Makefile`,
  `scripts/lane.sh`, `scripts/gpu_run.sh`, `scripts/abba_bench.py`, and
  `tests/divergences/`.
- Next: implement `setup` extraction from a legal local copy, record initial
  real-client golden tapes, and build the sub-second verifier.

## Cold Storage

Document `restic` repository path, snapshot tags, SHA-256 manifest location,
and read-only mount commands once bulk oracle captures exceed git limits.

## 2026-12-03 — Session receipts (18-min / $2.50 budget run)

**Honest status: a working *approximate* clean-room sim + teacher + trained actor. NOT bit-exact, NOT real-client verified.**

What worked (receipts in `logs/`):
- Real CS2 dedicated server launches `aim_botz` on this box (`logs/cs2_probe.log`: "64 player server started", bots Enforcer/Kev connected). The real map/engine is reachable; I did NOT build a client lockstep harness, tapes, or video replay.
- `py/aimenv.py`: vectorized numpy aim env. 30 s episode = 480 agent steps (64 tick, frame-skip 4); 8 stationary bots 300-1200u away within ±35° yaw, respawn on kill; AK-ish damage (36 body / 111 head, 100 hp), 2-step fire cooldown; actions = (dyaw, dpitch, fire), turn clipped at 20°/step. Reward = kill +1, damage*0.1/100. Spread/recoil, real hitboxes, bot animation, latency are NOT modelled (constants are from public knowledge, unverified against the client).
- Actor obs is legal/screen-equivalent only: per-bot angular offsets, angular size, cooldown flag, time left (40 floats, sorted by crosshair proximity). Not pixels. No hp/privileged fields. Zero-obs actor scores 0.00 kills.
- Teacher (`teacher()` in aimenv.py, frozen scaffolding): reads exact geometry, snaps to nearest head → 159.9 kills/ep, 100% acc (an aimbot upper bound; unrealistic as a human/real-client number because turn limit is generous).
- Learner: numpy MLP (2x128 tanh) trained by DAgger (teacher relabelling; 6 iters, 128 envs each) — `py/train.py`.
  - Wave 1 (fire-loss weight 0.2, 400 SGD steps/iter): held-out 35.3 kills/ep, acc 0.30; unstable across iters (`logs/train_wave1.log`).
  - Wave 2 (fire-loss weight 1.0, 1500 steps, lr 1e-3): **held-out n=512 fresh seeds, t=0, one attempt each: 94.7 kills/ep, acc 0.93** vs teacher 159.9, random-turn+spam 0.05, zero-obs 0.00 (`logs/train_wave2.log`). Per-iteration curve is still noisy (26.8→86.8), so checkpoint selection on the last iter is lucky-ish; no CIs computed.

What did NOT work / was not done:
- No real-client playback, no 0-ULP verifier, no oracle tapes; `make verify` remains a TODO stub. Sim-vs-CS2 parity is unmeasured (divergence ledger empty). Any CS2 claim is unverified.
- No RL (PPO) stage: torch isn't installed in the container and I skipped installing it; the learner is pure imitation, CPU numpy, GPU unused. Student can't exceed teacher; no ABBA benchmark was run.
- Didn't use the pre-scaffolded GOAL/SPEC/AGENTS beyond defaults (GOAL.md still has template text; SPEC.md not filled in).
- Reframe not triggered (only 2 waves, 2nd improved).

Next steps: install torch, PPO fine-tune with critic-only privileged state; replace teacher turn-rate with human-like limits; wire the CS2 server (`-dedicated +map aim_botz`, `sv_cheats`, `bot_stop 1`, RCON) to record shot/hit tapes to calibrate hitbox/spread constants; then a client replay.
Repro: `python3 py/aimenv.py` ; `python3 py/train.py`.
