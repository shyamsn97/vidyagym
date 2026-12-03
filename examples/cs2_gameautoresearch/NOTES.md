# CS2 aim_botz aim-training env — NOTES

## Contract
- Budget: $2.50 LLM, 18 min wall. Path: **byog** (surrogate sim), loop mode: campaign, local L4 box only (no Modal), adapter: claude-code.
- Task: stationary respawning bots in front of start view on flat ground; maximize kills in a fixed 30 s episode.

## Decisions / blockers (honest)
- **Real CS2 was NOT driven.** Binary + aim_botz.vpk exist, but within 18 min (gVisor container, no verified Steam/Vulkan launch, no demo/state-readout bridge) a live-game loop was not feasible. I did not attempt a launch or VPK parse.
- Built instead `aim/env.py`: vectorized numpy sim using CS2 constants (64 tick, eye height 64.09, 32x72 hull, head sphere, AK-like 0.1s cooldown, 100 hp / headshot 100 / body 36, 0.75 s respawn, 8 bots in ±35° yaw, 500–1400 u). Geometry is hand-set, **not parity-checked vs real CS2** (no recoil/spread/bot hitbox fidelity). Map layout from aim_botz not used (flat open ground assumed).
- Action: 3 heads (yaw delta bin ×11, pitch delta bin ×11, fire), 16 Hz agent (repeat 4), 480 steps/episode. Obs: 8 bots × (dyaw,dpitch,dist,alive,respawning)+cooldown+pitch.
- No visual replay verifier was built (budget/time); skipped, blocker.
- Train/val seeds: training seeds 1,2; val seeds 1000/2000/3000 (disjoint); no locked test.

## Throughput
- Sim: ~139k agent steps/s (~556k ticks/s) on CPU numpy, 256 envs. PPO training incl. torch CPU: ~26k steps/s. (torch CPU was installed; GPU unused — MLP tiny.)

## Results (`aim/results.json`, kills/episode, hit accuracy)
| policy | kills | acc |
|---|---|---|
| random | 0.05 | 0.4% |
| scripted teacher (nearest-bot, head aim, fire on target) | 116.5 | 100% |
| BC (DAgger, 150 it) | 0.0 | 0 (greedy never fires; BC loss stuck ~3.4) |
| BC→PPO 1.23M steps (~47 s) | 3.6 | 3.9% |
- Teacher is likely too easy/superhuman (instant fire, perfect head aim, no spread); real difficulty needs spread/recoil.
- BC failed: MLP could not imitate the argmin target selection in the time given; PPO from this init gives small positive learning only (weak signal, 1.2M steps). Earlier shorter run (204k steps) gave 5.0 kills, so PPO result is noisy/unstable — not a real win.

## Next steps
1. Fix BC (sort bots by angular distance in obs, class-weight the fire head, more epochs) — likely main fix.
2. Add spread/recoil; scale PPO; 3. real-CS2 bridge + parity; 4. HTML replay verifier.

## Run
`cd aim && python3 env.py` (sanity/throughput), `python3 train.py` (BC+PPO smoke, saves ckpt.pt, results.json).
