# Ported: rtgym

- **Upstream:** https://github.com/yannbouteiller/rtgym
- **Revision:** `6ed11734ff94c463377ca82c5b5c4813ad1d3e49` (committed 2025-05-26)
- **License:** MIT, see `LICENSE` in this directory. Copyright remains with Yann Bouteiller.

rtgym's environment class would replace `VidyaEnv`, which owns tasks, text observations and
validation, so VidyaGym does not depend on the package. These parts are ported instead:

| VidyaGym | Upstream | What |
|---|---|---|
| `vidyagym/runtime/clock.py` `ElasticClock` | `rtgym/envs/real_time_env.py` `_initialize_time`, `_update_timestamps` | the elastic time step and its timeout |
| `vidyagym/runtime/env.py` `VidyaEnv._run_period`, `reset`, `step`, `wait` | `RealTimeEnv.__send_act_get_obs_and_wait`, `reset`, `step`, `wait` | act at the period start, read the observation at the capture time, join at the end; the default action on reset; the action buffer; `wait_on_done` |
| `vidyagym/runtime/meter.py` `Meter` | `rtgym/envs/utils/benchmark.py` `Benchmark`, `TraceBenchmark` | the six durations, their names, and the Polyak running average and average deviation |

Differences: the period runs on a fresh thread per step as in rtgym's `RealTimeEnv` (v1);
`time.sleep` is followed by a short spin for sub-millisecond deadlines; the meter also records
frame age, frame interval, distinct frames, late periods and probe latency, and checks them
against `Limits`.
