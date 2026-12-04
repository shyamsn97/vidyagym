import sys, time
import vidyagym
from vidyagym_cs2.teacher import act
env = vidyagym.make("cs2/aim")
mode = sys.argv[1]
n = int(sys.argv[2])
for ep in range(n):
    obs, info = env.reset(seed=ep)
    tot, steps, kills, terms = 0.0, 0, 0, {}
    while True:
        if mode == "teacher":
            a = act(obs, info, env)
        elif mode == "noop":
            a = env.encode(dict(vidyagym.STANDARD_NOOP_ACTION))
        else:
            a = env.sample_action()
        obs, r, term, trunc, info = env.step(a)
        tot += r; steps += 1
        if steps % 10 == 0 or r > 0.5:
            s = obs["state"]; print(f"  step {steps} r={r:.3f} kills={s['kills']:.0f} shots={s['shots']:.0f} yaw={s['yaw']:.1f} t={s['time']:.1f}", flush=True)
        if term or trunc: break
    print(mode, "ep", ep, "return", round(tot, 3), "steps", steps, "kills", obs["state"]["kills"], info.get("terminal_reason"), info.get("truncation_reason"), flush=True)
env.close() if False else None
