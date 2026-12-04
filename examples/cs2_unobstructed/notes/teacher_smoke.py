import sys, vidyagym, numpy as np
from vidyagym_cs2.teacher import Teacher
mode = sys.argv[1]; n = int(sys.argv[2])
env = vidyagym.make("cs2/aim")
obs, info = env.reset(seed=1)
t = Teacher(); t.reset()
tot = 0.0; kills = 0
for i in range(n):
    if mode == "teacher":
        a = t.act(obs, info)
    else:
        a = env.action_space.sample()
    obs, r, term, trunc, info = env.step(env.encode(a) if hasattr(env, "encode") else a)
    tot += r
    pb = info.get("privileged", {}).get("bots", [])
    if i < 12 or i % 40 == 0:
        e = min(pb, key=lambda b: abs(b["d_yaw"])+abs(b["d_pitch"])) if pb else None
        print(i, "act", {k: (round(float(v),1) if k in ("yaw","pitch") else v) for k, v in a.items() if k in ("yaw","pitch","mouse_left")} if isinstance(a, dict) else a, "r", round(r,3), "err", e and (e["d_yaw"], e["d_pitch"]), "kills", obs["state"]["kills"], flush=True)
    if term or trunc: break
print("RETURN", round(tot,3), "kills", obs["state"]["kills"], "steps", i+1)
env.close()
