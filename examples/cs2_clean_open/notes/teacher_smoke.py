import sys, vidyagym
from vidyagym_cs2.teacher import Teacher
env = vidyagym.make("cs2/aim")
t = Teacher()
for ep in range(1):
    obs, info = env.reset(seed=100 + ep); t.reset()
    tot = 0.0
    for i in range(120):
        a = t.act(obs, info); a = env.encode(a)
        obs, r, term, trunc, info = env.step(a)
        tot += r
        if ep == 0 and i % 6 == 0:
            s = obs["state"]; print(i, "bots", [(round(b["pos"][0]),round(b["pos"][1]),b["alive"]) for b in info.get("privileged",{}).get("bots",[])], "act", a["yaw"], a["pitch"], a["mouse_left"], "-> yaw", round(float(s["yaw"]),1), "pitch", round(float(s["pitch"]),1), "kills", s["kills"], "r", round(r,3))
        if term or trunc: break
    print("EP", ep, "return", round(tot, 3), "kills", obs["state"]["kills"], "steps", i + 1)
env.close()
