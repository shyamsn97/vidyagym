import sys, vidyagym, numpy as np
from vidyagym_cs2.teacher import Teacher
env = vidyagym.make("cs2/aimbotz")
t = Teacher()
for ep in range(int(sys.argv[1])):
    obs, info = env.reset(seed=ep)
    t.reset(); tot = 0.0; terms = {}
    for i in range(240):
        a = t.act(obs, info)
        obs, r, te, tr, info = env.step(env.encode(a))
        tot += r
        for k, v in (info.get("reward_terms") or {}).items(): terms[k] = terms.get(k, 0) + v
        if i % 40 == 0:
            print(i, "kills", obs["state"]["kills"], "yaw", round(float(obs["state"]["yaw"]),1), flush=True)
        if te or tr: break
    print("EP", ep, "steps", i + 1, "return", round(tot, 2), "kills", obs["state"]["kills"], {k: round(v, 2) for k, v in terms.items()}, flush=True)
env.close()
