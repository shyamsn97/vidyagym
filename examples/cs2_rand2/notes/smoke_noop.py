import vidyagym
from vidyagym import STANDARD_NOOP_ACTION
env = vidyagym.make("cs2/aimbotz")
for ep in range(3):
    obs, info = env.reset(seed=ep)
    tot, evs = 0.0, []
    for i in range(120):
        obs, r, term, trunc, info = env.step(env.encode(dict(STANDARD_NOOP_ACTION)))
        tot += r
        if r: evs.append((i, round(r, 3)))
        if term or trunc: break
    print("noop ep", ep, "return", tot, "kills", obs["state"]["kills"], evs[:8], flush=True)
env.close()
