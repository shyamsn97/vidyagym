import sys, time, vidyagym
from vidyagym_cs2 import teacher
env = vidyagym.make("cs2/aimbotz")
mode = sys.argv[1]
for ep in range(int(sys.argv[2])):
    obs, info = env.reset(seed=ep)
    tot, n, kills = 0.0, 0, 0
    t = time.time()
    while True:
        a = teacher.act(obs, info, env) if mode == "teacher" else env.sample_action()
        obs, r, term, trunc, info = env.step(a)
        tot += r; n += 1
        if term or trunc: break
    print(mode, "ep", ep, "return", round(tot, 3), "steps", n, "kills", obs["state"]["kills"], "wall", round(time.time() - t, 1), flush=True)
env.close()
