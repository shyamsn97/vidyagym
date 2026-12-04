import vidyagym, numpy as np
from vidyagym import STANDARD_NOOP_ACTION as N
env = vidyagym.make("cs2/aim")
obs, info = env.reset(seed=1)
def st(): return obs["state"]
print("start yaw", st()["yaw"], "pitch", st()["pitch"])
for ay, ap in [(10.0, 0.0), (10.0, 0.0), (-10.0, 0.0), (0.0, 5.0), (0.0, -5.0), (0.0, 0.0)]:
    a = dict(N); a["yaw"] = ay; a["pitch"] = ap
    obs, r, te, tr, info = env.step(env.encode(a))
    print("cmd", ay, ap, "-> yaw", round(float(st()["yaw"]),2), "pitch", round(float(st()["pitch"]),2))
env.close()
