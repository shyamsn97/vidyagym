import vidyagym
from vidyagym.gym.input_space import STANDARD_NOOP_ACTION as N
env = vidyagym.make("cs2/aim")
obs, info = env.reset(seed=100)
a0 = env.encode({**N}); print("noop bins", a0["yaw"], a0["pitch"])
prev = 0.0
for name, d in (("yaw", 1), ("yaw", 2), ("yaw", 3), ("pitch", 1), ("pitch", 2)):
    for _ in range(3):
        a = dict(a0); a[name] = a0[name] + d
        obs, *_ = env.step(a)
    a = dict(a0); obs, *_ = env.step(a); obs, *_ = env.step(a)
    s = obs["state"]; print(name, "+%d bins x3 ->" % d, round(float(s["yaw"]), 2), round(float(s["pitch"]), 2))
    env.reset(seed=100)
env.close()
