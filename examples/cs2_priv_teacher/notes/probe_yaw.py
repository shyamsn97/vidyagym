import vidyagym, sys
from vidyagym_cs2.teacher import Teacher
env = vidyagym.make("cs2/aimbotz")
obs, info = env.reset(seed=1)
noop = Teacher().act(obs, {})
print("start", obs["state"]["yaw"], obs["state"]["pitch"])
for yaw, pitch in [(10, 0), (10, 0), (-10, 0), (0, 5), (0, 5)]:
    a = dict(noop); a["yaw"] = float(yaw); a["pitch"] = float(pitch)
    obs, r, te, tr, info = env.step(env.encode(a))
    print("cmd", yaw, pitch, "->", round(float(obs["state"]["yaw"]), 2), round(float(obs["state"]["pitch"]), 2))
env.close()
