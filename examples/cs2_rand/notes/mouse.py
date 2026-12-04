import vidyagym
env = vidyagym.make("cs2/aim")
obs, info = env.reset(seed=1)
noop = dict(vidyagym.STANDARD_NOOP_ACTION)
def step(**kw):
    a = dict(noop); a.update(kw)
    obs, r, t, tr, info = env.step(env.encode(a)); return obs["state"]
s = step(); print("start", s["yaw"], s["pitch"])
for cmd in (10.0, 10.0, -10.0, 5.0, 0.0, 0.0):
    s0 = step(); y0 = s0["yaw"]
    s1 = step(yaw=cmd); s2 = step(); s3 = step()
    print("cmd", cmd, "yaw", y0, "->", s1["yaw"], s2["yaw"], s3["yaw"])
for cmd in (5.0, -5.0):
    s0 = step(); p0 = s0["pitch"]
    s1 = step(pitch=cmd); s2 = step(); s3 = step()
    print("pcmd", cmd, "pitch", p0, "->", s1["pitch"], s2["pitch"], s3["pitch"])
