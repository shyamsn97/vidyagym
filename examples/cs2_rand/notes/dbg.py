import vidyagym
from vidyagym_cs2.teacher import Teacher
from vidyagym_cs2.tasks import aim_error
env = vidyagym.make("cs2/aim"); T = Teacher()
obs, info = env.reset(seed=1)
for i in range(1, 36):
    a = T.act(obs, info, env)
    obs, r, term, trunc, info = env.step(a)
    s = obs["state"]; e, b = aim_error(s, info.get("privileged"))
    print(i, "r=%.2f" % r, "yaw=%.1f pitch=%.1f" % (s["yaw"], s["pitch"]), "err=%.2f bot=%s" % (e, b), "cmd", a["yaw"], a["pitch"], "fire", a["mouse_left"], "kills", s["kills"], "nb", len(info["privileged"]["bots"]), flush=True)
