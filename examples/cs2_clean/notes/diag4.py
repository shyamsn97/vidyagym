import vidyagym
from vidyagym_cs2.teacher import Teacher, find_bots
env = vidyagym.make("cs2/aimbotz")
obs, info = env.reset(seed=0)
t = Teacher(env)
for i in range(60):
    b,_ = find_bots(obs["pixels"])
    a = t.act(obs, info, env)
    obs, r, te, tr, info = env.step(a)
    s=obs["state"]
    print(i, [round(x) for x in b], round(float(s["yaw"]),1), round(float(s["pitch"]),1), int(s["kills"]), a["yaw"], a["mouse_left"])
env.close()
