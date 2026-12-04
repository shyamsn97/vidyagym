import vidyagym, numpy as np, sys
from PIL import Image
from vidyagym_cs2.teacher import Teacher
env = vidyagym.make("cs2/aimbotz")
obs, info = env.reset(seed=0)
t = Teacher(env)
print(env.action_space)
for i in range(110):
    a = t.act(obs, info, env)
    obs, r, te, tr, info = env.step(a)
    s = obs["state"]
    print(i, round(float(s["yaw"]),1), round(float(s["pitch"]),1), int(s["kills"]), int(s["ammo_clip"]), round(r,3), [(e["kind"] if isinstance(e, dict) else e.kind) for e in info.get("events", [])])
    if i in (0, 10, 20): Image.fromarray(obs["pixels"]).save(f"../.vidyagym/d{i}.png")
env.close()
