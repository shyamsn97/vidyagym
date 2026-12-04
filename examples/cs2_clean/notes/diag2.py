import vidyagym, numpy as np
from PIL import Image
from vidyagym_cs2.teacher import Teacher
env = vidyagym.make("cs2/aimbotz", frame="256x144")
obs, info = env.reset(seed=0)
t = Teacher(env); frames=[]
for i in range(60):
    obs, r, te, tr, info = env.step(t.act(obs, info, env))
    if i % 4 == 3 and len(frames) < 12: frames.append(obs["pixels"])
    if te or tr: break
print("kills", obs["state"]["kills"])
W=Image.new("RGB",(480*2,270*6))
for k,f in enumerate(frames): W.paste(Image.fromarray(f),((k%2)*480,(k//2)*270))
W.save("../.vidyagym/sheet.png"); env.close()
