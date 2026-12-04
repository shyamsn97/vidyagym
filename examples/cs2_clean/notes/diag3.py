import vidyagym, subprocess, sys
from PIL import Image
from vidyagym import STANDARD_NOOP_ACTION
env = vidyagym.make("cs2/aimbotz", frame="640x360")
obs, info = env.reset(seed=0)
ang = sys.argv[1:3]
subprocess.run(["vidyagym","bridge","send","cs2",'{"cmd":"debug_console","line":"setang %s %s 0","n":1}' % (ang[0], ang[1])], capture_output=True)
fr=[]
for i in range(6):
    obs, r, te, tr, info = env.step(env.encode({**STANDARD_NOOP_ACTION, "mouse_left": 1 if i>0 else 0}))
    s=obs["state"]; print(i, s["yaw"], s["pitch"], s["kills"], r)
    fr.append(obs["pixels"])
W=Image.new("RGB",(640*2,360*3))
for k,f in enumerate(fr): W.paste(Image.fromarray(f),((k%2)*640,(k//2)*360))
W.save("../.vidyagym/s3.png"); env.close()
