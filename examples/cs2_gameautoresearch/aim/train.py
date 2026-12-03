import numpy as np,torch,torch.nn as nn,time,json
from env import *
torch.manual_seed(0); torch.set_num_threads(8)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.b=nn.Sequential(nn.Linear(OBS_DIM,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh())
        s.h=nn.Linear(128,NY+NP+2); s.v=nn.Linear(128,1)
    def forward(s,x): z=s.b(x); return s.h(z),s.v(z).squeeze(-1)
def split(l): return l[:,:NY],l[:,NY:NY+NP],l[:,NY+NP:]
def act(net,o,greedy=False):
    with torch.no_grad(): l,v=net(torch.as_tensor(o))
    ds=[torch.distributions.Categorical(logits=x) for x in split(l)]
    a=[d.probs.argmax(1) if greedy else d.sample() for d in ds]; lp=sum(d.log_prob(x) for d,x in zip(ds,a))
    return torch.stack(a,1).numpy(),lp,v
net=Net(); log={}
# BC with DAgger (learner rollouts, teacher labels)
opt=torch.optim.Adam(net.parameters(),2e-3); e=AimEnv(128,1); o=e.reset(); t0=time.time()
for it in range(150):
    O=[];A=[]
    for _ in range(40):
        ta=teacher(o); O.append(o); A.append(ta)
        a=ta if (it==0 or np.random.rand()<0.3) else act(net,o)[0]
        o,_,_,_=e.step(a)
    O=torch.as_tensor(np.concatenate(O)); A=torch.as_tensor(np.concatenate(A))
    for _ in range(16):
        l,_=net(O); loss=sum(nn.functional.cross_entropy(x,A[:,i]) for i,x in enumerate(split(l)))
        opt.zero_grad(); loss.backward(); opt.step()
pol=lambda o:act(net,o,True)[0]
log['bc_val']=run(pol,64,2,seed=1000); log['bc_sec']=time.time()-t0; print('BC val kills,acc',log['bc_val'],loss.item())
# PPO fine-tune smoke
N=128;T=64;e=AimEnv(N,2);o=e.reset();opt=torch.optim.Adam(net.parameters(),3e-4);t0=time.time();steps=0
for u in range(150):
    O,A,LP,V,R,D=[],[],[],[],[],[]
    for _ in range(T):
        a,lp,v=act(net,o); O.append(o);A.append(a);LP.append(lp);V.append(v)
        o,r,d,_=e.step(a); R.append(r);D.append(d)
    with torch.no_grad(): lv=net(torch.as_tensor(o))[1]
    adv=[];g=0
    for k in reversed(range(T)):
        nv=lv if k==T-1 else V[k+1]; nd=1-torch.as_tensor(D[k]).float()
        dl=torch.as_tensor(R[k])+0.99*nv*nd-V[k]; g=dl+0.99*0.95*nd*g; adv.append(g)
    adv=torch.stack(adv[::-1]); ret=adv+torch.stack(V)
    Ot=torch.as_tensor(np.concatenate(O)); At=torch.as_tensor(np.concatenate(A)); LPo=torch.cat(LP); ad=adv.flatten(); ad=(ad-ad.mean())/(ad.std()+1e-8); rt=ret.flatten()
    for _ in range(4):
        l,v=net(Ot); ds=[torch.distributions.Categorical(logits=x) for x in split(l)]
        lp=sum(d.log_prob(At[:,i]) for i,d in enumerate(ds)); ent=sum(d.entropy().mean() for d in ds)
        ratio=(lp-LPo).exp(); pl=-torch.min(ratio*ad,ratio.clamp(.8,1.2)*ad).mean()
        loss=pl+0.5*((v-rt)**2).mean()-0.005*ent; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),.5); opt.step()
    steps+=N*T
log['ppo_steps']=steps; log['ppo_sec']=time.time()-t0; log['ppo_sps']=steps/log['ppo_sec']
log['ppo_val']=run(pol,64,2,seed=2000); log['teacher_val']=run(teacher,64,2,seed=2000)
log['random_val']=run(lambda o:np.random.randint(0,[NY,NP,2],(o.shape[0],3)),64,2,seed=2000)
torch.save(net.state_dict(),'ckpt.pt'); n2=Net(); n2.load_state_dict(torch.load('ckpt.pt'))
log['reload_ok']=bool(run(lambda o:act(n2,o,True)[0],16,1,seed=3000)[0]>0)
print(json.dumps(log,default=float,indent=1)); json.dump(log,open('results.json','w'),default=float)
