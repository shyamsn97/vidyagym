import sys,time,numpy as np
sys.path.insert(0,'py'); from aimenv import *
rng=np.random.default_rng(0)
D=NB*5;H=128
P={'W1':rng.normal(0,1/np.sqrt(D),(D,H)),'b1':np.zeros(H),'W2':rng.normal(0,1/np.sqrt(H),(H,H)),'b2':np.zeros(H),'W3':rng.normal(0,.1/np.sqrt(H),(H,3)),'b3':np.zeros(3)}
M={k:np.zeros_like(v) for k,v in P.items()};V={k:np.zeros_like(v) for k,v in P.items()};tt=0
def fwd(x):
    h1=np.tanh(x@P['W1']+P['b1']);h2=np.tanh(h1@P['W2']+P['b2']);return h1,h2,h2@P['W3']+P['b3']
def act(o):
    y=fwd(o)[2]; return np.stack([np.clip(y[:,0],-1,1),np.clip(y[:,1],-1,1),(y[:,2]>0)*1.0],1)
def sgd(x,y,lr=1e-3):
    global tt; tt+=1; h1,h2,p=fwd(x); n=len(x)
    g=np.zeros_like(p); g[:,:2]=2*(p[:,:2]-y[:,:2])/n
    s=1/(1+np.exp(-3*p[:,2])); g[:,2]=1.0*3*(s-y[:,2])/n
    G={}; G['W3']=h2.T@g;G['b3']=g.sum(0); d2=(g@P['W3'].T)*(1-h2**2)
    G['W2']=h1.T@d2;G['b2']=d2.sum(0); d1=(d2@P['W2'].T)*(1-h1**2); G['W1']=x.T@d1;G['b1']=d1.sum(0)
    for k in P:
        M[k]=.9*M[k]+.1*G[k];V[k]=.999*V[k]+.001*G[k]**2
        P[k]-=lr*(M[k]/(1-.9**tt))/(np.sqrt(V[k]/(1-.999**tt))+1e-8)
    return ((p[:,:2]-y[:,:2])**2).mean()
pol=lambda e,o:act(o)
def evalp(p,seed=10_000,n=512):
    e=run(p,n,seed); return e.kills.mean(),e.hits.sum()/max(e.shots.sum(),1)
X=[];Y=[];t0=time.time()
for it in range(6):
    e=AimEnv(128,it);o=e.reset();beta=1.0 if it==0 else 0.0;done=False
    while not done:
        ta=teacher(e);X.append(o.copy());Y.append(ta.astype(np.float32))
        a=ta if rng.random()<beta else act(o);o,_,done=e.step(a.copy())
    Xa=np.concatenate(X);Ya=np.concatenate(Y)
    for _ in range(1500):
        i=rng.integers(0,len(Xa),2048);l=sgd(Xa[i],Ya[i])
    k,acc=evalp(pol,50_000+it,128);print(f"dagger it{it} data={len(Xa)} mse={l:.4f} kills/ep={k:.1f} acc={acc:.2f} t={time.time()-t0:.0f}s",flush=True)
np.savez('logs/actor.npz',**P)
k,acc=evalp(pol);kt=run(lambda e,o:teacher(e),512,10_000).kills.mean()
rk=run(lambda e,o:rng.uniform(-1,1,(e.n,3))*[1,1,0]+[0,0,1],512,10_000).kills.mean()
kz=run(lambda e,o:act(np.zeros_like(o)),512,10_000).kills.mean()
print(f"HELDOUT n=512 seeds=10000: learner kills/ep={k:.1f} acc={acc:.2f} | teacher={kt:.1f} | random-aim-spam={rk:.2f} | zero-obs actor={kz:.2f}")
