"""Clean-room CS2 aim_botz aim-training sim (vectorized numpy). Approximate; NOT bit-exact to CS2.
Constants from public CS2 values: tick 64, m_yaw 0.022, AK-47 600rpm, 36 body dmg, 111 head dmg, 100 hp,
eye height 64.09, player hull 32 wide x 72 tall. Spread/recoil omitted (stationary, first-shot-accurate)."""
import numpy as np
EP_SECONDS=30; TICK=64; SKIP=4; STEPS=EP_SECONDS*TICK//SKIP  # 480
NB=8; MAXTURN=20.0   # max deg turn per agent step (mouse delta clip)
CD=2                 # fire cooldown steps (~0.125s)
EYE=64.09
class AimEnv:
    def __init__(s,n,seed):
        s.n=n; s.rng=np.random.default_rng(seed); s.reset()
    def _spawn(s,m):  # m: bool mask (n,NB) -> new bots in front of view
        k=int(m.sum()); r=s.rng
        s.dist[m]=r.uniform(300,1200,k); s.byaw[m]=r.uniform(-35,35,k)
        s.hp[m]=100.
    def reset(s):
        n=s.n; s.t=0
        s.dist=np.zeros((n,NB)); s.byaw=np.zeros((n,NB)); s.hp=np.zeros((n,NB))
        s._spawn(np.ones((n,NB),bool))
        s.yaw=np.zeros(n); s.pitch=np.zeros(n); s.cd=np.zeros(n,int); s.kills=np.zeros(n,int)
        s.shots=np.zeros(n,int); s.hits=np.zeros(n,int); s.heads=np.zeros(n,int)
        s.yaw+=s.rng.uniform(-10,10,n)
        return s.obs()
    def rel(s):  # angles from crosshair to body-centre(z=36) and head(z=64) of each bot, degrees
        dy=s.byaw-s.yaw[:,None]
        dp_b=-np.degrees(np.arctan2(EYE-36.,s.dist))*-1  # target below eye => pitch down positive
        dp_b=np.degrees(np.arctan2(EYE-36.,s.dist))-s.pitch[:,None]
        dp_h=np.degrees(np.arctan2(EYE-66.,s.dist))-s.pitch[:,None]
        return dy,dp_b,dp_h
    def obs(s):
        # LEGAL obs: what is visible on screen: per-bot angular offset of body centre + angular size + time-left. No hp.
        dy,dpb,_=s.rel(); size=np.degrees(np.arctan2(16.,s.dist))
        o=np.stack([dy/40,dpb/10,size/3,(s.cd>0)[:,None].repeat(NB,1)*1.0,np.ones_like(dy)*(1-s.t/STEPS)],-1)  # (n,NB,5)
        idx=np.argsort(np.abs(dy)+np.abs(dpb),1)  # sorted by crosshair proximity (screen-space ordering)
        return np.take_along_axis(o,idx[:,:,None],1).reshape(s.n,-1).astype(np.float32)
    def step(s,a):  # a: (n,3): dyaw in [-1,1], dpitch in [-1,1], fire in {0,1}
        a=np.asarray(a,float); a[:,:2]=np.clip(a[:,:2],-1,1)
        s.yaw+=a[:,0]*MAXTURN; s.pitch=np.clip(s.pitch+a[:,1]*MAXTURN,-30,30)
        fire=(a[:,2]>0.5)&(s.cd<=0); s.cd=np.maximum(s.cd-1,0)
        rew=np.zeros(s.n)
        if fire.any():
            s.cd[fire]=CD; s.shots[fire]+=1
            dy,dpb,dph=s.rel()
            # hit test in angle space: lateral half-width 16u, head radius ~4.5u at z=66, body z in [0,64]
            hw=np.degrees(np.arctan2(16.,s.dist)); hr=np.degrees(np.arctan2(4.5,s.dist))
            head=(np.abs(dy)<hr)&(np.abs(dph)<hr)
            top=np.degrees(np.arctan2(EYE-64,s.dist))-s.pitch[:,None]; bot=np.degrees(np.arctan2(EYE,s.dist))-s.pitch[:,None]
            body=(np.abs(dy)<hw)&(top<=0)&(bot>=0)
            cand=(head|body)&(s.hp>0)
            d=np.where(cand,s.dist,1e9); j=d.argmin(1); ok=fire&cand.any(1)  # nearest bot along ray
            r=np.nonzero(ok)[0]; jj=j[r]; h=head[r,jj]
            dmg=np.where(h,111.,36.); s.hits[r]+=1; s.heads[r]+=h
            s.hp[r,jj]-=dmg; rew[r]+=np.minimum(dmg,100)/100*0.1
            dead=np.zeros((s.n,NB),bool); dead[r,jj]=s.hp[r,jj]<=0
            s.kills+=dead.any(1); rew+=dead.any(1)*1.0; s._spawn(dead)   # respawn
        s.t+=1; done=s.t>=STEPS
        return s.obs(),rew,done
def teacher(env):
    """Scripted scaffolding teacher (frozen): aim at nearest-to-crosshair bot head, fire when on target. Uses env geometry."""
    dy,dpb,dph=env.rel(); k=np.argmin(np.abs(dy)+np.abs(dph),1); r=np.arange(env.n)
    ey=dy[r,k]; ep=dph[r,k]
    hr=np.degrees(np.arctan2(4.5,env.dist[r,k]))
    on=(np.abs(ey)<hr*0.8)&(np.abs(ep)<hr*0.8)
    return np.stack([np.clip(ey/MAXTURN,-1,1),np.clip(ep/MAXTURN,-1,1),on*1.0],1)
def run(policy,n,seed):
    e=AimEnv(n,seed); o=e.reset(); done=False
    while not done: o,_,done=e.step(policy(e,o))
    return e
if __name__=="__main__":
    e=run(lambda e,o:teacher(e),256,123)
    print("teacher kills/ep %.2f  acc %.2f  hs%% %.2f"%(e.kills.mean(),e.hits.sum()/max(e.shots.sum(),1),e.heads.sum()/max(e.hits.sum(),1)))
    e=run(lambda e,o:np.zeros((e.n,3)),64,1); print("idle kills",e.kills.mean())
