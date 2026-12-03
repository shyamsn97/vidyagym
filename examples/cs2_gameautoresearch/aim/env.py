"""Vectorized CS2-geometry aim_botz flat-ground aim trainer (numpy).
Units = Source units. Eye height 64.09, bot hull 32 wide x 72 tall, head sphere r~4.5 centered at z=~71 above feet (standing head ~ 64-72 region).
Tick 64Hz, action repeat 4 (16 Hz agent), episode 30 s = 480 steps. Rifle: 0.1s cooldown, head dmg 100 (kill), body 36, 100hp. Bot respawns 0.75 s after death at a new random spot."""
import numpy as np
K=8            # bots visible in obs (all bots, N_BOTS=K)
NB=8
EP_STEPS=480; REPEAT=4; TICK=1/64
EYE=64.09; BODY_R=16.; BODY_H=72.; HEAD_Z=68.; HEAD_R=5.5
YAW_BINS=np.array([-12,-6,-3,-1.2,-.4,0,.4,1.2,3,6,12],np.float32)   # degrees per agent step
PIT_BINS=YAW_BINS.copy()
NY=len(YAW_BINS); NP=len(PIT_BINS)
OBS_DIM=NB*5+2
class AimEnv:
    def __init__(s,n,seed=0):
        s.n=n; s.rng=np.random.default_rng(seed); s.reset()
    def _spawn(s,idx_mask_shape):
        m=idx_mask_shape
        # wide open ground, directly in front of start view: yaw +-35deg, dist 500-1400
        yaw=np.radians(s.rng.uniform(-35,35,m)); d=s.rng.uniform(500,1400,m)
        return np.stack([d*np.cos(yaw),d*np.sin(yaw)],-1)  # x fwd, y left
    def reset(s):
        n=s.n; s.pos=s._spawn((n,NB)); s.hp=np.full((n,NB),100.,np.float32); s.respawn=np.zeros((n,NB),np.int32)
        s.yaw=np.zeros(n,np.float32); s.pitch=np.zeros(n,np.float32); s.cool=np.zeros(n,np.int32)
        s.t=np.zeros(n,np.int32); s.kills=np.zeros(n,np.int32); s.shots=np.zeros(n,np.int32); s.hits=np.zeros(n,np.int32)
        return s.obs()
    def _angles(s,z):  # angle (deg) from view to point (x,y,z rel eye)
        d=np.hypot(s.pos[...,0],s.pos[...,1]); 
        ty=np.degrees(np.arctan2(s.pos[...,1],s.pos[...,0])); tp=np.degrees(np.arctan2(z-EYE,d)); return ty,tp,d
    def obs(s):
        ty,tp,d=s._angles(HEAD_Z)
        dy=(ty-s.yaw[:,None]+180)%360-180; dp=tp-s.pitch[:,None]
        alive=(s.hp>0).astype(np.float32)
        o=np.stack([dy/30,dp/30,d/1000,alive,(s.respawn>0)],-1).astype(np.float32)
        o[...,:3]*=alive[...,None]
        return np.concatenate([o.reshape(s.n,-1),(s.cool[:,None]>0).astype(np.float32),s.pitch[:,None]/30],1)
    def _trace(s):
        """returns (hit_bot idx or -1, is_head) for each env, ray from eye along view."""
        yr=np.radians(s.yaw); pr=np.radians(s.pitch)
        dirv=np.stack([np.cos(pr)*np.cos(yr),np.cos(pr)*np.sin(yr),np.sin(pr)],-1)  # n,3
        c=np.concatenate([s.pos,np.zeros((s.n,NB,1))],-1)  # feet, rel to eye x,y; z feet = -EYE
        c[...,2]=-EYE
        def sph(z,r):
            ctr=c.copy(); ctr[...,2]=-EYE+z
            b=(ctr*dirv[:,None]).sum(-1); cc=(ctr*ctr).sum(-1)-r*r
            disc=b*b-cc; ok=(disc>=0)&(b>0); t=np.where(ok,b-np.sqrt(np.maximum(disc,0)),np.inf); return t
        th=sph(HEAD_Z,HEAD_R)
        # body: vertical cylinder via 2D ray-circle then z range check
        dx,dy=dirv[:,0:1],dirv[:,1:2]; px,py=c[...,0],c[...,1]
        a=dx**2+dy**2; b=px*dx+py*dy; cc=px**2+py**2-BODY_R**2; disc=b*b-a*cc
        t=(b-np.sqrt(np.maximum(disc,0)))/np.maximum(a,1e-9); z=t*dirv[:,2:3]
        ok=(disc>=0)&(t>0)&(z>=-EYE)&(z<=-EYE+BODY_H-4)
        tb=np.where(ok,t,np.inf)
        alive=s.hp>0; th=np.where(alive,th,np.inf); tb=np.where(alive,tb,np.inf)
        tall=np.minimum(th,tb); idx=tall.argmin(1); tm=tall[np.arange(s.n),idx]
        hit=np.isfinite(tm); head=th[np.arange(s.n),idx]<=tb[np.arange(s.n),idx]
        return np.where(hit,idx,-1),head&hit
    def step(s,a):
        """a: (n,3) int: yaw bin, pitch bin, fire."""
        r=np.zeros(s.n,np.float32)
        s.yaw=(s.yaw+YAW_BINS[a[:,0]]+180)%360-180
        s.pitch=np.clip(s.pitch+PIT_BINS[a[:,1]],-60,60)
        fire=a[:,2]==1
        for _ in range(REPEAT):
            can=fire&(s.cool<=0)
            if can.any():
                # stationary first-shot accuracy; spread penalty if view turning
                idx,head=s._trace(); h=can&(idx>=0)
                s.shots+=can; s.cool=np.where(can,6,s.cool)  # 0.1s
                e=np.where(h)[0]
                if len(e):
                    dmg=np.where(head[e],100.,36.); s.hp[e,idx[e]]-=dmg; s.hits[e]+=1; r[e]+=0.1
                    dead=s.hp[e,idx[e]]<=0; ke=e[dead]
                    s.kills[ke]+=1; r[ke]+=1.0; s.respawn[ke,idx[ke]]=48
            s.cool=np.maximum(s.cool-1,0)
            rs=s.respawn>0; s.respawn=np.maximum(s.respawn-1,0)
            back=rs&(s.respawn==0)
            if back.any():
                s.pos=np.where(back[...,None],s._spawn((s.n,NB)),s.pos); s.hp=np.where(back,100.,s.hp)
        r-=0.002*(fire&(s.cool<=0))  # tiny shot cost
        s.t+=1; done=s.t>=EP_STEPS
        info={}
        if done.any():
            info={'kills':s.kills[done].copy(),'shots':s.shots[done].copy(),'hits':s.hits[done].copy()}
            keep=(s.pos,);  # auto-reset finished envs
            m=done; s.pos[m]=s._spawn((int(m.sum()),NB)); s.hp[m]=100; s.respawn[m]=0; s.yaw[m]=0; s.pitch[m]=0
            s.cool[m]=0; s.t[m]=0; s.kills[m]=0; s.shots[m]=0; s.hits[m]=0
        return s.obs(),r,done,info
def teacher(o,rate=None):
    """Scripted: pick alive bot with smallest angular distance, turn toward head (clipped by bins), fire when on target."""
    n=o.shape[0]; b=o[:,:NB*5].reshape(n,NB,5); dy=b[...,0]*30; dp=b[...,1]*30; alive=b[...,3]>0
    dist=np.where(alive,np.hypot(dy,dp),1e9); i=dist.argmin(1); ar=np.arange(n)
    ey=dy[ar,i]; ep=dp[ar,i]; ok=alive.any(1)
    ay=np.abs(YAW_BINS[None]-ey[:,None]).argmin(1); ap=np.abs(PIT_BINS[None]-ep[:,None]).argmin(1)
    on=(np.hypot(ey,ep)<0.5)&ok
    return np.stack([ay,ap,on.astype(int)],1)
def run(policy,n=64,eps=2,seed=0):
    e=AimEnv(n,seed); o=e.reset(); K_=[];S=[];H=[]
    while len(K_)<n*eps:
        o,r,d,i=e.step(policy(o))
        if i: K_+=list(i['kills']);S+=list(i['shots']);H+=list(i['hits'])
    return np.mean(K_),np.sum(H)/max(1,np.sum(S))
if __name__=="__main__":
    import time
    rnd=lambda o:np.random.randint(0,[NY,NP,2],(o.shape[0],3))
    print('random kills/ep, acc',run(rnd)); 
    t=time.time(); e=AimEnv(256); e.reset()
    for _ in range(200): e.step(teacher(e.obs()))
    print('sps',256*200*REPEAT/(time.time()-t),'(ticks) /',256*200/(time.time()-t),'agent steps')
    print('teacher kills/ep, acc',run(teacher))
