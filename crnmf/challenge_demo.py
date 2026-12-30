"""Construct designed, sham-matched examples, with the same first episode in both worlds."""
import numpy as np

def panel(n=16,seed=31,mode='loss',p=144,m=12,noise=.24,replicate=False):
    rng=np.random.default_rng(seed)
    def signal():
        return rng.normal(size=(n,1,1,m,3))@rng.normal(size=(n,1,1,3,p))/np.sqrt(3)
    base,kick,drift=signal(),signal(),signal()
    err=np.random.default_rng([seed,9147]) if replicate else rng
    eps=err.normal(size=(n,2,5,m,p))*noise
    eps0=err.normal(size=eps.shape)*noise*.4
    if replicate:
        rng.normal(size=eps.shape)
        rng.normal(size=eps.shape)
    t=np.array([0,1,2,4,8.])
    common=.12*drift*t[None,None,:,None,None]
    sham=base+common+eps0
    a=np.array([[0.,1.,.48,.15,.03],[0.,1.,.48,.15,.03]])[None,:,:,None,None]
    if mode=='loss':a[0,1,:,0,0]=[0,1,.92,.86,.80]
    elif mode=='weak':a[0,1,:,0,0]=[0,.08,.04,.02,0]
    elif mode=='delayed':a[0,1,:,0,0]=[0,1,.95,.87,.02]
    elif mode=='gray':a[0,1,:,0,0]=[0,1,.77,.53,.245]
    elif mode=='absent':a*=0
    elif mode not in ('change','drift','stable','artifact','noise','flip'):raise ValueError(mode)
    X=base+common+eps+a*kick
    if mode=='change':X[:,1]+=a[0,1]*(signal()-kick)[:,0]
    if mode=='drift':X[:,1]+=signal()[:,0]
    if mode=='artifact':X[:,1,-1]+=signal()[:,0,0]
    if mode=='noise':
        X=eps
        sham=eps0
    if mode=='flip':
        X=base+common+eps
        X[:,:,1]-=2*base[:,:,0]
    return dict(frames=X,sham=sham,unit_ids=np.arange(n),row_ids=np.arange(m),feature_ids=np.arange(p),
                episode_ids=['A','B'],load=['pulse','pulse'],released=True,aligned=True,
                times=t,independent_units=True)
