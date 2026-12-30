"""Seeded examples and explicit simulation controls."""
import numpy as np

def series(condition='swap',seed=5,n=32):
    """Return paths with 7 common anchors, 5 coordinates."""
    rng=np.random.default_rng(seed)
    X=[]
    x=rng.uniform(.5,2,(7,5))
    change=np.zeros_like(x);change[1,2]=6.;change[3,0]=4.
    for _ in range(n):
        v=x+rng.normal(0,.08,x.shape)
        if condition=='swap':end=v[:,[1,3,4,2,0]]
        elif condition=='same':end=v
        elif condition=='scale':end=v*3
        elif condition=='persistent':end=v+change
        elif condition=='flat':end=v
        else:raise ValueError(condition)
        u=np.zeros_like(change) if condition=='flat' else change
        path=np.stack([v,v+.25*u,v+u,v+.85*u,end])
        X.append(path+rng.normal(0,.006,path.shape))
    return dict(frames=np.array(X),times=np.array([0.,1.,2.,3.,5.]),unit_ids=np.arange(n))

def scores(seed=8):
    rng=np.random.default_rng(seed)
    d=np.repeat(np.arange(40),180)
    t=np.tile(np.repeat(['I','II','III'],60),40)
    case=d>=24
    H=np.exp(.08*rng.normal(size=(len(d),4)))
    factor=rng.choice([-1,1],size=40)[d]
    u=.65*rng.choice([-1,1],size=len(d))*case
    H[:,0]*=np.exp(u)
    H[:,2]*=np.exp(factor*u)
    return dict(H=H,donor=d,kind=t,case=case,ref=d<12)

def nine(seed=0,columns=1500):
    """One unit for each of the nine combinations of relation and carriers, and one whose middle time is badly measured."""
    from .dual import NAMES,STATES
    from .worlds import world
    frames,qc,ids=[],[],[]
    for a in STATES:
        for b in STATES:
            x,q=world(a,b,columns=columns,rng=[seed,len(ids)])
            frames.append(x);qc.append(q);ids.append(NAMES[a,b])
    x,q=world('kept','kept',columns=columns,bad_rows=3,shared_artifact=1.5,rng=[seed,99])
    return dict(frames=np.array(frames+[x]).astype(np.float32),times=np.arange(5.),qc=np.array(qc+[q]),unit_ids=np.array(ids+['stable_bad_rows']))
