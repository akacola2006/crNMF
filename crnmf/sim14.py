"""Matched synthetic worlds. Synthetic effect sizes, not biological priors."""
import numpy as np

def make(seed=20261229,n=48,changed=True,different=False,lost=True,noise=.16,r=3,
         second=None,step=1.,error=0.,reverse=False):
    rng=np.random.default_rng(seed)
    m,p=6,16
    # A calibrated linear endpoint sees only the first two feature coordinates.
    # Swapping the other two halves preserves XX' and leaves that output alone.
    x=rng.normal(size=(n,m,p))
    y=x.copy()
    if changed:y[:,:,2:]=x[:,:,2:][:,:,::-1]
    w=np.eye(p)[:,:2]
    def assay(a):return a[:,None]+noise*rng.normal(size=(n,r,m,p))
    a,b=assay(x),assay(y)
    f=x@w
    g=y@w + (1. if different else 0.) # independent gain downstream
    f=f+rng.normal(size=f.shape)*.03
    g=g+rng.normal(size=g.shape)*.03
    if reverse:b=assay(-x)
    shape=(n,2,r,4,24)
    first=rng.normal(size=(n,1,1,1,24))
    impulse=rng.normal(size=first.shape)
    clock=np.asarray([0.,1.,2.,4.])[None,None,None,:,None]
    sham=first+.08*clock*rng.normal(size=(n,2,1,1,24))
    end=(.74 if lost else .05) if second is None else second
    traj=np.array([[0.,1.,.32,.05],[0.,step,.32*step,step*end]])[None,:,:,None]
    trials=sham+impulse*traj[:,:,None]
    return dict(reference_frames=a,test_frames=b,independent_replicates=True,aligned=True,
                unit_ids=np.arange(n),row_ids=np.arange(m),feature_ids=np.arange(p),
                readout_map=w,structure_error=error,structure_margin=.25,independent_units=True,
                output_kind='functional',reference_output=f,test_output=g,systematic_error=0.,margin=.3,
                trials=trials+noise*rng.normal(size=shape),sham_trials=sham+noise*.5*rng.normal(size=shape),
                times=clock.ravel(),episode_ids=['A','B'],load=['pulse','pulse'],released=True,
                independent_trial_replicates=True,trial_error=error,recovery_kind='functional',
                min_impact=.55,match_margin=.35,return_limit=.28,loss_margin=.24)
