"""Regression stress tests. Synthetic data only. python check_guards16.py"""
import sys as _s, pathlib as _p; _s.path.insert(0,str(_p.Path(__file__).resolve().parents[1]))
import json
from pathlib import Path
from collections import Counter
import numpy as np
from crnmf import axes, sim15, specific

def challenge(seed, case):
    rate=.05 if case in ('two','two_noisy','certified_two') else 0.
    noise=.005 if case in ('initial_failed','baseline_shift','small_change','weak_load',
                           'local_artifact','certified_two') else .10 if case=='near' else .35 if case=='two_noisy' else .16
    d=sim15.axes(seed,failing=rate,noise=noise,controls=case=='local_artifact')
    t=d['trials']
    truth=np.zeros(48,bool)
    if rate:
        truth=(t!=sim15.axes(seed,noise=noise)['trials']).any((1,2,3,4))
    if case=='certified_two':
        # Test the conditional bound on a low-noise synthetic experiment.
        ctrl=sim15.axes(seed,failing=rate,noise=0.)
        for z in (d,ctrl):
            z['x_test']=z['trials']-(z['sham_trials']-z['sham_trials'][:,:,:,:1])
        err=(d.pop('x_test')-ctrl.pop('x_test')).mean(2)
        assert np.sqrt((err**2).mean(-1)).max() < .02
        d['trial_unit_radius']=.02
    if case=='local_artifact':
        t[0,1,:,-1]+=.45
        d['control_trials'][0,1,:,-1]+=.45
    if case in ('initial_failed','baseline_shift','small_change','weak_load','near'):
        h=(sim15.axes(seed,noise=noise,second=.95)['trials']-t)[:,1,:,-1]/.90
        if case=='initial_failed':
            t[0,0,:,-1]+=.45*h[0]
            t[0,1,:,-1]+=.70*h[0]
        elif case=='baseline_shift':
            t[0,1]+=.65*h[0,:,None]
        elif case=='small_change':
            t[0,0,:,-1]+=.22*h[0]
            t[0,1,:,-1]+=.26*h[0]
        elif case=='weak_load':
            t[0,1,:,1]-=.90*h[0]
            t[0,1,:,-1]+=.03*h[0]
        elif case=='near':
            t[:8,1,:,-1]+=.22*h[:8]
    return d,truth

def only_comparison_moves(seed=919):
    r=np.random.default_rng(seed)
    groups=[];cohort=[];donor=[];case=[]
    for j in range(2):
        for i in range(24):
            a=r.uniform(.98,1.02,300)+.1*(i>=12)
            a[:6]=1+(-1 if i%2 else 1)*.6
            groups.append(dict(num=a,den=np.ones(300),var=1.,var_den=1.,n=100,depth=1.,level=1.,mean=np.ones(300)))
            cohort.append(j);case.append(i>=12);donor.append(i)
    return specific.compare(groups,donor,case,np.arange(300)<6,cohort=cohort,options=dict(permutations=499))

def flip(seed=17):
    d=sim15.axes(seed)
    r=np.random.default_rng(seed)
    n,a,m,p=d['reference_frames'].shape
    def orth(k):
        z=r.normal(size=(k,2))
        return np.linalg.qr(z-z.mean(0))[0]
    u,v=orth(m),orth(p)
    for key,s in [('reference_frames',.5),('test_frames',-.5)]:
        d[key]=(u*[1.,s])@v.T+.0001*r.normal(size=(n,a,m,p))
    return axes.analyze(d)['structure']

def run(start,reps):
    out={}
    for scenario in ('null','initial_failed','baseline_shift','small_change','weak_load',
                     'local_artifact','near','two','two_noisy','certified_two'):
        counter=Counter()
        for seed in range(start,start+reps):
            d,truth=challenge(seed,scenario)
            z=axes.reserve(d,48,.05/3)
            f=np.zeros_like(truth)
            f[z['units']['lost_indices']]=True
            counter['false_positive_runs']+=int(np.any(f&~truth))
            counter['exact_set']+=int(np.array_equal(f,truth))
            counter['at_least_one_true']+=int(np.any(f&truth))
            counter['lost_in_some']+=int(z['decision']=='lost_in_some')
            counter['population_'+z['population_decision']]+=1
            if scenario=='near':
                for k in ('trials','sham_trials'):
                    d[k]=np.repeat(d[k],16,axis=-1)
                w=axes.reserve(d,48,.05/3)
                counter['changed_by_x16']+=int(z['decision']!=w['decision'] or z['units']['lost_indices']!=w['units']['lost_indices'])
            if scenario=='certified_two':
                counter['certified_exact']+=int(z['units']['certified']['lost_indices']==np.flatnonzero(truth).tolist())
        out[scenario]=dict(counter)
        print(start,scenario,dict(counter),flush=True)
    return out

if __name__=='__main__':
    result=dict(runs_per_condition=100,old_seeds=run(0,100),new_seeds=run(30000,100),
                comparison_only=Counter(only_comparison_moves(s)['decision'] for s in range(919,939)),
                weak_mode_inversion=flip())
    path=Path(__file__).resolve().parents[1]/'validation'/'guards16.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),'utf-8')
