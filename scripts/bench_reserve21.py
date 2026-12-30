"""Paired failure checks on designed controls. No patient data required."""
from pathlib import Path
import sys, json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crnmf import roles

def fixture(kind,seed=82,n=16):
    rng=np.random.default_rng(seed)
    v=np.array([[1,1,0,0],[-1,-1,0,0],[0,0,1,1],[0,0,-1,-1]],float)/np.sqrt(2)
    mass=np.array([[.6,.6,.25,.25]]*4)
    if kind=='concentration':mass[2:,2:]=[.45,.05]
    x=1+v[None,:,:]*np.sqrt(mass[:,None,:])
    x=np.repeat(x[None],n,axis=0)
    x=x*rng.uniform(.8,1.2,(n,1,1,1))+rng.uniform(.1,.2,(n,1,1,4))
    c=np.ones((n,4,4))
    d=dict(activities=x,aligned=True,unit_ids=np.arange(n),times=np.arange(4),
           row_ids=list('WXYZ'),carrier_ids=list('abcd'),independent_units=True,caps=c)
    if kind=='concentration':
        c[:,:,2:]=0
    elif kind in ('step','interval','pulse','linear','structural','mild','partial','moderate','random_null'):
        if kind=='linear':c[:,:,:2]=np.linspace(1,0,4)[None,:,None]
        else:
            c[:,2:,:2]=0
            if kind=='pulse':c[:,3]=1
            if kind=='interval':d['caps_upper']=1.
            if kind=='structural':d['activities'][:,2:]=d['activities'][:,2:,:,[2,3,0,1]]
            if kind in ('mild','partial','moderate','random_null'):
                new={'mild':.65,'partial':.25,'moderate':.45,'random_null':.96}[kind]
                c[:,:,:2]=np.clip(np.array([.96,.96,new,new])[None,:,None]+rng.normal(0,.13,(n,4,2)),0,1.3)
    elif kind in ('demand','pool','opposite'):
        # Same nominal deletion. Swap demand and supply independently in R^2.
        z=np.array([[1.,0],[1.,0],[0,1],[0,1]])
        d['atoms']=np.tile(z,(n,4,1,1))
        d['failures']=[[1,0,0,0]]
        c[:,:,2:]=0
        if kind=='demand':
            d['atoms'][:,2:,[0,2]]=d['atoms'][:,2:,[2,0]]
        if kind=='pool':
            d['atoms'][:,2:,[1,2]]=d['atoms'][:,2:,[2,1]]
        if kind=='opposite':
            d['atoms'][:,2:,[0,1,2,3]]=d['atoms'][:,2:,[2,3,0,1]]
    elif kind!='stable':raise ValueError(kind)
    return d

def bench(reps=30):
    options=dict(axis='time',max_gap=1.)
    out={}
    for kind in ('stable','concentration','step','demand','pool','opposite','interval','structural','pulse','linear','mild','partial','moderate','random_null'):
        n=100 if kind=='random_null' else (reps if kind in ('mild','partial','moderate') else 1)
        candidates=0; summaries=[]
        for i in range(n):
            r=roles.analyze(fixture(kind,82+i),options)
            a=r['paired_failures'][0]
            if r['model']['status']=='candidate':candidates+=1
            summaries.append({k:a[k]['value'][1] for k in ('residual_rise','pool_effect','demand_effect','made_up_fall')})
            if i==0:out[kind]=dict(first_status=r['model']['status'],trials=n,
                  first_matched=r['model']['windows'][0]['matched_ids'],
                  first_gap=r['made_up']['value'],first_paired_made=[t['made_up']['value'] for t in r['paired_failures']])
        out[kind].update(candidates=candidates,means={k:float(np.mean([d[k] for d in summaries])) for k in summaries[0]})
        print(kind,candidates,n)
    return out

if __name__=='__main__':
    result=bench()
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'validation'/'reserve21.json'
    (Path(__file__).resolve().parents[1] / "validation").mkdir(exist_ok=True)
    p.write_text(json.dumps(result,allow_nan=False,indent=2),'utf8')
