"""Synthetic check of the fixed-anchor module, not a replay of discovery."""
from pathlib import Path
import os,sys,json
from collections import Counter
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from crnmf.support21 import compare
import numpy as np


def world(seed,mode):
    # Same generator as the v2.0 support counterexample for same, mixed,
    # efficiency. Read a single preselected pair against the known anchor.
    rng=np.random.default_rng(seed)
    n,p,G,K=60,2400,4,200
    A=rng.normal(size=n)
    base=rng.normal(0,.5,(G,1,p))
    L=base+rng.normal(0,.35,(G,n,p))
    genes=rng.permutation(p)
    same=rng.choice([-1,1],K)
    for g in range(G):
        k=genes[g*K:g*K+K] if mode in ['efficiency','distinct'] else genes[:K]
        sign=rng.choice([-1,1],K) if mode in ['mixed','efficiency'] else same
        if mode=='reverse' and g==1:
            sign=-sign
        if mode=='half' and g==1:
            k=genes[K//2:K+K//2]
        s=.4
        if mode=='weak':s=.03
        if mode=='noise':s=0
        L[g][:,k]+=s*np.outer(A,sign)
    C=np.exp(L)
    C=rng.poisson(C/C.sum(2,keepdims=True)*4.e5)
    V=np.log((C[:2]+.5)/C[:2].sum(2,keepdims=True))
    V-=V.mean(axis=1,keepdims=True)
    V/=V.std(axis=1,keepdims=True)
    if mode=='gain':V[1]*=2
    return V[0],V[1],np.arange(p),np.arange(p),A


def extra(seed,mode):
    """New seeds, smaller cohort, correlated residuals and an imperfect score."""
    rng=np.random.default_rng(seed)
    n,p,k=42,1100,70
    true=rng.normal(size=n)
    score=true+.25*rng.normal(size=n)
    X=rng.standard_t(6,(n,p))*.26
    Y=rng.standard_t(6,(n,p))*.26
    shared=rng.normal(size=(n,12)) @ rng.normal(size=(12,p))*.04
    X+=shared
    Y+=shared
    sx=rng.choice([-1.,1.],k)
    sy=rng.choice([-1.,1.],k)
    strength=.16 if mode=='lower' else .35
    if mode=='null':
        strength=0.
    start=k if mode=='distinct' else 0
    if mode=='redistributed':
        # Every ID stays involved, while concentration shifts to another half.
        sx[:k//2]*=.2
        sy[k//2:]*=.2
    X[:,:k]+=strength*true[:,None]*sx
    Y[:,start:start+k]+=strength*true[:,None]*sy
    return X,Y,np.arange(p),np.arange(p),score


def main():
    out={}
    for mode in ['same','mixed','reverse','distinct','half','gain','weak','noise','efficiency',
                 'extra_mixed','extra_distinct','extra_redistributed','extra_lower','extra_null']:
        if mode.startswith('extra_'):
            runs=[compare(*extra(i,mode[6:]),seed=0) for i in range(90010,90040)]
        else:
            runs=[compare(*world(i,mode),seed=0) for i in range(12000,12020)]
        d={key:dict(Counter(r[key] for r in runs)) for key in
           ['support','orientation','strength','reason']}
        d['n']=len(runs)
        d['simultaneous'] = dict(Counter('/'.join([r['support'],r['orientation'],r['strength']])
                                         for r in runs))
        for k in ['overlap','signed_cosine','gain_ratio']:
            a=[r[k] for r in runs if r[k] is not None]
            d['median_'+k]=float(np.median(a)) if a else None
        out[mode]=d
        print(mode,d['simultaneous'],flush=True)
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'validation'/'support21.json'
    (Path(__file__).resolve().parents[1] / "validation").mkdir(exist_ok=True)
    path.write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    main()
