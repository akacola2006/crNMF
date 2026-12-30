"""Independent-by-ID (not stochastically independent) complete reader substitutions."""
import numpy as np

def _vector(z,w,anchor=None):
    # z has donors x groups x panels. One comparison per group and panel.
    if anchor is None:anchor=z
    seen=np.isfinite(anchor)
    den=np.sqrt(np.maximum((seen*(w**2)[None,:,None]).sum(1,keepdims=True)-seen*(w**2)[None,:,None],0))
    t=np.nan_to_num(anchor)*w[None,:,None]
    rest=np.divide(t.sum(1,keepdims=True)-t,den,out=np.full_like(t,np.nan),where=den>1e-9)
    ok=np.isfinite(z)&np.isfinite(rest)
    n=ok.sum(0)
    def center(x):
        a=np.where(ok,x,0.)
        return np.where(ok,a-a.sum(0)/np.maximum(n,1),0.)
    a,b=center(z),center(rest)
    length=np.sqrt((a*a).sum(0)*(b*b).sum(0))
    r=np.divide((a*b).sum(0),length,out=np.full_like(length,np.nan),where=(length>1.e-9)&(n>=5))
    return r

def together(A,M,w,case,blocks,*,seed=0,B=1000,min_n=20):
    """Only compare identical donor x group positions. Same rank for EVERY group.
    Refit nuisance regression for each independent group in stratified description.
    Resampling conditions on these regressions, the model and list of usable positions.
    """
    from .transport import _res
    def calc(ix):
        x=A[ix].copy()
        for i,z in enumerate(M):
            for b in range(x.shape[2]):x[:,i,b]=_res(x[:,i,b],z[ix])
        x[~np.isfinite(x).all(2)]=np.nan
        r=_vector(x,w)
        def clean(a):return [float(y) if np.isfinite(y) else None for y in a]
        valid=np.isfinite(r).all()
        v=r.mean(0)
        n=np.isfinite(x[:,:,0]).sum(0)
        # One panel might simply identify a different common factor. Cross BOTH
        # group and panel: target rank l in g versus rank m outside g.
        matrix=[clean(_vector(x,w,x[:,:,j:j+1]).mean(0)) for j in range(x.shape[2])]
        return x,dict(n=len(x),n_by_group=n.tolist(),all_groups=bool(valid),cross_panel=matrix,
             r=[clean(row) for row in r],means=clean(v),primary_minus_last=float(v[0]-v[-1]) if valid else None)
    S,out=calc(np.arange(len(A)))
    out['bootstrap_unit']='components' if blocks is not None else 'donors'
    out['intervals']=None
    if case is not None and min(np.sum(case==0),np.sum(case==1))>=min_n:
        out['stratified']={str(v):calc(np.flatnonzero(case==v))[1] for v in [0,1]}
    if not B or not out['all_groups'] or min(out['n_by_group'])<min_n:return out
    rng=np.random.default_rng(seed)
    if blocks is not None:
        chunks=[np.flatnonzero(blocks==b) for b in np.unique(blocks)]
        if len(chunks)<6:return out
        draw=(np.concatenate([chunks[j] for j in row]) for row in rng.integers(0,len(chunks),(B,len(chunks))))
    else:
        key=np.zeros(len(A)) if case is None else case
        chunks=[np.flatnonzero(key==v) for v in np.unique(key)]
        draw=np.column_stack([rng.choice(a,(B,len(a))) for a in chunks])
    v=[];cross=[]
    for ii in draw:
        z=S[ii]
        v.append(_vector(z,w).mean(0))
        cross.append([_vector(z,w,z[:,:,0:1]).mean(0)[-1],_vector(z,w,z[:,:,-1:]).mean(0)[0]])
    v=np.stack(v);cross=np.stack(cross)
    ok=np.isfinite(v).all(1)
    out['valid_boot']=int(ok.sum())
    if ok.mean()>=.9:
        a=v[ok]
        out['intervals']=np.quantile(np.c_[a,a[:,0]-a[:,-1]],[.025,.975],axis=0).tolist()
        if np.isfinite(cross[ok]).all():
            out['first_last_ci']=np.quantile(cross[ok],[.025,.975],axis=0).tolist()
    return out
