"""Reference-only KL-NMF, restart alignment and disjoint, positive readouts."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix

def as_counts(x):
    if np.ndim(x)!=2:raise ValueError('X must be two-dimensional')
    x=csr_matrix(x,dtype=np.float64,copy=False)
    if x.ndim!=2 or min(x.shape)==0 or not np.isfinite(x.data).all() or (x.data<0).any():
        raise ValueError('X must be finite, nonnegative and two-dimensional')
    if not x.has_canonical_format:
        x=x.copy()
        x.sum_duplicates()
    return x

def _run(x,k,iters,seed,w=None):
    if w is None:
        w=x[np.random.default_rng(seed).choice(len(x),k,replace=False)]+.5*x.mean(0)+1.e-12
    w=w/w.sum(1,keepdims=True)
    h=np.repeat(x.sum(1,keepdims=True)/k,k,1)
    for _ in range(iters):
        h*=(x/(h@w+1.e-12))@w.T
        w*=h.T@(x/(h@w+1.e-12))
        w/=w.sum(1,keepdims=True)+1.e-12
    y=h@w+1.e-12
    if w.sum(1).min()<.99:
        raise ValueError('empty NMF component. Reduce k or increase training data')
    return float((y-x*np.log(y)).sum()/x.sum()),w

def learn(X,donor,features,*,k=6,genes=1000,panel_size=32,restarts=4,iters=100,train_cells=1200,seed=0):
    """X must contain training rows only. NMF uses a donor-balanced subsample."""
    X=as_counts(X)
    if not (k>=4 and genes>=k*panel_size and panel_size>0 and restarts>=2 and iters>=1 and train_cells>=k):
        raise ValueError('need k>=4, genes>=k*panel_size, positive iters and >=2 restarts')
    dep=X.sum(axis=1).A1
    if dep.min()<=0 or len(dep)!=len(donor) or X.shape[1]!=len(features):
        raise ValueError('inconsistent dimensions or empty training rows')
    y=X.multiply((np.median(dep)/dep)[:,None]).tocsr()
    mu=y.mean(0).A1
    disp=(y.power(2).mean(0).A1-mu**2)/np.maximum(mu,1.e-12)
    eligible=np.flatnonzero((y>0).getnnz(axis=0)>.02*y.shape[0])
    take=eligible[np.argsort(-disp[eligible],kind='stable')[:genes]]
    if len(take)<k*panel_size:
        raise ValueError('insufficient expressed features. Lower panel_size')
    rng=np.random.default_rng(seed)
    rows=[rng.permutation(np.flatnonzero(donor==u)) for u in np.unique(donor)]
    ix=np.concatenate(rows)
    ix=ix[np.argsort(np.concatenate([np.arange(len(a)) for a in rows]),kind='stable')[:train_cells]]
    x=X[ix][:,take].toarray()
    x=x[x.sum(1)>0]
    if len(x)<k:
        raise ValueError('too few nonempty rows')
    runs=sorted((_run(x,k,iters,seed*1000+i) for i in range(restarts)),key=lambda a:a[0])
    norm=lambda q:q/np.linalg.norm(q,axis=1)[:,None]
    stack=[runs[0][1]]
    sim=[]
    for _,w in runs[1:]:
        cos=norm(stack[0])@norm(w).T
        a,b=linear_sum_assignment(-cos)
        sim.append(cos[a,b])
        stack.append(w[b])
    loss,W=_run(x,k,min(30,iters),seed,np.median(stack,axis=0)+1.e-12)
    ranks=W*np.log((W+1.e-18)/(W.mean(0)+1.e-18))
    # Constrained allocation with genuinely positive lift; never assign a gene twice.
    panels=[]
    for j in range(k):
        order=np.argsort(-ranks[j],kind='stable')
        ix=order[(W.argmax(0)[order]==j)&(ranks[j,order]>0)][:panel_size]
        if len(ix)<panel_size:
            raise ValueError(f'program {j+1} has only {len(ix)} specific features. Lower panel_size or k')
        panels.append(np.asarray(features)[take[ix]].tolist())
    return dict(type='panels',panels=panels,stability=np.min(sim,axis=0).tolist(),
                kl_objective=loss,training_cells=len(x),basis_features=np.asarray(features)[take].tolist(),
                basis=W.tolist())

def panel_scores(X,features,panels,depth=None):
    """Use full library size, never selected-panel sum. Feature order may differ."""
    X=csr_matrix(X,copy=False)
    if X.data.dtype.kind not in 'fui' or not np.isfinite(X.data).all() or np.any(X.data<0):
        raise ValueError('X must be finite nonnegative counts')
    if len(features)!=X.shape[1] or len(set(features))!=len(features):
        raise ValueError('features must uniquely name all columns')
    if len(panels)<4 or not all(len(q) for q in panels):
        raise ValueError('at least four nonempty panels required')
    f={v:i for i,v in enumerate(features)}
    chosen=[v for p in panels for v in p]
    if len(chosen)!=len(set(chosen)):
        raise ValueError('overlapping panel genes')
    if not set(chosen)<=f.keys():
        raise ValueError(f'{len(set(chosen)-f.keys())} frozen features missing. Different panels require refitting')
    dep=X.sum(axis=1,dtype=float).A1 if depth is None else np.asarray(depth,float)
    if dep.shape!=(X.shape[0],) or not np.isfinite(dep).all() or dep.min()<=0:
        raise ValueError('invalid full depths')
    sub=X[:,[f[v] for v in chosen]]
    offsets=np.cumsum([0]+list(map(len,panels)))
    H=np.column_stack([sub[:,i:j].sum(axis=1,dtype=float).A1 for i,j in zip(offsets,offsets[1:])])
    if np.any(H.sum(1)>dep*(1+1e-8)):
        raise ValueError('panel sums exceed total depth')
    return H/dep[:,None]

def project(X,features,model,*,iters=100,batch_size=512):
    """Simplex KL projection on the fixed selected-feature support of learn().
    Retain the library separately if absolute magnitude is of interest.
    """
    X=as_counts(X)
    f={v:i for i,v in enumerate(features)}
    ids=model['basis_features']
    if len(features)!=X.shape[1] or len(f)!=len(features) or len(set(ids))!=len(ids) or not set(ids)<=f.keys():
        raise ValueError('missing or duplicate basis features')
    if type(iters)!=int or iters<1 or type(batch_size)!=int or batch_size<1:raise ValueError('invalid iterations or batch size')
    w=np.asarray(model['basis'],float)
    if (w.ndim!=2 or not w.size or w.shape[1]!=len(ids) or not np.isfinite(w).all()
        or w.min()<0 or not np.allclose(w.sum(1),1.) or w.sum(0).min()<=0):
        raise ValueError('invalid KL dictionary')
    results=[]
    sel=[f[i] for i in ids]
    for j in range(0,X.shape[0],batch_size):
        x=X[j:j+batch_size,sel].toarray()
        if x.sum(1).min()<=0:raise ValueError('empty projection on selected features')
        x/=x.sum(1,keepdims=True)
        h=np.ones((len(x),len(w)))/len(w)
        for _ in range(iters):
            h*= (x/np.maximum(h@w,1.e-30))@w.T
            h/=h.sum(1,keepdims=True)
        results.append(h)
    return np.vstack(results)
