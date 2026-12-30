"""Longitudinal information substitution: held-donor target vs donor-matched inputs.
No assumption about spare biological capacity. Time x donor x common features.
"""
import numpy as np
from scipy.stats import t as student

def _cosine(a,b):
    n=np.linalg.norm(a)*np.linalg.norm(b)
    if n<1e-10:raise ValueError('undefined geometry')
    return float(np.sum(a*b)/n)

def _loss(target,source,Q,ridge):
    # Fixed, unscaled ridge on measured log units. Every target column excluded
    # from the entire corresponding source. PRESS is exact for this fixed penalty.
    def press(X,p):
        B=np.linalg.pinv(X.T@X+np.diag(p),hermitian=True)
        H=X@B@X.T
        h=1-np.diag(H)
        if np.min(h)<1.e-6:raise ValueError('insufficient support for donor deletion')
        return (np.eye(len(X))-H)/h[:,None]
    base=press(Q,np.zeros(Q.shape[1]))@target
    denom=(base*base).sum(0)
    if min(denom)<1.e-9:raise ValueError('constant response')
    ans=[]
    for j,y in enumerate(target.T):
        X=np.c_[Q,np.delete(source,j,axis=1)]
        pred_error=press(X,np.r_[np.zeros(Q.shape[1]),np.full(source.shape[1]-1,ridge)])@y
        ans.append(pred_error@pred_error/denom[j])
    return np.asarray(ans)

def crossing(x,y,Q,ridge):
    # Same donor-level nuisance matrix in all 4 cells including for the denominator.
    A=np.c_[np.ones(len(x)),Q]
    clean=lambda X:X-A@np.linalg.lstsq(A,X,rcond=None)[0]
    def shape(r):
        G=r.T@r
        sd=np.sqrt(np.diag(G))
        if sd.min()<1.e-8:raise ValueError('constant feature')
        return (G/np.outer(sd,sd))[np.triu_indices(len(sd),1)]
    a,b=clean(x),clean(y)
    D=np.array([[_loss(v,u,A,ridge) for u in (x,y)] for v in (x,y)])
    J=D.mean(2)
    pre,post=J[:,1]-J[:,0]
    delta=J[1,1]-J[0,0]
    return np.array([_cosine(a,b),_cosine(shape(a),shape(b)),pre,post,delta,(pre+post)/2,delta-(pre+post)/2]),D

NAMES=['signed','geometry','getting_worse_pre','getting_worse_post','total_change','source_change','target_change']
def analyze(x,quality=None,*,ridge=5.,family=None,alignment=.80,loss=.10,alpha=.05):
    """One row for each adjacent transition, margins fixed; intervals are exploratory."""
    x=np.asarray(x,float)
    if x.ndim!=3 or x.shape[0]<2 or x.shape[1]<10 or x.shape[2]<3 or not np.isfinite(x).all():raise ValueError('expected finite time x donor x feature')
    T,n,_=x.shape
    if ridge<=0 or not 0<alpha<1 or (family is not None and family<T-1):raise ValueError('bad settings')
    q=np.zeros((T,n,0)) if quality is None else np.asarray(quality,float)
    if q.ndim!=3 or q.shape[:2]!=(T,n) or not np.isfinite(q).all():raise ValueError('bad covariate shape')
    family=family or T-1
    out=[]
    for k in range(T-1):
        Z=np.c_[q[k],q[k+1]]
        at=lambda b:crossing(x[k,b],x[k+1,b],Z[b],ridge)
        v,D=at(np.arange(n))
        jack=np.stack([at(np.arange(n)!=i)[0] for i in range(n)])
        norm=standardized_crossing(x[k],x[k+1],Z,ridge=ridge)
        std_delta=np.diff(norm.mean(2),axis=1).ravel()
        lower=v-student.isf(alpha/family,n-1)*np.sqrt(n-1)*jack.std(0)
        def passes(a):return bool(np.all(a[:2]>alignment) and np.all(a[2:4]>loss))
        out.append(dict(t0=k,t1=k+1,values=dict(zip(NAMES,v.tolist())),lower=dict(zip(NAMES,lower.tolist())),
                        losses=D.mean(2).tolist(),by_feature=D.tolist(),point=passes(v),screen=passes(lower),
                        normalized_delta=std_delta.tolist(),scale_consistent=bool(np.all(std_delta>loss)),
                        candidate=bool(passes(lower) and np.all(std_delta>loss))))
    return dict(n=n,features=x.shape[2],ridge=ridge,family=family,loss=loss,alignment=alignment,
                estimand='paired predictive information only',biological_reserve='not_measured',transitions=out)

def standardized_crossing(x,y,Q,ridge=5.):
    """LOO residual standardization. Diagonal of constrained ridge is zero.
    Uses only each training fold for centering, nuisance fit and scale.
    """
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or x.shape!=y.shape or ridge<=0:raise ValueError('paired matrices and positive ridge required')
    n,p=x.shape;Z=np.c_[np.ones(n),Q]
    B=np.zeros((2,p))
    E=np.zeros((2,2,p))
    for k in range(n):
        ix=np.arange(n)!=k
        g=np.linalg.pinv(Z[ix])
        if np.linalg.norm(Z[k]-Z[k]@g@Z[ix])>1.e-6:raise ValueError('unsupported covariate pattern')
        V=[a-Z@(g@a[ix]) for a in (x,y)]
        for a,u in enumerate(V):
            B[a]+=u[k]**2
        for b,v in enumerate(V):
            sd=v[ix].std(0)
            if sd.min()<1.e-10:raise ValueError('constant predictor')
            H=v/sd
            T=np.linalg.inv(H[ix].T@H[ix]+ridge*np.eye(p))
            for a,u in enumerate(V):
                beta=T@H[ix].T@u[ix]
                beta-=T*(beta.diagonal()/T.diagonal())[None,:]
                E[a,b]+=(u[k]-H[k]@beta)**2
    if B.min()<1.e-10:raise ValueError('constant target')
    return E/B[:,None,:]
