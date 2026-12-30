"""Exact range of two positive ratios on a finite convex hull.

Axes are vertices, independent queries, A/B/C/D. R = AB/(CD).
A maximum exists on a segment between two vertices: fix A/C at its
optimal value, then optimize B/D on a one-equality slice of the simplex.
This argument also applies to user-supplied polytopes of allowed changes.
"""
import numpy as np

def _positive(m):
    m=np.asarray(m,dtype=float)
    if m.ndim!=3 or m.shape[2]!=4 or min(m.shape)==0:
        raise ValueError("expected [vertices, queries, 4] positive cross moments")
    if not np.isfinite(m).all() or np.any(m<=0):
        raise ValueError("all four cross moments must be finite and positive")
    return m

def simplexes(rows,n):
    w=np.asarray(rows,dtype=float)
    if w.ndim!=2 or w.shape[1]!=n or not len(w) or not np.isfinite(w).all() or np.any(w<0) or not np.allclose(w.sum(1),1.,rtol=0,atol=1e-9):
        raise ValueError("each weight vector must be nonnegative and sum to one")
    return w/w.sum(1,keepdims=True)

def log_ratio(m):
    return np.log(m) @ np.array([1.,1.,-1.,-1.])

def envelope(m):
    """Return exact min/max log R on the convex hull, up to float precision."""
    m=_positive(m)
    scales=m.max(axis=0)
    m=m/scales
    if m.min()<1.e-60:
        raise ValueError("moments have excessive dynamic range across vertices")
    lv=log_ratio(m)
    low,high=lv.min(0),lv.max(0)
    if len(m)>1:
        a,b=np.triu_indices(len(m),1)
        # Bound memory for larger sets of vertices.
        block=max(1,100000//m.shape[1])
        for j in range(0,len(a),block):
            y,z=m[a[j:j+block]],m[b[j:j+block]]
            # R is homogeneous of degree zero. Parameterize by y+u*z
            # rather than y+t*(z-y) to retain roots near either endpoint.
            d=z
            def poly(s,t):
                return (d[...,s]*d[...,t],
                        d[...,s]*y[...,t]+d[...,t]*y[...,s],y[...,s]*y[...,t])
            h,i,l=poly(0,1)
            p,q,r=poly(2,3)
            # derivative of (h t^2 + i t + l)/(p t^2 + q t + r)
            A=h*q-i*p
            B=2*(h*r-l*p)
            C=i*r-l*q
            disc=B*B-4*A*C
            v=-.5*(B+np.copysign(np.sqrt(np.maximum(disc,0)),B))
            for num,den in ((v,A),(C,v)):
                with np.errstate(over='ignore'):
                    u=np.divide(num,den,out=np.zeros_like(num),where=den!=0)
                u=np.where((disc>=0)&(u>0),u,0)[...,None]
                score=log_ratio(y/np.maximum(u,1)+np.minimum(u,1)*z)
                low=np.minimum(low,score.min(0))
                high=np.maximum(high,score.max(0))
    off=log_ratio(scales)
    return low+off,high+off

def ratio_variance(h,quad):
    """Sampling variance of the log ratio of one kind, from its cells (first-order influence)."""
    a,b,c,d=quad
    z=np.stack([h[:,a]*h[:,c],h[:,b]*h[:,d],h[:,a]*h[:,d],h[:,b]*h[:,c]],axis=1)
    mean=z.mean(0)
    if (mean<=0).any() or len(h)<3:
        return np.nan
    return float((z/mean@np.array([1.,1.,-1.,-1.])).var(ddof=1)/len(h))

def without_sampling(m,v):
    """Moments [kinds,4] of one donor, their log ratios pulled together by the part of the spread that a finite
    number of cells explains. A donor whose kinds truly agree is not called fragile because it has few cells."""
    m=np.asarray(m,float);v=np.asarray(v,float)
    x=log_ratio(m)
    if len(x)<3 or not np.isfinite(v).all() or (v<=0).any():
        return m,None
    c=np.average(x,weights=1/v)
    true=max(0.,float(((x-c)**2).sum()/(len(x)-1)-v.mean()))
    y=c+np.sqrt(true/(true+v))*(x-c)
    return m*np.exp((y-x)[:,None]*np.array([.25,.25,-.25,-.25])),true

def radius(m,weights,factor=1.1,*,target=None,vertices=None,steps=22):
    """Certified fraction r of the reference composition replaceable by any
    admissible mixture. The center is always allowed, even for a restricted hull.
    If currently outside a fixed target, report NaN instead of a zero radius.
    """
    m=_positive(m)
    w=simplexes(np.asarray(weights)[None,:],len(m))[0]
    if not np.isfinite(factor) or factor<=1 or not 1<=steps<=48:
        raise ValueError("factor must exceed 1 and steps must be in 1..48")
    now=np.einsum('i,ijk->jk',w,m)
    if vertices is not None:
        v=simplexes(vertices,len(m))
        m=np.concatenate([now[None],np.einsum('vi,ijk->vjk',v,m)])
    current=log_ratio(now)
    anchor=current if target is None else np.broadcast_to(np.asarray(target,float),current.shape)
    if not np.isfinite(anchor).all():
        raise ValueError("invalid target log ratio")
    tol=np.log(factor)
    valid=np.abs(current-anchor)<=tol+1.e-12
    def within(x):
        lo,hi=envelope(x)
        return (lo>=anchor-tol-1.e-12)&(hi<=anchor+tol+1.e-12)
    lo=within(m).astype(float)
    hi=np.ones_like(lo)
    if len(m)>1 and np.any(valid&(lo<1)):
        for _ in range(steps):
            mid=(lo+hi)/2
            t=mid[None,:,None]
            ok=within((1-t)*now[None,:,:]+t*m)
            lo,hi=np.where(ok,mid,lo),np.where(ok,hi,mid)
    return np.where(valid,lo,np.nan),np.where(valid,hi,np.nan)

def analyze(spec):
    m=_positive(np.asarray(spec['moments'],float)[:,None,:])
    w=simplexes(np.asarray(spec.get('weights',np.full(len(m),1/len(m))))[None,:],len(m))[0]
    factor=float(spec.get('factor',1.10))
    v=spec.get('vertices')
    c=spec.get('target_ratio')
    if c is not None and (not np.isfinite(c) or c<=0):
        raise ValueError('target_ratio must be positive')
    lo,hi=radius(m,w,factor,target=None if c is None else np.log(c),vertices=v)
    start=np.einsum('i,ijk->jk',w,m)
    x=m if v is None else np.concatenate([start[None],np.einsum('vi,ijk->vjk',simplexes(v,len(m)),m)])
    a,b=envelope(x)
    return dict(status="outside_target" if np.isnan(lo[0]) else "estimated",
                current_log_ratio=float(log_ratio(start)[0]),range_log=[float(a[0]),float(b[0])],
                factor=factor,center='current' if c is None else 'fixed',target_ratio=c,
                replacement_fraction=None if np.isnan(lo[0]) else [float(lo[0]),float(hi[0])],
                interpretation="Numerical bracket for a fixed set of moments, not a confidence interval or a biological reserve.")
