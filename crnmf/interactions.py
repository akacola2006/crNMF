"""Pair-specific shape beyond a separate radial effect for each anchor."""
import numpy as np

def u_center(matrix):
    a=np.asarray(matrix,float).copy()
    n=len(a)
    if a.ndim!=2 or a.shape!=(n,n) or n<4 or not np.isfinite(a).all() or not np.allclose(a,a.T):
        raise ValueError('symmetric matrix of >=4 anchors required')
    np.fill_diagonal(a,0.)
    rows=a.sum(1)/(n-2.)
    a-=rows[:,None]+rows[None,:]-rows.sum()/(n-1.)
    np.fill_diagonal(a,0.)
    return a

def trace(grams,i=0):
    b=np.stack([u_center(v) for v in grams])
    b=b.reshape(len(b),-1)
    norm=np.linalg.norm(b,axis=1)
    if norm.min()<1.e-10:return None
    unit=b/norm[:,None]
    return dict(strength=norm,similarity=unit@unit[i],relative_change=np.linalg.norm(b-b[i],axis=1)/norm[i])

def summarize(frames,start):
    if len(frames[0][0][0])<4:return None
    r=[trace([v[2] for v in f],start) for f in frames]
    ok=[a for a in r if a is not None]
    if not ok:return None
    return dict(usable=len(ok),**{k:np.median([t[k] for t in ok],0).tolist() for k in ok[0]})
