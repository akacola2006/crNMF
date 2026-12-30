"""Anchor-aligned ID concentration, orientation and amplitude on a common panel.

All sums use distinct donors, including the mean terms in a covariance.
A contribution here is an observable covariance, not a causal effect.
"""
from functools import lru_cache
from collections import Counter
from math import comb, prod
import numpy as np
from scipy.stats import t as student


@lru_cache(maxsize=None)
def _distinct(slots):
    """Formal sum over all distinct donor assignments of a list of monomials."""
    if len(slots) == 1:
        return {slots: 1}
    first, rest = slots[0], slots[1:]
    out = Counter()
    # Place first independently, then subtract its mutually exclusive collisions.
    for term, value in _distinct(rest).items():
        out[tuple(sorted((first, *term)))] += value
    for j, slot in enumerate(rest):
        merged = tuple(a + b for a, b in zip(first, slot))
        other = tuple(sorted((merged, *rest[:j], *rest[j+1:])))
        for term, value in _distinct(other).items():
            out[term] -= value
    return dict(out)


@lru_cache(maxsize=300)
def _formula(i, j, n):
    """Product of i cov(X,A)'s and j cov(Y,A)'s. No centring assumption."""
    out = Counter()
    for b in range(i + 1):
        for c in range(j + 1):
            # Each covariance uses E[XA] or the negative product E[X]*E[A].
            t = i + j - b - c
            slots = ([(1, 0, 1)]*b + [(0, 1, 1)]*c + [(1, 0, 0)]*(i-b)
                     + [(0, 1, 0)]*(j-c) + [(0, 0, 1)]*t)
            scale = ((-1)**t * comb(i, b) * comb(j, c)
                     / prod(range(n-len(slots)+1, n+1)))
            for term, v in _distinct(tuple(sorted(slots))).items():
                out[term] += v * scale
    return dict(out)


_ORDERS = ((2,0), (0,2), (1,1), (4,0), (0,4), (2,2))


def _moments(x, y, z, blocks):
    """Return full and delete-block U statistics. Work in chunks if needed."""
    n, p = x.shape
    r = int(blocks.max()+1)
    sizes = np.r_[n, n - np.bincount(blocks)]
    B = np.eye(r)[blocks].T
    sections = {int(s): [_formula(i, j, int(s)) for i, j in _ORDERS] for s in set(sizes)}
    terms = {t for row in sections[n] for t in row}
    zpow = [z**i for i in range(5)]
    sums = {}
    for a,b,c in {v for t in terms for v in t}:
        if a+b == 0:
            full = zpow[c].sum()
            sums[(a,b,c)] = np.r_[full, full - B @ zpow[c]][:,None]
    # Calculate all the basis sums by one small matrix multiplication per (a,b).
    base = np.vstack((np.ones(n), 1-B))
    for a in range(5):
        for b in range(5-a):
            if a+b == 0:
                continue
            if a and b:
                v = (x if a == 1 else x**a)*(y if b == 1 else y**b)
            elif a:
                v = x if a == 1 else x**a
            else:
                v = y if b == 1 else y**b
            mult = np.vstack([u*base for u in zpow]) @ v
            for c in range(5):
                sums[(a,b,c)] = mult[(r+1)*c:(r+1)*(c+1)]
    # Collect only scalar results, never a gene x gene matrix.
    values = {}
    for t in terms:
        vals = [sums[v] for v in sorted(t,key=lambda k:k[0]+k[1])]
        v = vals[0]
        for entry in vals[1:]:
            v = v * entry
        values[t] = v.sum(axis=1)
    return np.array([[sum(values[t][k]*u for t,u in f.items()) for f in sections[int(s)]]
                     for k,s in enumerate(sizes)])


def _interval(v, critical):
    """Delete-group jackknife normal approximation (slightly unequal blocks)."""
    if not np.isfinite(v).all():
        return None
    lo = v[0]
    err = v[1:].std() * np.sqrt(len(v)-2)
    return [float(lo-critical*err), float(lo+critical*err)]


def _sensitivity(v, critical, plugin, lower):
    """Envelope includes the raw plug-in ratio, and charges the full excess
    beyond a feasible endpoint as extra width towards the interior."""
    raw=_interval(v,critical)
    center=float(np.clip(v[0],lower,1.))
    radius=.5*(raw[1]-raw[0])+abs(v[0]-center)
    return [float(max(lower,min(plugin,center-radius))),float(min(1.,max(plugin,center+radius)))]


def _id_bounds(x, y, a, floor, alpha):
    """Simultaneous bounds under an independent Gaussian linear error model."""
    n, p = x.shape
    q = student.isf(alpha/(4*p), n-2)
    known, possible = [], []
    for v in (x,y):
        slope = (a @ v) / n
        se = np.sqrt(np.maximum(0., (v*v).mean(axis=0)-slope*slope)/(n-2))
        known.append(np.abs(slope) - q*se > floor)
        possible.append(np.abs(slope) + q*se > floor)
    k1,k2 = known
    p1,p2 = possible
    n_possible = int((p1 | p2).sum())
    n_shared = int((p1 & p2).sum())
    n_unique = int(((k1 & ~p2) | (k2 & ~p1)).sum())
    interval = None
    if (k1 | k2).any():
        interval = [int((k1 & k2).sum())/n_possible, n_shared/(n_shared+n_unique)]
    return dict(floor=floor, certain=[int(k1.sum()),int(k2.sum())],
                possible=[int(p1.sum()),int(p2.sum())], jaccard=interval)


def _ids(ids, n):
    v = np.asarray(ids)
    if v.ndim != 1 or len(v) != n:
        raise ValueError('one ID per column is required')
    if any(z is None or (isinstance(z, (float,np.floating)) and not np.isfinite(z)) for z in v):
        raise ValueError('missing feature ID')
    f = v.astype(str)
    if np.any(np.char.strip(f)=='') or len(np.unique(f)) != len(f):
        raise ValueError('feature IDs must be unique and nonempty')
    return f


def compare(X, Y, ids_x, ids_y, anchor, *, seed=0, blocks=10, alpha=.05,
            min_common=50, min_n=24, effect_floor=.30):
    """Compare two donor x feature panels against an external, held-fixed score.

    The columns should be in comparable units (e.g. standardized residuals).
    Donors must be paired, independent across rows and already aligned; exclude
    both compared groups when estimating the anchor. A change in concentration
    does not prove absence of a gene. Classification thresholds are descriptive.
    """
    x,y,a = (np.asarray(v, dtype=float) for v in (X,Y,anchor))
    if x.ndim!=2 or y.ndim!=2 or a.ndim!=1 or len(x)!=len(y) or len(x)!=len(a):
        raise ValueError('two matrices and a vector on identical donors are required')
    if any(not np.isfinite(v).all() for v in (x,y,a)):
        raise ValueError('use complete paired observations only')
    if not (0 < alpha < 1 and np.isfinite(effect_floor) and effect_floor>0):
        raise ValueError('invalid alpha or effect_floor')
    if not all(isinstance(t,(int,np.integer)) for t in (min_n,min_common,blocks)):
        raise ValueError('integer size limits are required')
    if min_common < 1 or min_n < 12 or blocks < 3:
        raise ValueError('invalid minimum common features, donors or jackknife groups')
    ix,iy = _ids(ids_x,x.shape[1]),_ids(ids_y,y.shape[1])
    _,u,v = np.intersect1d(ix,iy,assume_unique=True,return_indices=True)
    n = len(a)
    out = dict(n=n,n_common=len(u),n_variable=None,columns=[len(ix),len(iy)],
               support='unresolved',orientation='unresolved',strength='unresolved',
               overlap=None,signed_cosine=None,gain_ratio=None,reason='ok',
               id_bounds=None,intervals={},alpha=float(alpha))
    def abstain(reason):
        out['reason']=reason
        return out
    if n < min_n:
        return abstain('few_donors')
    if len(u)<min_common:
        return abstain('few_common_ids')
    if not a.std()>0:
        return abstain('constant_anchor')
    a=(a-a.mean())/a.std()
    x=x[:,u]
    y=y[:,v]
    ok=(np.ptp(x,axis=0)>0)&(np.ptp(y,axis=0)>0)
    out['n_variable']=int(ok.sum())
    if out['n_variable']<min_common:
        return abstain('few_variable_common_ids')
    x=x[:,ok]
    y=y[:,ok]
    x-=x.mean(axis=0)
    y-=y.mean(axis=0)
    out['id_bounds']=_id_bounds(x,y,a,float(effect_floor),alpha)
    b=min(blocks,n)
    group=np.random.default_rng(seed).permutation(n)%b
    out['blocks']=int(b)
    var_a=np.r_[a.var(ddof=1),[a[group!=j].var(ddof=1) for j in range(b)]]
    if var_a.min() < .05:
        return abstain('anchor_depends_on_one_block')
    p=x.shape[1]
    # Bound the temporary arrays for large universes.
    vals=sum(_moments(x[:,l:l+4096],y[:,l:l+4096],a,group) for l in range(0,p,4096))
    if not np.isfinite(vals).all():
        raise ValueError('moment overflow, use standardized panels')
    out['moments']=dict(zip(('xx','yy','xy','xxxx','yyyy','xxyy'),vals[0].tolist()))
    crit=float(student.isf(alpha/2,b-1))
    # Normalize by the variance of the reference to damp leverage common to
    # all products. It cancels out in the cosines and the norm ratio.
    norm=vals/(var_a[:,None]**np.array([2,2,2,4,4,4]))
    if not np.isfinite(norm).all():
        return abstain('unstable_moments')
    xx,yy,xy,xxxx,yyyy,xxyy=norm.T
    def strong(v):
        return bool(v.min()>0 and _interval(v,crit)[0]>0)
    if not (strong(xx) and strong(yy)):
        return abstain('weak_second_moment')
    ratio=.5*(np.log(yy)-np.log(xx))
    lo,hi=_interval(ratio,crit)
    out['gain_ratio']=float(np.exp(ratio[0]))
    out['intervals']['gain_ratio']=[float(np.exp(lo)),float(np.exp(hi))]
    tol=np.log(1.25)
    if lo>tol:
        out['strength']='y_larger'
    elif hi<-tol:
        out['strength']='x_larger'
    elif lo>=-tol and hi<=tol:
        out['strength']='comparable'
    cosine=xy/np.sqrt(xx*yy)
    ci=_interval(cosine,crit)
    out['signed_cosine']=float(np.clip(cosine[0],-1,1))
    out['intervals']['signed_cosine']=ci
    if not (strong(xxxx) and strong(yyyy)):
        return abstain('weak_fourth_moment')
    overlap=xxyy/np.sqrt(xxxx*yyyy)
    oi=_interval(overlap,crit)
    out['overlap']=float(np.clip(overlap[0],0,1))
    out['intervals']['overlap']=oi
    # Ratios are biased even with unbiased products. The direct scores are
    # also sensitive to noise. Report both and require a stable classification.
    bx,by=(a@x)/n,(a@y)/n
    if min(np.linalg.norm(bx),np.linalg.norm(by))==0:
        return abstain('zero_plugin')
    direct_cos=float((bx@by)/(np.linalg.norm(bx)*np.linalg.norm(by)))
    direct_overlap=float(((bx*bx)@(by*by))/(np.linalg.norm(bx*bx)*np.linalg.norm(by*by)))
    out['plugin']=dict(signed_cosine=direct_cos,overlap=direct_overlap)
    ci=_sensitivity(cosine,crit,direct_cos,-1.)
    oi=_sensitivity(overlap,crit,direct_overlap,0.)
    out['sensitivity']=dict(overlap=oi,signed_cosine=ci)
    if oi[0]>.70:
        out['support']='shared'
    elif oi[1]<.30:
        out['support']='distinct'
    elif oi[0]>=.30 and oi[1]<=.70:
        out['support']='partial'
    if out['support']=='shared':
        if ci[0]>.5:
            out['orientation']='aligned'
        elif ci[1]<-.5:
            out['orientation']='reversed'
        elif ci[0]>-.5 and ci[1]<.5:
            out['orientation']='mixed'
    if out['support']=='unresolved':
        return abstain('overlap_uncertain')
    return out
