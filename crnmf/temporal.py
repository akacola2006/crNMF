"""Time-resolved relation geometry, with frozen motif confirmation on other units.

A frame is anchor x features. Rows are aligned across time. Different
channels are allowed if only the relational shape is of interest.
"""
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment
from .inference import lower_rate

def _frame(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or min(a.shape)<1 or len(a)<3 or not np.isfinite(a).all():
        raise ValueError("each frame needs >=3 matched anchors and finite features")
    center=a.mean(0)
    v=a-center
    scale=float(np.linalg.norm(v))
    if not np.isfinite(scale) or scale<=np.finfo(float).eps*max(np.linalg.norm(a),1.e-30)*10:
        raise ValueError("no between-anchor contrast; geometry undefined")
    z=v/scale
    G=z@z.T
    e,U=np.linalg.eigh(G)
    root=U*np.sqrt(np.maximum(e,0))
    return z,root,G,scale,center

def _shape(A,B):
    # min orthogonal Procrustes, using only anchor-sized Gram factors
    fidelity=np.linalg.svd(A.T@B,compute_uv=False).sum()
    return float(np.sqrt(max(0.,2-2*min(1.,fidelity))))

def geometry(frames):
    """Coordinates may change in number; compare normalized centered Gram geometry."""
    F=[_frame(a) for a in frames]
    return _distances(F)

def _distances(F):
    if len(F)<3 or len({len(z[0]) for z in F})!=1:
        raise ValueError('>=3 frames and fixed anchor count required')
    D=np.zeros((len(F),len(F)))
    for i,j in combinations(range(len(F)),2):
        D[i,j]=D[j,i]=_shape(F[i][1],F[j][1])
    return D

def _links(F,names,steps):
    # Relative squared distance per edge. Scale refers to the full configuration.
    u,v=np.triu_indices(len(names),1)
    def dist(G):
        return np.diag(G)[u]+np.diag(G)[v]-2*G[u,v]
    ds=np.array([[dist(f[t][2]) for t in steps] for f in F])
    out=ds[:,1]-ds[:,0];end=ds[:,2]-ds[:,0]
    recovery=np.abs(out)-np.abs(end)
    return u,v,np.median(recovery,0),np.median(out,0),np.median(end,0),np.mean(recovery>0,0)

def _pair(a,b,comparable):
    z,_,_,s,c=a
    y,_,_,t,h=b
    ans=dict(log_scale_change=float(np.log(t/s)))
    if comparable:
        if z.shape!=y.shape:raise ValueError("matched features must have same dimension")
        ans.update(labeled=float(np.linalg.norm(z-y)),
                   centroid_relative=float(np.sqrt(len(z))*np.linalg.norm(c-h)/s),
                   raw_relative=float(np.linalg.norm(z-(t/s)*y+(c-h)/s)))
    if z.shape[1]==y.shape[1] and z.shape[1]<=128:
        rows,cols=linear_sum_assignment(-(z.T@y))
        ans['permuted']=float(np.linalg.norm(z[:,rows]-y[:,cols]))
    return ans

def _advance(D,starts):
    return np.array([(i,j,k) for i in starts for j in range(i+1,D.shape[-1]-1)
                     for k in range(j+1,D.shape[-1])],int)

def _details(D,s,e,r):
    a,b,c=s
    outward=D[:,a,b];end=D[:,a,c]
    valid=outward>=e
    hit=valid&(end<=r+1e-12)
    reduction=np.divide(outward-end,outward,out=np.zeros(len(D)),where=outward>1e-7)
    return dict(units=len(D),excursions=int(valid.sum()),returns=int(hit.sum()),
                moved_without_return=int((valid&~hit).sum()),no_departure=int((~valid).sum()),
                median_departure=float(np.median(outward)),median_end_distance=float(np.median(end)),
                median_recovered_fraction=float(np.median(reduction[valid])) if valid.any() else None,
                median_margin=float(np.median(np.minimum(outward-e,r-end))))

def analyze(X,times,*,clock='time',aligned_features=True,anchors=None,discovery=None,
            departure=.25,return_limit=.10,triplet=None,search='first',
            minimum_fraction=.50,alpha=.05,top=5,unit_ids=None,carrier_limit=None,
            edge_departure=.40,edge_return=.10,feature_names=None):
    """Analyze [time,anchors,features] or [units,time,anchors,features].
    Discovery and evaluation units must be independent. Individual records are
    never written. A 3D input yields a descriptive result only.
    """
    times=np.asarray(times,float)
    if times.ndim!=1 or not np.isfinite(times).all() or not (np.diff(times)>0).all() or len(times)<3:
        raise ValueError(">=3 strictly increasing finite times required")
    if clock not in ('time','ordered_state'):
        raise ValueError("clock must be time or ordered_state")
    if not 0<=return_limit<departure<=np.sqrt(2) or not 0<minimum_fraction<=1 or not 0<alpha<1 or type(top)!=int or top<0:
        raise ValueError("invalid limits")
    if type(aligned_features)!=bool or search not in ('first','any'):
        raise ValueError('invalid alignment flag or search mode')
    if carrier_limit is None:carrier_limit=departure
    if not 0<carrier_limit<=2:raise ValueError('invalid carrier_limit')
    if isinstance(X,np.ndarray) and X.ndim==4:seq=X
    elif isinstance(X,(list,tuple)) and len(X) and np.asarray(X[0]).ndim==3:seq=X
    else:seq=[X]
    if not len(seq) or any(len(s)!=len(times) for s in seq):raise ValueError("frame/time count")
    n=len(seq)
    if unit_ids is not None and (len(unit_ids)!=n or len(set(map(str,unit_ids)))!=n):
        raise ValueError('repeated or misaligned unit_ids')
    if n==1:
        if discovery is not None:raise ValueError('single trajectory is descriptive only')
        ref=np.ones(1,bool)
    elif discovery is None:ref=np.arange(n)<n//2
    else:
        ref=np.asarray(discovery)
        if ref.shape!=(n,) or ref.dtype.kind not in 'iub' or not np.isin(ref,[0,1]).all():
            raise ValueError('discovery is a binary mask per unit')
        ref=ref.astype(bool)
        if not ref.any() or ref.all():raise ValueError("need distinct discovery and evaluation units")
    F=[[_frame(v) for v in a] for a in seq]
    na=len(F[0][0][0])
    if not all(len(v[0])==na for f in F for v in f):raise ValueError("inconsistent anchors")
    if aligned_features and any(len({v[0].shape[1] for v in f})>1 for f in F):
        raise ValueError('unaligned features require aligned_features=false')
    labels=[f'A{i+1}' for i in range(na)] if anchors is None else list(map(str,anchors))
    if len(labels)!=na or len(set(labels))!=na:raise ValueError("anchor labels must be unique and fixed")
    D=np.stack([_distances(f) for f in F])
    if triplet is None:
        if len(times)>200 or (search=='any' and len(times)>65):
            raise ValueError('restrict the scan or supply a fixed triplet')
        tri=_advance(D,[0] if search=='first' else range(len(times)-2))
        i,j,k=tri.T
        margin=np.minimum(D[ref][:,i,j]-departure,return_limit-D[ref][:,i,k])
        idx=int(np.median(margin,0).argmax())
        steps=tri[idx].tolist();tried=len(tri)
    else:
        steps=list(triplet);tried=1
        if len(steps)!=3 or not all(type(i)==int for i in steps) or not 0<=steps[0]<steps[1]<steps[2]<len(times):
            raise ValueError('triplet must be three increasing, zero-based indices')
        tri=np.array([steps])
    a,b,c=steps
    report=~ref if n>1 else ref
    discovery_stats=_details(D[ref],steps,departure,return_limit)
    stats=_details(D[report],steps,departure,return_limit)
    G=[f for r,f in zip(report,F) if r]
    p=[_pair(f[a],f[c],aligned_features) for f in G]
    median={key:float(np.median([v[key] for v in p])) for key in set.intersection(*(set(r) for r in p))}
    hit=(D[report,a,b]>=departure)&(D[report,a,c]<=return_limit+1.e-12)
    returned_unmatched=None
    if aligned_features:
        returned_unmatched=int((hit&np.array([v['labeled']>=carrier_limit for v in p])).sum())
    sel=[f for r,f in zip(ref,F) if r]
    u,v,mag,_,_,_=_links(sel,labels,steps)
    _,_,gain,peak,end,positive=_links(G,labels,steps)
    # Rank in discovery only. Negative scores represent continued divergence.
    ranking=np.argsort(-mag,kind='stable')[:top]
    edges=[dict(left=labels[u[j]],right=labels[v[j]],discovery_gain=float(mag[j]),gain=float(gain[j]),
                at_excursion=float(peak[j]),at_end=float(end[j]),positive_fraction=float(positive[j])) for j in ranking]
    lo=lower_rate(stats['returns'],len(G),alpha) if n>1 else None
    status='descriptive'
    if n>1:status='replicated_shape_pattern' if lo>=minimum_fraction else 'not_confirmed'
    normalized=np.array([[np.log(frame[3]/f[a][3]) for frame in f] for f in G])
    from .motifs import search_edges
    from .interactions import summarize
    from .carriers import composition
    paths=search_edges(F,labels,ref,report,tri,times,departure=edge_departure,limit=edge_return,
                       top=top,alpha=alpha,rate=minimum_fraction)
    return dict(analysis='temporal',status=status,clock=clock,times=times.tolist(),
        indices=steps,selected_times=times[steps].tolist(),triplets_examined=tried,
        discovery=discovery_stats,evaluation=stats if n>1 else None,one_sided_lower=lo,
        limits=dict(departure=departure,return_limit=return_limit,carrier_limit=carrier_limit,
                    minimum_fraction=minimum_fraction,alpha=alpha),
        median_distance=np.median(D[report],0).tolist(),
        median_log_scale=np.median(normalized,0).tolist(),pair_specific=summarize(G,a),
        feature_shares=composition(G,steps,feature_names,top) if aligned_features else None,
        ending_metrics=median,shape_back_but_labeled_far=returned_unmatched,
        edges=edges,aligned_features=aligned_features,anchors=na,local_motifs=paths,
        local_limits=dict(departure=edge_departure,return_limit=edge_return),
        interpretation='Geometry only. The anchors and ordering must be justified independently. No functional or causal recovery is inferred.')
