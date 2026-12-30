"""Local excursions not required to follow the global geometry."""
import numpy as np
from .inference import lower_rate

def edge_paths(frames):
    n=len(frames[0][0][0])
    i,j=np.triu_indices(n,1)
    def path(frame):
        g=frame[2]
        return ((n-1)/2)*(g[i,i]+g[j,j]-2*g[i,j])
    return i,j,np.array([[path(v) for v in f] for f in frames])

def search_edges(frames,labels,selection,report,triples,times,*,departure,limit,top,alpha,rate):
    """Select at most one triplet for each edge, then test a fixed directional
    excursion/return in independent units. Normalize by mean squared distance."""
    if not 0<=limit<departure:raise ValueError('edge_return must be smaller than edge_departure')
    if top==0:return []
    u,v,Y=edge_paths(frames)
    n=Y.shape[-1]
    if len(triples)*n*int(selection.sum())>300_000_000:
        raise ValueError('reduce number of anchors/frames or set top=0')
    best=np.full(n,-np.inf)
    trip=np.zeros(n,int);sign=np.zeros(n,int)
    A=Y[selection]
    for h,(i,j,k) in enumerate(triples):
        a=A[:,j]-A[:,i]
        back=limit-np.abs(A[:,k]-A[:,i])
        for p in (1,-1):
            score=np.median(np.minimum(p*a-departure,back),axis=0)
            accept=score>best
            best[accept]=score[accept];sign[accept]=p;trip[accept]=h
    order=np.argsort(-best,kind='stable')[:top]
    out=[]
    for f in order:
        st=triples[trip[f]]
        i,j,k=map(int,st)
        trajectory=Y[report,:,f]
        peak=sign[f]*(trajectory[:,j]-trajectory[:,i])
        tail=trajectory[:,k]-trajectory[:,i]
        hit=(peak>=departure-1.e-12)&(np.abs(tail)<=limit+1.e-12)
        l=lower_rate(int(hit.sum()),len(hit),alpha/len(order)) if len(frames)>1 else None
        out.append(dict(left=labels[u[f]],right=labels[v[f]],indices=[i,j,k],times=times[[i,j,k]].tolist(),
                        direction='apart' if sign[f]>0 else 'closer',discovery_margin=float(best[f]),
                        hits=int(hit.sum()),units=len(hit),simultaneous_lower=l,
                        confirmed=None if l is None else bool(l>=rate),
                        median_path=np.median(trajectory,axis=0).tolist()))
    return out
