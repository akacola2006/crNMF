"""Robust rechallenge calls conditional on independently justified error bounds."""
import numpy as np

def radii(X,proj,eps):
    """Map Frobenius error balls on fixed-projection frames to chord radii."""
    G=X@X.swapaxes(-1,-2)
    op=np.sqrt(np.maximum(0.,np.linalg.eigvalsh(G)[...,-1]))
    raw=G if proj is None else proj.matrix(G)
    den=np.linalg.norm(raw,axis=(-1,-2))
    a=2*eps*op+eps**2
    x=np.divide(a,den,out=np.full_like(den,2.),where=den>0)
    return np.where(x>=1.,2.,2*np.sin(.5*np.arcsin(np.minimum(x,1.))))

def _judge(curve,s,r):
    h=s['impact']
    screens=curve['episodes']
    raw=curve['repeat']
    if raw not in ('repeat_failed','repeat_retained'):return 'undetermined'
    def ok(i,passed):
        ep=screens[i];d=ep['distance']
        j=r[i];b=r[0,0];l=ep['local_impact']
        if max(j)>=2 or d[0] is None:return False
        peak=d[h]-j[h]-b
        if (i>0 and d[0]+j[0]+b>s['near']) or min(peak,l-j[0]-j[h])<s['away']:return False
        if i:
            mag=screens[0]['local_impact']
            a,beta=j[h]+j[0],r[0,h]+r[0,0]
            if a>=l or beta>=mag:return False
            if (l+a)>s['fold']*(mag-beta) or (mag+beta)>s['fold']*(l-a):return False
            angle=np.arccos(np.clip(ep['impact_cos'],-1.,1.))+np.arcsin(a/l)+np.arcsin(beta/mag)
            if angle>np.arccos(s['impact_cos']):return False
        if passed:
            return all(d[k]+j[k]+b<=min(s['near'],s['fraction']*peak)
                       for k in range(len(d)-s['sustain'],len(d)))
        return d[-1]-j[-1]-b>=s['away']
    if not ok(0,True):return 'undetermined'
    if raw=='repeat_retained' and all(ok(i,True) for i in range(1,len(screens))):return 'retained_on_tested_loads'
    if raw=='repeat_failed' and any(v['state']=='persistent' and v['comparable_impact'] and ok(i,False)
                                  for i,v in enumerate(screens) if i):return 'failed_on_tested_load'
    return 'undetermined'

def certify(curve,s,protocol,radius):
    if protocol!='matched_rechallenge':return dict(decision='not_identifiable',tolerance=None)
    if curve['repeat'] not in ('repeat_retained','repeat_failed'):return dict(decision='undetermined',tolerance=None)
    dims=(len(curve['episodes']),len(curve['episodes'][0]['distance']))
    lo,hi=0.,2.
    for _ in range(28):
        mid=(lo+hi)/2
        if _judge(curve,s,np.full(dims,mid))=='undetermined':hi=mid
        else:lo=mid
    out=dict(tolerance=lo,decision='unbounded_measurement_error')
    if radius is not None:
        out.update(decision=_judge(curve,s,radius),radii=radius.tolist())
    return out
