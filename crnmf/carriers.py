"""Which measured columns carry between-anchor variation? Descriptive only."""
import numpy as np

def composition(frames,steps,names=None,top=5):
    if len({z[0].shape[1] for f in frames for z in f})!=1:return None
    n=frames[0][0][0].shape[1]
    if names is not None and (len(names)!=n or len(set(map(str,names)))!=n):
        raise ValueError('feature labels must be unique and aligned')
    # Each frame is centered and Frobenius-normalized. Shares sum to 1.
    p=np.stack([[np.sum(f[t][0]**2,axis=0) for t in steps] for f in frames])
    start,away,end=p.transpose(1,0,2)
    def delta(a,b):
        return float(np.median(np.abs(a-b).sum(1)/2))
    out=dict(displaced_mass_at_excursion=delta(start,away),
             displaced_mass_at_end=delta(start,end))
    if names is not None:
        avg=p.mean(0)
        def rank(v):
            return [dict(name=str(names[i]),mean_share=avg[:,i].tolist(),
                         weight=float(v[i])) for i in np.argsort(-v,kind='stable')[:top] if v[i]>1.e-12]
        out.update(gained=rank(avg[2]-avg[0]),lost=rank(avg[0]-avg[2]),
                   reapproached=rank(np.mean(np.abs(away-start)-np.abs(end-start),axis=0)))
    return out
