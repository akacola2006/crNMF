"""Donor-level, one-sided joint permutation max test for two fixed endpoints."""
import math
from itertools import combinations
import numpy as np
from scipy.stats import beta

def lower_rate(hits,n,alpha=.05):
    return float(beta.ppf(alpha,hits,n-hits+1)) if hits else 0.

def compare(ctrl,case,*,seed=0,n_perm=4999,n_boot=2000):
    """High means worse. Exact for small designs, else Monte Carlo with plus one."""
    a,b=np.asarray(ctrl,float),np.asarray(case,float)
    if min(len(a),len(b))<2 or a.ndim!=2 or a.shape[1:]!=b.shape[1:]:
        raise ValueError("two 2D groups of >=2 donors required")
    X=np.vstack([a,b])
    if not np.isfinite(X).all() or n_perm<99 or n_boot<100:
        raise ValueError("need finite values, >=99 permutations and >=100 bootstrap draws")
    rng=np.random.default_rng(seed)
    n=len(X);m=len(b);L=math.comb(n,m)
    delta=b.mean(0)-a.mean(0)
    scale=X.std(0,ddof=1)*np.sqrt(1/len(a)+1/m)
    scale[scale<1.e-12]=1.
    obs=delta/scale
    exact=L<=n_perm+1
    trials=L if exact else n_perm
    combos=iter(combinations(range(n),m))
    cnt=np.zeros(len(obs),int)
    for j in range(0,trials,512):
        k=min(512,trials-j)
        if exact:ix=np.array([next(combos) for _ in range(k)])
        else:ix=np.argpartition(rng.random((k,n)),m-1,axis=1)[:,:m]
        sm=X[ix].sum(1)
        z=(sm/m-(X.sum(0)-sm)/(n-m))/scale
        cnt+=(z.max(axis=1)[:,None]>=obs[None,:]-1.e-10).sum(0)
    p=(cnt+int(not exact))/(trials+int(not exact))
    def means(group):
        return np.concatenate([group[rng.integers(len(group),size=(min(250,n_boot-i),len(group)))].mean(1)
                               for i in range(0,n_boot,250)])
    ci=np.quantile(means(b)-means(a),[.025,.975],axis=0).T
    return dict(exact=exact,permutations=trials,bootstrap=n_boot,
                difference=delta.tolist(),pointwise_ci95=ci.tolist(),p_maxT=p.tolist(),
                exchangeability='Independent donors; labels exchangeable under the joint null. Conditional on the frozen model.')

def decide(ctrl,case,settings,stable=True,matched=None):
    """Endpoint 1: worst groupwise deviation, 2: loss of local mixing radius.
    matched: list of (controls, cases) with every donor thinned to equal cell numbers, one per random thinning. Used for
    the comparison only: twice the median p over the thinnings, which is valid whatever their dependence."""
    limit=np.log(settings['factor'])
    n=len(ctrl);m=len(case)
    hits=int(sum(u['maximum_deviation']<=limit+1e-12 for u in ctrl))
    lower=lower_rate(hits,n,settings['alpha']) if n else None
    reasons=[]
    if not stable:reasons.append('unstable_dictionary')
    if min(n,m)<settings['min_eval']:reasons.append('insufficient_evaluation')
    if n and lower<settings['required_fraction']:reasons.append('control_preservation_unconfirmed')
    out=dict(n_control=n,n_case=m,controls_preserved=hits,one_sided_lower=lower,reasons=reasons,
             endpoints=['maximum_absolute_log_deviation','loss_of_local_replacement_fraction'])
    def mat(G):return np.array([[u['maximum_deviation'],1-u['local_radius']] for u in G])
    if min(n,m)>=settings['min_eval']:
        runs=[compare(mat(a),mat(b),seed=settings['seed']+i,n_perm=settings['permutations'],n_boot=settings['bootstrap'])
              for i,(a,b) in enumerate(matched or [(ctrl,case)])]
        out['comparison']=runs[0]
        if len(runs)>1:
            out['comparison'].update(thinnings=len(runs),p_maxT=np.minimum(1,2*np.median([r['p_maxT'] for r in runs],0)).tolist(),
                **{k:np.mean([r[k] for r in runs],0).tolist() for k in ('difference','pointwise_ci95')})
    if reasons:out['status']='not_confirmed'
    else:
        p=out['comparison']['p_maxT']
        out['status']='both' if max(p)<=settings['alpha'] else ('relation_difference' if p[0]<=settings['alpha'] else ('mixing_difference' if p[1]<=settings['alpha'] else 'no_detection'))
    return out
