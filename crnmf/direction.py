"""Cross-unit signed products separate coordinated level and relative profile.
Observations are complete paired unit x condition x feature response vectors.
No repeat capacity or latent individual correlation is estimated.
"""
import numpy as np
from itertools import combinations
from scipy.stats import t
from .axes import _ids,_finite

def _gram(x):
    n,c,p=x.shape
    m=x.sum(0)
    return (m@m.T-(x@x.transpose(0,2,1)).sum(0))/(p*n*(n-1))

def _parts(x):
    a=_gram(x)
    m=x.mean(-1,keepdims=True)
    b=_gram(m)
    z=_gram(x-m)
    np.testing.assert_allclose(a,b+z,atol=1.e-10,rtol=1.e-7)
    return np.array([a,b,z])

def analyze(delta,unit_ids,conditions,features,alpha=.05):
    """Donor-pair U statistics, componentwise cosine and delete-one sensitivity.
    Approximate jackknife-t intervals (not valid as exact tests in weak signal).
    """
    x=_finite(delta,'delta')
    if x.ndim!=3 or min(x.shape)<2 or len(x)<4 or not 0<alpha<.5:raise ValueError('invalid direction design')
    n,c,p=x.shape
    names=[_ids({'i':l},'i',size) for l,size in zip((unit_ids,conditions,features),x.shape)]
    z=_parts(x)
    loo=np.stack([_parts(np.delete(x,i,axis=0)) for i in range(n)])
    se=np.std(loo,0,ddof=0)*np.sqrt(n-1)
    h=t.isf(alpha/(2*3*c*(c-1)/2),n-1)*se
    result=[]
    for i,j in combinations(range(c),2):
        pair={}
        for v,label in enumerate(('total','mean','profile')):
            g=z[v];a,b=g[i,i],g[j,j];m=float(g[i,j])
            q=loo[:,v,i,j]
            w=float(h[v,i,j])
            pair[label]=dict(cross=m,signed_cosine=float(m/np.sqrt(a*b)) if min(a,b)>0 else None,
                         within=[float(a),float(b)],leave_one=[float(q.min()),float(q.max())],
                         approximate_interval=[m-w,m+w])
        result.append(dict(conditions=[names[1][i],names[1][j]],parts=pair))
    return dict(n=n,features=p,pairs=result,alpha=alpha,
                target='Inner product of population mean contrasts. Distinct independent units only. '
                       'CI approximate within table, non-degenerate case only. No causal or repeat claim.')
