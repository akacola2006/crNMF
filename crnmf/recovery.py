"""Return of a geometry and response to a separate challenge, kept distinct.

No fitting to time order. One projection, target and clock per independent unit.
All thresholds describe observed data; no extrapolation from a single path.
"""
from collections import Counter
import numpy as np
from . import __version__
from scipy.stats import beta
from .dual import Blind
from .guards import radii,certify

DEFAULT = dict(impact=1, away=.35, near=.15, fraction=.40, sustain=1,
               impact_cos=.80, fold=1.5, alpha=.05, population=.70,
               measure='projected', primary='relation', min_norm=1.e-10, split_min=.50, splits=13, seed=13)
METRICS=('relation','carrier','coupling','amplitude','output')
def _finite(z,name):
    x=np.asarray(z,float)
    if not np.isfinite(x).all():raise ValueError(name+' contains missing or infinite entries')
    return x

def _options(options,T):
    s={**DEFAULT,**(options or {})}
    if s.keys()!=DEFAULT.keys():raise ValueError('unknown recovery option')
    for k in ('impact','sustain','splits','seed'):
        if type(s[k])!=int:raise ValueError(k+' must be an integer')
    for k in set(DEFAULT)-{'impact','sustain','measure','primary'}:
        if type(s[k]) not in (float,int) or not np.isfinite(s[k]):raise ValueError(k+' must be numeric')
    if not (0<s['alpha']<.5 and 0<s['population']<1 and 0<=s['near']<s['away']
            and 0<s['fraction']<1 and 1<=s['impact']<T-1 and 0<s['sustain']<T-s['impact']
            and 0<=s['impact_cos']<=1 and s['fold']>=1 and s['min_norm']>0
            and -1<=s['split_min']<=1 and s['splits']>=1 and s['seed']>=0):
        raise ValueError('invalid times, thresholds, or matching settings')
    if s['measure'] not in ('projected','gram') or s['primary'] not in METRICS:
        raise ValueError('unknown measure or primary outcome')
    return s

def _center(F,B):
    X=F-F.mean(-1,keepdims=True)
    return X-B@(B.T@X)

def _operators(m,nuis,mode):
    A=np.ones((m,1))
    if nuis is not None:
        if nuis.ndim!=2 or nuis.shape[0]!=m:raise ValueError('nuisance must have rows x directions')
        Z=nuis-nuis.mean(0)
        A=np.column_stack([A,Z/np.maximum(np.linalg.norm(Z,axis=0),1.e-12)])
    u,s,_=np.linalg.svd(A,full_matrices=False)
    B=u[:,s>1.e-9*s[0]]
    if m-B.shape[1]<2:raise ValueError('fewer than two residual row dimensions')
    return B,(Blind(m,exact=B) if mode=='projected' else None)

def _cos(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.sum(a*b)/den,-1.,1.)) if den>1.e-24 else None

def _unit(a,eps):
    size=np.linalg.norm(a)
    return a/size if size>eps else None

def _signed_check(x,y):
    # Same event measured by two independent assays, cross-products only.
    # No clipping for estimates beyond the cosine range.
    norm=(x*y).sum((-1,-2))
    cross=((x*y[0,0]).sum((-1,-2))+(y*x[0,0]).sum((-1,-2)))/2
    ok=(norm>1.e-12)&(norm[0,0]>1.e-12)
    v=np.divide(cross,np.sqrt(np.maximum(0.,norm*norm[0,0])),
                out=np.full_like(norm,np.nan),where=ok)
    return [[float(a) if np.isfinite(a) else None for a in row] for row in v]

def _inner(a,b,metric):
    if metric=='carrier':
        # <A'A, B'B> without ever materializing the feature-by-feature matrix.
        return float(np.sum((a@b.T)**2))
    return float(np.sum(a*b))

def _dist(a,b,metric):
    if a is None or b is None:return None
    if metric=='carrier':
        return float(np.sqrt(max(0.,2-2*min(1.,_inner(a,b,metric)))))
    return float(np.linalg.norm(a-b))

def _angle(a,b,c,d,metric):
    # Compare signed displacements (b-a), (d-c) in the common coordinate system.
    if any(x is None for x in (a,b,c,d)):return None
    if metric!='carrier':return _cos(b-a,d-c)
    den=_dist(a,b,metric)*_dist(c,d,metric)
    dot=_inner(b,d,metric)-_inner(a,d,metric)-_inner(b,c,metric)+_inner(a,c,metric)
    return float(np.clip(dot/den,-1.,1.)) if den>1.e-12 else None

def _describe(tr,target,metric,s,times):
    h=s['impact']
    d=[_dist(x,target,metric) for x in tr]
    local=_dist(tr[h],tr[0],metric)
    ans=dict(distance=d,local_impact=local,residual=None,area=None)
    if any(z is None for z in d):return dict(ans,state='unreadable')
    if d[0]>s['near']:return dict(ans,state='baseline_shift')
    if d[h]<s['away'] or local<s['away']:
        return dict(ans,state='no_departure' if max(d)<s['away'] else 'off_schedule')
    v=np.array(d[h:])/d[h]
    ans.update(residual=float(v[-1]),area=float(np.diff(times[h:])@((v[1:]+v[:-1])/2)/(times[-1]-times[h])))
    if all(x<=min(s['near'],s['fraction']*d[h]) for x in d[-s['sustain']:]):
        state='returned'
    elif d[-1]>=s['away']:state='persistent'
    else:state='uncertain'
    return dict(ans,state=state)

def _check_columns(X,proj,s,blocks):
    # Disjoint panels measure stability, not independent biological replication.
    r=np.random.default_rng(s['seed'])
    labels=np.unique(blocks,return_inverse=True)[1].ravel()
    k=int(labels.max())+1
    scores=[]
    for _ in range(s['splits']):
        halves=[]
        active=r.permutation(k)[labels]<k//2
        for which in [active,~active]:
            if which.sum()<2:return [[None]*X.shape[1] for _ in X]
            A=X[...,which]; A=A-A.mean(-1,keepdims=True)
            K=A@A.swapaxes(-2,-1)
            if proj is not None:K=proj.matrix(K)
            halves.append(K)
        a,b=halves
        denom=np.linalg.norm(a,axis=(-2,-1))*np.linalg.norm(b,axis=(-2,-1))
        scores.append(np.divide((a*b).sum((-2,-1)),denom,out=np.full_like(denom,np.nan),where=denom>1.e-24))
    return [[float(np.clip(v,-1,1)) if np.isfinite(v) else None for v in line] for line in np.quantile(scores,.20,axis=0)]

def _course(paths,key,s,times,protocol,reliability=None):
    first=paths[0]
    ref=first[0]
    h=s['impact']
    summaries=[_describe(x,ref,key,s,times) for x in paths]
    if reliability is not None:
        for r,split in zip(summaries,reliability):
            r['split']=split
            if any(v is None or v<s['split_min'] for v in split):
                r.update(state='unreadable')
    for j,tr in enumerate(paths[1:],1):
        a=summaries[0]['local_impact']; b=summaries[j]['local_impact']
        cosine=_angle(first[0],first[h],tr[0],tr[h],key)
        ratio=None if a is None or b is None or a<=s['min_norm'] else b/a
        ok=bool(cosine is not None and cosine>=s['impact_cos'] and ratio is not None and 1/s['fold']<=ratio<=s['fold'])
        summaries[j].update(impact_cos=cosine,impact_ratio=ratio,comparable_impact=ok)
    x0=summaries[0]['state']
    if protocol!='matched_rechallenge': status='not_identifiable'
    elif x0!='returned':status='no_index_return'
    else:
        flags=[]
        for r in summaries[1:]:
            if r['state']=='baseline_shift':flags.append('baseline_shift')
            elif not r['comparable_impact'] or r['state'] in ('no_departure','off_schedule'):flags.append('unmatched')
            else:flags.append(r['state'])
        if 'persistent' in flags:status='repeat_failed'
        elif all(v=='returned' for v in flags):status='repeat_retained'
        else:status='inconclusive'
    return dict(index=x0,repeat=status,episodes=summaries,
                area_changes=[None if r['area'] is None or summaries[0]['area'] is None else
                              r['area']-summaries[0]['area'] for r in summaries[1:]])

def _aggregate(results,key,s,protocol,independent):
    vals=[r['tracks'][key] for r in results]
    n=len(vals)
    first=Counter(v['index'] for v in vals)
    rep=Counter(v['repeat'] for v in vals)
    a,b=rep['repeat_retained'],rep['repeat_failed']
    m=first['returned']
    # Unknown rechallenge outcome contributes 0 to the lower, 1 to the upper bound.
    # Simultaneous Clopper-Pearson one-sided bounds on the two observable probabilities.
    out=dict(index=dict(first),repeat=dict(rep),n=n,eligible=m,rate_bounds=None,interval=None,
             observed_rate_status='not_identifiable')
    if protocol!='matched_rechallenge' or not m:return out
    out['rate_bounds']=[a/m,1-b/m]
    if not independent or m<2:return out
    lower=lambda hits:float(beta.ppf(s['alpha']/2,hits,m-hits+1)) if hits else 0.
    lo,hi=lower(a),1-lower(b)
    out.update(interval=[lo,hi],observed_rate_status='supported' if lo>s['population'] else
               'below_target' if hi<s['population'] else 'inconclusive')
    return out

def _levels(data,name,E):
    x=np.asarray(data.get(name,[]))
    if x.shape!=(E,) or x.dtype.kind not in 'USiu' or any(not str(v).strip() for v in x):
        raise ValueError(name+' needs a label per episode')
    return [str(v) for v in x]

def analyze(data,options=None):
    """NPZ or dict. See docs/recovery_ja.md for the data contract."""
    F=_finite(data['frames'],'frames')
    if F.ndim==3:F=F[None,None]
    elif F.ndim==4:F=F[:,None]
    if F.ndim!=5:raise ValueError('expected [unit,episode,time,row,feature] or one episode')
    n,E,T,m,p=F.shape
    t=_finite(data['times'],'times')
    if min(n,E)<1 or min(T,m,p)<3 or t.shape!=(T,) or np.any(np.diff(t)<=0):
        raise ValueError('need >=3 times, rows and features; time strictly increasing')
    s=_options(options,T)
    if 'unit_ids' in data and len(set(_levels(data,'unit_ids',n)))!=n:
        raise ValueError('duplicate independent unit')
    for k,b in [('row_ids',m),('feature_ids',p)]:
        if k in data and len(set(_levels(data,k,b)))!=b:raise ValueError('duplicate '+k)
    for k in ('independent_units','released','aligned'):
        if k in data and (np.asarray(data[k]).shape!=() or np.asarray(data[k]).dtype.kind!='b'):
            raise ValueError(k+' must be a boolean')
    independent=bool(data.get('independent_units',False))
    if independent and 'unit_ids' not in data:raise ValueError('independent units need unique IDs')
    aligned=bool(data.get('aligned',False))
    if aligned and (not options or 'primary' not in options):
        s['primary']='coupling'
    blocks=np.asarray(data.get('blocks',data.get('feature_ids',np.arange(p))))
    if blocks.shape!=(p,) or blocks.dtype.kind not in 'USiu':raise ValueError('one block per column')
    if aligned and ('feature_ids' not in data or 'row_ids' not in data):
        raise ValueError('signed analysis requires row_ids and feature_ids in common order')
    protocol='observed_only'
    if E>1:
        protocol='unverified_repeats'
        if bool(data.get('released',False)):
            ids=_levels(data,'episode_ids',E)
            loads=_levels(data,'load',E)
            if len(set(ids))!=E:raise ValueError('repeated episode ID')
            if any(np.array_equal(F[u,i],F[u,j]) for i in range(E) for j in range(i) for u in range(n)):
                raise ValueError('identical repeated frames cannot verify an independent challenge')
            if len(set(loads))==1 and 'sham' in data and 'row_ids' in data:
                protocol='matched_rechallenge'
    if 'technical_offset' in data:
        offset=_finite(data['technical_offset'],'technical_offset')
        if offset.shape!=np.asarray(data['frames']).shape:raise ValueError('technical_offset shape')
        F=F-offset.reshape(F.shape)
    eps=None
    if 'matrix_error' in data:
        err=_finite(data['matrix_error'],'matrix_error')
        if err.shape not in [(),(n,E,T)] or np.min(err)<0:raise ValueError('bad matrix error envelope')
        eps=np.broadcast_to(err,(n,E,T))
    if 'sham' in data:
        S=_finite(data['sham'],'sham')
        if S.shape!=np.asarray(data['frames']).shape:raise ValueError('one matched sham per frame required')
        S=S.reshape(F.shape)
        F=F-(S-S[:,:,:1])
    if 'qc' in data:raise ValueError('use fixed nuisance [rows,directions] shared across episodes and times')
    Z=_finite(data['nuisance'],'nuisance') if 'nuisance' in data else None
    if Z is not None and (Z.ndim not in (2,3) or Z.ndim==3 and len(Z)!=n):raise ValueError('bad nuisance shape')
    Y=None
    if 'output' in data:
        Y=_finite(data['output'],'output')
        if Y.ndim!=4 or Y.shape[:3]!=(n,E,T) or not Y.shape[3]:raise ValueError('output needs [unit,episode,time,readout]')
        if 'sham' in data:
            C=_finite(data['output_sham'],'output_sham')
            if C.shape!=Y.shape:raise ValueError('mismatched output sham')
            Y=Y-(C-C[:,:,:1])
    oeps=None
    if 'output_error' in data:
        e=_finite(data['output_error'],'output_error')
        if Y is None or e.shape not in [(),(n,E,T)] or np.min(e)<0:raise ValueError('bad output error envelope')
        oeps=np.broadcast_to(e,(n,E,T))
    rows=[]
    for j in range(n):
        B,proj=_operators(m,None if Z is None else Z if Z.ndim==2 else Z[j],s['measure'])
        X=_center(F[j],B)
        tracks={'relation':[],'amplitude':[]}
        if aligned:tracks.update(carrier=[],coupling=[])
        if Y is not None:tracks['output']=list(Y[j])
        if s['primary'] not in tracks:raise ValueError('requested readout is not available')
        norm=np.linalg.norm(X[0,0])
        for trial in X:
            path={k:[] for k in tracks if k!='output'}
            for A in trial:
                K=A@A.T
                a=np.linalg.norm(A)
                L=_unit(A,s['min_norm'])
                K0=None if L is None else K/(a*a)
                if K0 is not None and proj is not None:K0=proj.matrix(K0)
                path['relation'].append(None if K0 is None else _unit(K0,s['min_norm']))
                path['amplitude'].append(None if norm<=s['min_norm'] else np.array([a/norm]))
                if aligned:
                    path['carrier'].append(None if L is None else A/np.sqrt(np.linalg.norm(K)))
                    path['coupling'].append(L)
            for k in path:tracks[k].append(path[k])
        reliability=_check_columns(X,proj,s,blocks)
        curves={k:_course(v,k,s,t,protocol,reliability if k=='relation' else None) for k,v in tracks.items()}
        rad=radii(X,proj,eps[j]) if eps is not None else None
        key=s['primary']
        selected=rad
        if key=='output':
            selected=oeps[j] if oeps is not None else None
        elif eps is not None and key!='relation':
            a=np.linalg.norm(X,axis=(-2,-1))
            if key=='carrier':selected=radii(X,None,eps[j])
            if key=='coupling':
                v=np.divide(eps[j],a,out=np.full_like(a,2.),where=a>0)
                selected=np.where(v>=1,2.,2*np.sin(.5*np.arcsin(np.minimum(v,1.))))
            if key=='amplitude':
                e0=eps[j,0,0]
                selected=(eps[j]+a*e0/norm)/(norm-e0) if norm>e0 else np.full_like(a,2.)
        rows.append(dict(unit=j+1,residual_rank=m-B.shape[1],tracks=curves,_radius=rad,_selected=selected))
    validation='single_measurement'
    if 'confirmation' in data:
        if 'sham' not in data or 'confirmation_sham' not in data:
            raise ValueError('confirmation requires its own matched sham, and a primary sham')
        flag=np.asarray(data.get('independent_assay',False))
        if flag.shape!=() or flag.dtype.kind!='b' or not bool(flag):
            raise ValueError('declare independent_assay for a distinct measurement of the same events')
        alt={k:v for k,v in data.items() if not k.startswith('confirmation')}
        alt['frames']=_finite(data['confirmation'],'confirmation')
        alt['sham']=data['confirmation_sham']
        if alt['frames'].shape!=np.asarray(data['frames']).shape or any(
                np.array_equal(alt['frames'].reshape(F.shape)[u],np.asarray(data['frames']).reshape(F.shape)[u]) for u in range(n)):
            raise ValueError('confirmation must be a separate aligned measurement')
        if 'output' in data:
            alt['output']=data['confirmation_output']
            alt['output_sham']=data['confirmation_output_sham']
        if 'technical_offset' in data:alt['technical_offset']=data['confirmation_technical_offset']
        alt.pop('matrix_error',None)
        alt.pop('output_error',None)
        other=analyze(alt,s)
        validation='independent_assay_declared'
        if aligned:
            Y2=alt['frames'].reshape(F.shape)
            ctrl=_finite(alt['sham'],'confirmation_sham').reshape(F.shape)
            Y2=Y2-(ctrl-ctrl[:,:,:1])
            if 'technical_offset' in alt:
                Y2=Y2-np.asarray(alt['technical_offset']).reshape(F.shape)
        for j,(a,b) in enumerate(zip(rows,other['detail'])):
            if aligned:
                B,_=_operators(m,None if Z is None else Z if Z.ndim==2 else Z[j],s['measure'])
                a['signed_cross_cosine']=_signed_check(_center(F[j],B),_center(Y2[j],B))
            for key,curve in a['tracks'].items():
                second=b['tracks'][key]
                curve['first_assay_repeat']=curve['repeat']
                curve['confirmation']=second
                # Keep the original index-return denominator even if the second assay disagrees.
                if curve['repeat'] in ('repeat_retained','repeat_failed') and curve['repeat']!=second['repeat']:
                    curve['repeat']='inconclusive'
    for a in rows:
        a['relation_certificate']=certify(a['tracks']['relation'],s,protocol,a.pop('_radius'))
        radius=a.pop('_selected')
        a['primary_certificate']=a['relation_certificate'] if s['primary']=='relation' else certify(a['tracks'][s['primary']],s,protocol,radius)
        a['signed_disagreement']=bool(aligned and a['tracks']['coupling']['repeat']!=a['tracks']['relation']['repeat'])
    certified=Counter(r['primary_certificate']['decision'] for r in rows)
    bounded=(oeps if s['primary']=='output' else eps) is not None
    agg={k:_aggregate(rows,k,s,protocol,independent) for k in rows[0]['tracks']}
    # Conservatively include every unit whose eligibility is in doubt.
    ci=None
    a,b=certified['retained_on_tested_loads'],certified['failed_on_tested_load']
    status='not_identifiable'
    if protocol=='matched_rechallenge' and bounded and independent and n>=2:
        low=lambda k:float(beta.ppf(s['alpha']/2,k,n-k+1)) if k else 0.
        ci=[low(a),1-low(b)]
        status='above_target' if ci[0]>s['population'] else 'below_target' if ci[1]<s['population'] else 'inconclusive'
    return dict(analysis='recovery',version=__version__,settings=s,primary=s['primary'],protocol=protocol,
                certificate=dict(counts=dict(certified),error_bound_declared=bounded,metric=s['primary'],signed_disagreements=sum(v['signed_disagreement'] for v in rows),
                                 conservative_interval=ci,population_status=status,
                                 technical_offset='technical_offset' in data,
                                 scope=s['primary']+' only, conditional on fixed projection, design and error envelope'),
                shape=list(F.shape),times=t.tolist(),aligned=aligned,independent_units=independent,
                sham_corrected='sham' in data,summary=agg,detail=rows,validation=validation,
                scope='Observed distances at a fixed horizon. Repeat success concerns specified challenges only. '
                      'No causal, all-direction or endogenous repair claim. Rows are aligned by contract.')
