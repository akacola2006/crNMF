"""Frozen models for positive moment ratios. Independent of a particular disease or assay."""
from itertools import combinations
from hashlib import sha256
import numpy as np
from .pooling import envelope, log_ratio, ratio_variance, without_sampling
from .inference import decide
from .programs import as_counts, learn, panel_scores

DEFAULT=dict(k=6,genes=1000,panel_size=32,restarts=4,iters=100,train_cells=1200,
             min_cells=30,min_ref=4,min_eval=4,seed=0,alpha=.05,required_fraction=.70,
             stability=.80,factor=1.10,permutations=4999,bootstrap=2000,base="equal",matched_draws=20)

def settings(options=None):
    s={**DEFAULT,**(options or {})}
    if s.keys()!=DEFAULT.keys():raise ValueError('unknown settings: '+str(s.keys()-DEFAULT.keys()))
    for k,v in DEFAULT.items():
        if isinstance(v,int) and (type(s[k])!=int or s[k]<(0 if k in ('seed','matched_draws') else 1)):
            raise ValueError('invalid integer setting '+k)
        if isinstance(v,float) and (type(s[k]) not in (float,int) or not np.isfinite(s[k])):
            raise ValueError('invalid numeric setting '+k)
    if (s['base'] not in ('equal','sample') or not 0<s['alpha']<1 or s['min_eval']<2 or
        s['min_ref']<2 or not 0<s['required_fraction']<=1 or not 0<=s['stability']<=1 or
        s['factor']<=1 or s['permutations']<99 or s['bootstrap']<100):
        raise ValueError('invalid settings')
    return s

def _strings(x):
    a=np.asarray(x)
    if a.ndim!=1 or a.dtype.kind not in 'iUuS':
        raise ValueError('labels must be 1D string or integer vectors')
    a=a.astype(str)
    if any(v.strip().lower() in ('','nan','none','<na>') for v in set(a)):
        raise ValueError('missing label')
    return a

def _bits(a,n):
    a=np.asarray(a)
    if a.shape!=(n,) or a.dtype.kind not in 'biu' or not np.isin(a,[0,1]).all():
        raise ValueError('case and ref must be boolean or integer 0/1 per row')
    return a.astype(bool)

def schema(data):
    d=_strings(data['donor']);t=_strings(data['kind'])
    if len(d)!=len(t) or not len(d):raise ValueError('inconsistent or empty metadata')
    c=_bits(data['case'],len(d))
    if set(d[c])&set(d[~c]):raise ValueError('a donor cannot belong to two groups')
    if ('X' in data)==('H' in data):raise ValueError('supply exactly one of X (counts) or H (scores)')
    x=data['X'] if 'X' in data else data['H']
    if len(x.shape)!=2 or x.shape[0]!=len(d):raise ValueError('row alignment')
    return d,t,c

def reference(data,seed=0):
    d,_,c=schema(data)
    if 'ref' in data:
        r=_bits(data['ref'],len(d))
    else:
        ids=np.unique(d[~c]);r=np.isin(d,np.random.default_rng(seed).permutation(ids)[:len(ids)//2])
    if np.any(c&r) or set(d[r])&set(d[~r]):raise ValueError('reference must contain only complete control donors')
    if not r.any():raise ValueError('no discovery controls')
    return r

def _hash(ids):
    return {sha256(('crnmf:1.1:'+str(u)).encode()).hexdigest() for u in np.unique(ids)}

def _score(data,model,rows):
    if model['type']=='scores':
        H=np.asarray(data['H'],float)[rows]
        if H.shape[1]!=model['k']:raise ValueError('score columns differ')
        names=_strings(data.get('programs',np.arange(H.shape[1]))).tolist()
        if names!=model['programs']:raise ValueError('program order differs from training')
    else:
        dep=np.asarray(data['depth'])[rows] if 'depth' in data else None
        H=panel_scores(data['X'][rows],_strings(data['features']),model['panels'],dep)
    if not np.isfinite(H).all() or np.any(H<0):raise ValueError('program scores must be nonnegative, finite')
    return H

def _blocks(H,d,t,c,kinds,min_cells):
    for u in np.unique(d):
        g=d==u
        v=bool(c[g][0])
        G=[H[g&(t==q)] for q in kinds]
        n=np.array(list(map(len,G)))
        if n.min()<min_cells:
            yield v,None,n,None
        else:
            yield v,np.stack([x.T@x/len(x) for x in G]),n,G

def _values(m,quad):
    a,b,c,d=np.asarray(quad).T
    return np.stack([m[:,a,c],m[:,b,d],m[:,a,d],m[:,b,c]],axis=-1)

def _candidates(k,q):
    if q is not None:
        if len(q)!=4 or any(type(i)!=int or not 0<=i<k for i in q) or len(set(q))!=4:
            raise ValueError('quad must contain four distinct zero-based indices')
        return np.array([q])
    if k<4 or k>12:raise ValueError('automatic scan requires 4..12 programs; otherwise specify quad')
    pairs=combinations(range(k),2)
    return np.array([x+y for x,y in combinations(pairs,2) if not set(x)&set(y)])

def fit(data,options=None,*,panels=None,quad=None):
    """Train on ref rows only. If absent, split the control donors in half."""
    s=settings(options);d,t,c=schema(data);ref=reference(data,s['seed'])
    if len(set(d[ref]))<s['min_ref']:raise ValueError('insufficient discovery donors')
    if 'H' in data:
        if panels is not None:raise ValueError('do not supply panels together with H')
        k=data['H'].shape[1]
        names=_strings(data.get('programs',np.arange(k))).tolist()
        if len(set(names))!=k or len(names)!=k:raise ValueError('invalid program names')
        read=dict(type='scores',programs=names)
    elif panels is not None:
        read=dict(type='panels',panels=[list(p) for p in panels]);k=len(panels)
    else:
        opts={key:s[key] for key in ('k','genes','panel_size','restarts','iters','train_cells','seed')}
        read=learn(data['X'][ref],d[ref],_strings(data['features']),**opts);k=s['k']
    read['k']=k
    H=_score(data,read,ref)
    kinds=np.unique(t[ref]).tolist()
    if len(kinds)<2:raise ValueError('pooling requires two or more kinds; do not invent strata')
    qs=_candidates(k,quad)
    low=np.full(len(qs),np.inf);hi=-low;valid=np.ones(len(qs),bool)
    n=0
    for _,M,_,_ in _blocks(H,d[ref],t[ref],c[ref],kinds,s['min_cells']):
        if M is None:continue
        n+=1
        Z=_values(M,qs)
        valid&=(Z>0).all(axis=(0,2))
        if valid.any():
            a,b=envelope(Z[:,valid])
            low[valid]=np.minimum(low[valid],a)
            hi[valid]=np.maximum(hi[valid],b)
    if n<s['min_ref']:
        raise ValueError(f'insufficient complete reference donors ({n}); review min_cells or kinds')
    if not valid.any():raise ValueError('no positive common ratio; missing cross moments were not imputed')
    j=int(np.argmin(np.where(valid,hi-low,np.inf)))
    return dict(version='1.2',readout=read,settings=s,kinds=kinds,quad=qs[j].tolist(),
                reference_log=float((low[j]+hi[j])/2),training_radius_log=float((hi[j]-low[j])/2),
                ref_complete=n,ref_total=len(set(d[ref])),search_count=len(qs),usable_count=int(valid.sum()),
                discovery_fingerprints=sorted(_hash(d[ref])))

def evaluate(model,data,*,external=False):
    """By default omit training donors. External evaluation rejects reused identifiers."""
    if model.get('version') not in ('1.1','1.2'):raise ValueError('incompatible model version')
    d,t,c=schema(data);s=settings(model['settings']);read=model['readout'];kinds=model['kinds']
    excluded=set(model['discovery_fingerprints'])
    known={u for u in np.unique(d) if _hash([u])&excluded}
    if known and (external or set(d[c])&known):
        raise ValueError('donor overlap: supply unique study-wide IDs, never relabel repeated individuals')
    rows=~np.isin(d,list(known))
    if not rows.any():raise ValueError('no evaluation donors')
    if set(t[rows])-set(kinds):raise ValueError('unexpected kind in evaluation data')
    H=_score(data,read,rows)
    src=[[],[]];cells=[[],[]]
    counts=[dict(total=0,incomplete=0,nonpositive=0),dict(total=0,incomplete=0,nonpositive=0)]
    for case,M,n,G in _blocks(H,d[rows],t[rows],c[rows],kinds,s['min_cells']):
        cnt=counts[case];cnt['total']+=1
        if M is None:
            cnt['incomplete']+=1;continue
        z=_values(M,[model['quad']])
        if not (z>0).all():
            cnt['nonpositive']+=1;continue
        w=n/n.sum() if s['base']=='sample' else np.full(len(n),1/len(n))
        v=np.array([ratio_variance(g,model['quad']) for g in G])
        raw=z[:,0]
        z,true=without_sampling(raw,v)
        src[case].append((z[:,None],w,raw[:,None],v,true));cells[case].append(G)
    C=model['reference_log'];factor=s['factor'];tol=np.log(factor)
    def profiles(group):
        if not group:return []
        # batch donors by centering the vertex hull explicitly for each individual
        Z=np.concatenate([g[0] for g in group],axis=1)
        raw=np.concatenate([g[2] for g in group],axis=1)
        A=np.stack([g[1] for g in group])
        center=np.einsum('ij,jik->ik',A,Z)
        now=log_ratio(center)
        v=log_ratio(Z)
        dev=np.abs(v-C).max(0)
        rawdev=np.abs(log_ratio(raw)-C).max(0)
        lo,hi=envelope(Z)
        worst=np.maximum(hi-C,C-lo)
        def R(target,Z=Z,center=center):
            lo,hi=envelope(Z)
            l=np.zeros(len(group));h=np.ones(len(group))
            l[np.maximum(hi-target,target-lo)<=tol+1.e-12]=1.
            for _ in range(22):
                m=(l+h)/2
                r=m[None,:,None]
                il,ih=envelope((1-r)*center[None]+r*Z)
                ok=np.maximum(ih-target,target-il)<=tol+1.e-12
                l,h=np.where(ok,m,l),np.where(ok,h,m)
            return l
        rawcenter=np.einsum('ij,jik->ik',A,raw)
        own=R(now);fixed=R(C);rawown=R(log_ratio(rawcenter),raw,rawcenter);ok=np.abs(now-C)<=tol+1.e-12
        return [dict(maximum_deviation=float(dev[i]),local_radius=float(own[i]),
                     maximum_deviation_uncorrected=float(rawdev[i]),local_radius_uncorrected=float(rawown[i]),
                     sampling_sd=float(np.sqrt(np.nanmean(group[i][3]))),
                     global_drift=float(worst[i]),baseline_log=float(now[i]),
                     reference_radius=float(fixed[i]) if ok[i] else None) for i in range(len(now))]
    groups=[profiles(q) for q in src]
    stable=min(read.get('stability',[1.]))>=s['stability']
    # Fewer cells make a relation look more fragile. For the comparison of groups only, every donor is thinned to the
    # same number of cells per kind. Each thinning is a comparison of its own (donors stay exchangeable under the null);
    # their p values are combined in decide().
    size=np.array([[len(g) for g in G] for q in cells for G in q])
    matched=None
    if s['matched_draws'] and len(size) and (size!=size[0]).any() and all(cells):
        rng=np.random.default_rng([s['seed'],11]);common=size.min(0);B=s['matched_draws'];sides=[]
        for q,full in zip(cells,src):
            draws=[]
            for _ in range(B):
                for G,f in zip(q,full):
                    g=[x[rng.choice(len(x),m,replace=False)] for x,m in zip(G,common)]
                    z=_values(np.stack([x.T@x/len(x) for x in g]),[model['quad']])[:,0]
                    if not (z>0).all():z=f[2][:,0]
                    y,true=without_sampling(z,np.array([ratio_variance(x,model['quad']) for x in g]))
                    draws.append((y[:,None],f[1],z[:,None],np.array([1.]),true))
            pr=profiles(draws);sides.append([pr[i*len(q):(i+1)*len(q)] for i in range(B)])
        matched=list(zip(*sides))
    decision=decide(*groups,s,stable,matched)
    if matched is not None:decision['cells_per_kind_compared']=common.tolist()
    summaries={}
    for label,G,q in zip(['control','case'],groups,counts):
        q.update(usable=len(G))
        summaries[label]=q
        if not G:continue
        for key in G[0]:
            v=[r[key] for r in G if r[key] is not None]
            q[key]=dict(n=len(v),median=float(np.median(v)) if v else None,
                        quartiles=np.quantile(v,[.25,.75]).tolist() if v else None)
        q['all_mixtures_within']=int(sum(r['global_drift']<=tol+1.e-12 for r in G))
        q['baseline_within']=q['reference_radius']['n']
    return dict(version='1.2',analysis='relation_and_pooling',readout=read['type'],k=read['k'],
                min_stability=min(read['stability']) if 'stability' in read else None,quad=model['quad'],
                kinds=kinds,factor=factor,base=s['base'],reference_log=C,training_radius_log=model['training_radius_log'],
                discovery_complete=model['ref_complete'],discovery_total=model['ref_total'],excluded=len(known),
                usable_count=model['usable_count'],search_count=model['search_count'],groups=summaries,
                decision=decision,capacity='requires_separate_input')

def analyze(data,options=None,**kwargs):
    model=fit(data,options,**kwargs)
    return model,evaluate(model,data)
