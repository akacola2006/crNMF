"""Source-only fitting, frozen readout, held-out inference and crossed readers."""
from itertools import combinations
import numpy as np
from scipy import stats
from . import find as f, __version__, group21
from .support21 import compare

def index(d):return np.unique(np.concatenate([f._s(v) for v in d['samples'].values()]))

def validate(d):
    G=list(d['tables'])
    if len(G)<2 or any(not isinstance(g,str) for g in G):raise ValueError('two named groups required')
    for g in G:
        C=np.asarray(d['tables'][g])
        ids=f._s(d['samples'][g]); h=f._s(d['features'][g])
        if ids.ndim!=1 or h.ndim!=1 or C.shape!=(len(ids),len(h)) or not len(ids):
            raise ValueError('wrong table shape')
        if len(set(h))!=len(h) or len(set(ids))!=len(ids) or '' in ids or '' in h:
            raise ValueError('unique nonempty IDs required')
        if not np.isfinite(C).all() or C.min()<0 or C.sum(1).min()<=0:raise ValueError('invalid counts')
        z=(d.get('covariates') or {}).get(g)
        if z is not None and (len(z)!=len(ids) or not np.isfinite(z).all()):raise ValueError('invalid covariates')
    if d.get('case') is not None and any(d['case'].get(s) not in (0,1) for s in index(d)):raise ValueError('invalid case')
    return G

def subset(d,keep):
    keep=set(map(str,keep))
    out={k:{} for k in ('samples','tables','features','covariates')}
    for g,a in d['samples'].items():
        j=np.isin(f._s(a),list(keep))
        if not j.any():continue
        for key in ('tables','samples'):out[key][g]=np.asarray(d[key][g])[j]
        out['features'][g]=d['features'][g]
        if g in (d.get('covariates') or {}):out['covariates'][g]=np.asarray(d['covariates'][g])[j]
    for k in ('case','blocks'):
        if d.get(k) is not None:out[k]={s:d[k][s] for s in keep}
    return out

def _score(C,loc,prog,scale):
    a=[];n=[]
    for side in prog:
        take=[(loc[name],weight,scale[name]) for name,weight in side if name in loc and name in scale]
        if not take:return None,0
        j,v,m=map(np.array,zip(*take))
        a.append(np.log(C[:,j]@(v/m)+.5*v.max()));n.append(len(take))
    return a[0]-a[1],min(n)

def _loc(d,g):return dict(zip(f._s(d['features'][g]),range(len(d['features'][g]))))

def fit(source,*,relations=8,carriers=100,panels=4,seed=0,min_count=10.,min_share=.75):
    """Train using the source only. Disjoint ranked blocks within each signed axis."""
    G=validate(source)
    if not all(isinstance(x,int) and x>=1 for x in (panels,relations,carriers)) or not 0<min_share<=1 or min_count<0:
        raise ValueError('invalid discovery options')
    cov=f._with_class(G,source['samples'],source.get('covariates'),source.get('case'))
    d=f.Data(source['tables'],source['samples'],source['features'],cov,dict(f.DEFAULT,min_count=min_count,min_share=min_share))
    X=d.scaled(np.ones(len(d.samples),bool))
    if not all(np.isfinite(x).all() and np.linalg.norm(x)>1.e-9 for x in X):raise ValueError('no variable data')
    if relations>=sum(map(len,d.ids)):raise ValueError('too many axes')
    W=f.search(X,d.ids,relations,seed)
    weight=f._norms(W)
    axes=[];active=set()
    for k in range(relations):
        r=dict(id=k+1,weight=weight[:,k].tolist(),groups={g:[] for g in G})
        for b in range(panels):
            P=f.programmes([w[:,k] for w in W],d.ids,len(d.features),carriers,b*carriers)
            for i,(g,p) in enumerate(zip(G,P)):
                sides=[f._top(v,d.features[d.ids[i]]) for v in p]
                active.update(str(x[0]) for side in sides for x in side)
                if min(map(len,sides))<carriers:
                    r['groups'][g].append(None);continue
                y=f.read(d.c[i],d.mean[i],*p)
                r['groups'][g].append(dict(sides=sides,center=float(y.mean()),sd=float(y.std())) if y.std()>1e-10 else None)
        axes.append(r)
    scales={}
    for g in G:
        C=source['tables'][g]
        mu=(C/C.sum(1,keepdims=True)).mean(0)
        scales[g]={str(v):float(x) for v,x in zip(f._s(source['features'][g]),mu) if x>0 and v in active}
    return dict(analysis='frozen21',version=__version__,groups=G,axes=axes,scale=scales,
                n_source=len(d.samples),carriers=carriers,panels=panels,seed=seed,min_count=min_count,min_share=min_share)

def project(model,target,axis=1,*,coverage=.9):
    """Private source-standardized log contrasts. No values from other target rows."""
    validate(target)
    if not 0<coverage<=1 or not 1<=axis<=len(model['axes']):raise ValueError('coverage/axis')
    ids=index(target);G=model['groups'];r=model['axes'][axis-1]
    A=np.full((len(ids),len(G),model['panels']),np.nan)
    count=np.zeros(A.shape[1:],int)
    for i,g in enumerate(G):
        if g not in target['tables']:continue
        j=np.searchsorted(ids,f._s(target['samples'][g]));loc=_loc(target,g)
        for b,p in enumerate(r['groups'][g]):
            if p is None:continue
            y,n=_score(target['tables'][g],loc,p['sides'],model['scale'][g])
            count[i,b]=n
            if y is not None and n>=coverage*model['carriers']:A[j,i,b]=(y-p['center'])/p['sd']
    return ids,A,count

def _design(d,ids,G,diagnosis=True):
    n=len(ids);out=[]
    for g in G:
        M=np.ones((n,1))
        if g in (d.get('covariates') or {}):
            J=np.searchsorted(ids,f._s(d['samples'][g]))
            c=np.asarray(d['covariates'][g],float).reshape(len(J),-1)
            t=np.full((n,c.shape[1]),np.nan);t[J]=c
            M=np.c_[M,t]
        if diagnosis and d.get('case') is not None:M=np.c_[M,[float(d['case'][s]) for s in ids]]
        out.append(M)
    return out

def _res(x,z):
    ok=np.isfinite(x)&np.isfinite(z).all(1)
    u=np.full(len(x),np.nan)
    if ok.sum()<4 or ok.sum()-np.linalg.matrix_rank(z[ok])<3:return u
    v=f._out(z[ok],x[ok])
    if v.std()>1e-10:u[ok]=v/v.std()
    return u

def _rest(S,w,omit):
    w=np.array(w,float);w[list(omit)]=0
    den=np.sqrt(np.isfinite(S)@(w*w))
    return np.divide(np.nan_to_num(S)@w,den,out=np.full(len(S),np.nan),where=den>0)

def _r(x,y):
    t=np.isfinite(x)&np.isfinite(y)
    if t.sum()<5 or min(np.std(x[t]),np.std(y[t]))<1e-10:return None
    return float(np.corrcoef(x[t],y[t])[0,1])

def _mean(v):
    z=[x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(z)) if z else None

def _blocks(d,ids):
    if d.get('blocks') is None:return None
    return np.array([d['blocks'][s] for s in ids])

def _comp(z):
    from scipy.sparse.csgraph import connected_components
    if z is None:return None
    if z.ndim==1:return np.unique(z,return_inverse=True)[1]
    if z.ndim!=2 or not np.isfinite(z).all() or np.any(z<0) or np.any(z.sum(1)<=0):
        raise ValueError('invalid block membership')
    a=(z>0).astype(float)
    return connected_components(a@a.T>0,directed=False)[1]

def _panel(x,y,z,family,alpha,min_n):
    ok=np.isfinite(x)&np.isfinite(y)&np.isfinite(z).all(1)
    n=int(ok.sum());df=n-int(np.linalg.matrix_rank(z[ok]))-1 if n else -1
    out=dict(n=n,df=df,r=None,lower=None,p=None)
    if df<3:return out
    a,b=f._out(z[ok],np.column_stack([x[ok],y[ok]])).T
    r=_r(a,b);out['r']=r
    if r is not None and n>=min_n and df>=8:
        out['lower']=float(np.tanh(np.arctanh(np.clip(r,-.99999999,.99999999))-stats.norm.isf(alpha/family)/np.sqrt(df-1)))
        out['p']=float(stats.t.sf(r*np.sqrt(df/max(1-r*r,1e-14)),df))
    return out

def _boot(A,case,blocks,B,rng):
    if not B:return None
    n=A.shape[1]
    if blocks is not None:
        c=np.unique(blocks)
        if len(c)<6:return None
        chunks=[np.flatnonzero(blocks==b) for b in c]
        draw=(np.concatenate([chunks[j] for j in row]) for row in rng.integers(0,len(c),(B,len(c))))
    else:
        key=np.zeros(n) if case is None else case
        strata=[np.flatnonzero(key==v) for v in np.unique(key)]
        draw=np.column_stack([rng.choice(ix,(B,len(ix))) for ix in strata])
    def calc(t):
        if np.min(np.isfinite(t[:,:,0]).sum(1))<4:return [np.nan]*3
        t=t-np.nanmean(t,axis=1,keepdims=True)
        norm=np.sqrt(np.nansum(t*t,axis=1))
        v=norm[:,:1]*norm[:,1:]
        if v.min()<=1e-10:return [np.nan]*3
        score=np.nansum(t[:,:,:1]*t[:,:,1:],axis=1)/v
        a,b=score[:,:2].mean(),score[:,2:].mean()
        return [a,b,a-b]
    vals=np.array([calc(A[:,ix]) for ix in draw])
    good=np.isfinite(vals).all(1)
    if good.sum()<.9*B:return None
    return np.quantile(vals[good],[.025,.975],axis=0).tolist()

def crossed(model,d,axis,S,M,ids,*,min_n=20,common=.50,B=1000,seed=0,support=False):
    """Cross-read two groups against another view leaving BOTH out."""
    G=model['groups'];r=model['axes'][axis-1];w=np.array(r['weight'])
    if len(G)<3:return dict(pairs=[],eligible=0,reason='requires_third_view')
    loc={g:_loc(d,g) for g in G if g in d['tables']}
    rows=[];mat=[]
    for i,j in combinations(range(len(G)),2):
        g,h=G[i],G[j]
        row=dict(pair=[g,h],status='hold',reason='insufficient_coverage');rows.append(row)
        if g not in loc or h not in loc:continue
        p,q=[r['groups'][k][0] for k in (g,h)]
        if p is None or q is None:continue
        available=set(loc[g])&set(loc[h])&set(model['scale'][g])&set(model['scale'][h])
        A=[_rest(S,w,[i,j])];coverage=[]
        for k,prog in [(i,p),(j,q),(i,q),(j,p)]:
            group=G[k];names={x:loc[group][x] for x in available}
            v,n=_score(d['tables'][group],names,prog['sides'],model['scale'][group])
            coverage.append(n)
            u=np.full(len(ids),np.nan)
            if v is not None:u[np.searchsorted(ids,f._s(d['samples'][group]))]=v
            A.append(_res(u,M[k]))
        row['min_side']=min(coverage)
        T=np.column_stack(A)
        ok=np.isfinite(T).all(1);row['n']=int(ok.sum())
        if min(coverage)<common*model['carriers']:continue
        if ok.sum()<max(6,min_n) or min(T[ok].std(0))<1e-9:
            row['reason']='insufficient_pairs';continue
        T[~ok]=np.nan;mat.append(T)
        a=np.corrcoef(T[ok].T)[0,1:]
        row.update(status='descriptive',reason=None,own=a[:2].tolist(),swapped=a[2:].tolist(),gap=float(a[:2].mean()-a[2:].mean()))
        if support:
            args=[]
            for k in [i,j]:
                name=G[k]
                C=d['tables'][name]
                take=np.flatnonzero((C>=10).mean(0)>=.75)
                at=np.searchsorted(ids,f._s(d['samples'][name]))
                sub=C[:,take];X=np.log((sub+.5)/C.sum(1,keepdims=True))
                X=f._out(M[k][at],X)
                X=X/np.maximum(X.std(0),1e-10)
                L=np.zeros((len(ids),len(take)))
                L[at]=X
                args.append((L[ok],f._s(d['features'][name])[take]))
            if min(len(a[1]) for a in args)>=1:
                row['support']=compare(args[0][0],args[1][0],args[0][1],args[1][1],T[ok,0],seed=seed)
    out=dict(pairs=rows,eligible=len(mat))
    if mat:
        ok=[j for j in rows if j['status']=='descriptive']
        own=_mean([_mean(v['own']) for v in ok]);swap=_mean([_mean(v['swapped']) for v in ok])
        blocks=_comp(_blocks(d,ids))
        case=np.array([d['case'][s] for s in ids]) if d.get('case') is not None else None
        out.update(own=own,swapped=swap,gap=own-swap,positive=sum(x['gap']>0 for x in ok),
                   interval=_boot(np.stack(mat),case,blocks,B,np.random.default_rng(seed)),
                   resampling='connected_components' if blocks is not None else 'donors')
    return out

def _compact(D,ids,G):
    X=_design(D,ids,G,False)
    if len(set(t.shape[1] for t in X))==1:
        return np.nanmean(np.stack(X),axis=0)[:,1:]
    return np.column_stack([np.where(np.isfinite(t[:,1:]),t[:,1:],np.nanmean(t[:,1:],0)) for t in X])

def evaluate(model,target,*,axes=None,detail=(),support=False,coverage=.90,common=.5,B=1000,
             seed=0,alpha=.05,min_n=20,threshold=.30,paired=False):
    """Aggregate only. Inference for externally fixed, disjoint subjects.
    The lower limit is an approximate, simultaneous donor-iid sensitivity analysis.
    Never translate it into biological capacity. Blocks and repeat subjects gate inference.
    """
    if not 0<alpha<1 or not 0<=threshold<1 or not 0<common<=1 or min_n<8 or B<0:raise ValueError('invalid thresholds')
    G=model['groups']; K=len(model['axes']); L=model['panels']; family=K*len(G)*L
    if axes is None:axes=range(1,K+1)
    ids=index(target);Z=_design(target,ids,G)
    blocks=_blocks(target,ids);c=_comp(blocks)
    if not set(target['tables']).intersection(G):raise ValueError('no matching group')
    case=np.array([target['case'][s] for s in ids],float) if target.get('case') is not None else None
    nuisance=_compact(target,ids,G)
    inference=not paired and c is None
    results=[]
    for k in axes:
        _,A,count=project(model,target,k,coverage=coverage)
        w=np.array(model['axes'][k-1]['weight'])
        S=np.column_stack([_res(A[:,i,0],z) for i,z in enumerate(Z)])
        base=A[:,:,0]
        complete=np.isfinite(base).all(1)
        row=dict(id=k,complete_n=int(complete.sum()),groups=[])
        for i,g in enumerate(G):
            # Fixed set of other groups for simultaneous limits; target data determine
            # neither the panel ranking nor the weights in this particular contrast.
            keep=np.arange(len(G))!=i
            y=base[:,keep]@w[keep]
            y[~complete]=np.nan
            v=[]
            for b in range(L):
                h=_panel(A[:,i,b],y,np.c_[Z[i],nuisance],family,alpha,min_n)
                h['side_min']=int(count[i,b])
                h['screen']=h['lower'] is not None and h['lower']>threshold
                v.append(h)
            er=_rest(S,w,[i])
            ok=np.isfinite(er)&np.isfinite(S[:,i])
            obs=[_r(_res(A[:,i,b],Z[i]),er) for b in range(L)]
            row['groups'].append(dict(name=g,n=int(ok.sum()),r=obs[0],series=obs,
                                      panels=v,screen_count=sum(t['screen'] for t in v),
                                      qualified_count=(sum(t['screen'] for t in v) if inference and any(t['lower'] is not None for t in v) else None)))
        row['mean_r']=_mean(x['r'] for x in row['groups'])
        row['readable']=sum(x['r'] is not None for x in row['groups'])
        row['panel_means']=[_mean(x['series'][b] for x in row['groups']) for b in range(L)]
        row['primary_groups']=sum(x['panels'][0]['screen'] for x in row['groups'])
        row['relation_status']=('descriptive' if not inference else
              ('supported' if row['primary_groups']>=2 else 'unresolved'))
        if case is not None:
            denom=np.isfinite(base)@w
            level=np.divide(np.nan_to_num(base)@w,denom,out=np.full(len(ids),np.nan),where=denom>0)
            if np.isfinite(level).sum()>=min_n and not paired:
                row['level']=group21.estimate(level,case,np.c_[nuisance,np.isfinite(base).sum(1)],blocks)
            else:row['level']=dict(status='hold',reasons=['repeated_subjects' if paired else 'small_sample'],p=None)
        if k in detail:
            from .parallel21 import together
            # Largest prefix for which ALL groups had a full training panel.
            ranks=next((b for b in range(L) if any(model['axes'][k-1]['groups'][g][b] is None for g in G)),L)
            if ranks:
                row['parallel']=together(A[:,:,:ranks],Z,w,case,c,seed=seed,B=B,min_n=min_n)
                row['parallel']['complete_training_ranks']=ranks
            else:
                row['parallel']=dict(means=[],complete_training_ranks=0,reason='no_complete_source_panel')
            row['exchange']=crossed(model,target,k,S,Z,ids,min_n=min_n,common=common,B=B,seed=seed,support=support)
        results.append(row)
    if not results or len({v['id'] for v in results})!=len(results):raise ValueError('specify unique axes')
    if case is not None:
        pv=np.ones(K)
        for v in results:pv[v['id']-1]=v['level'].get('p') if v['level'].get('p') is not None else 1.
        holm=f.holm(pv)
        for v in results:
            v['level']['p_holm']=float(holm[v['id']-1]) if v['level'].get('p') is not None else None
    return dict(analysis='transfer',version=__version__,subjects=len(ids),source_n=model['n_source'],
                iid_screen_only=not inference,paired=bool(paired),components=None if c is None else len(set(c)),
                family=family,threshold=threshold,alpha=alpha,coverage=coverage,common=common,min_n=min_n,
                bootstrap=B,seed=seed,axes=results)

def transfer(source,target,*,fit_options=None,paired=False,**options):
    if not paired and len(np.intersect1d(index(source),index(target))):
        raise ValueError('overlapping donor IDs: separate cohorts or declare paired for descriptive results')
    model=fit(source,**(fit_options or {}))
    return evaluate(model,target,paired=paired,**options),model

def holdout(data,*,fraction=.35,split_seed=17,**options):
    if not 0<fraction<1:raise ValueError('fraction')
    ids=index(data);rng=np.random.default_rng(split_seed)
    c=_comp(_blocks(data,ids))
    if c is None:c=np.arange(len(ids))
    J=np.unique(c)
    test=np.isin(c,rng.permutation(J)[:max(1,round(len(J)*fraction))])
    if test.sum()<8 or (~test).sum()<12:raise ValueError('too few independent donors for holdout')
    r,m=transfer(subset(data,ids[~test]),subset(data,ids[test]),**options)
    r.update(split_seed=split_seed,fraction=fraction)
    return r,m
