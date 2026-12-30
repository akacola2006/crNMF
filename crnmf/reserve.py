"""Matched-failure demand and substitute contrasts. No intervention is imputed."""
import numpy as np

def cost(gram, product, raw, box, iterations):
    """Bounds on min ||target - Z x|| for 0 <= x <= box.

    gram = Z' Z, product = target' Z, raw = ||target||.
    Leading indices are independent unit, transition and failure (gram has
    no failure index). The supporting hyperplane at the feasible residual
    gives a lower bound even if the iteration budget is exhausted.
    """
    step=1./np.maximum(np.abs(gram).sum(-1).max(-1),1e-15)[...,None,None]
    x=y=np.zeros_like(product)
    lo=np.zeros_like(raw)
    hi=raw.copy()
    a=1.
    for _ in range(iterations+1):
        g=product-x@gram
        dot=raw**2-(x*product).sum(-1)
        d=np.sqrt(np.maximum(0,dot-(x*g).sum(-1)))
        dual=(dot-(box*g.clip(0)).sum(-1))/np.maximum(1.e-12,d)
        hi=np.minimum(d,hi)
        lo=np.maximum(lo,np.where(d>1.e-7,dual,0))
        if (hi-lo).max()<1.e-7:break
        u=np.clip(y+(product-y@gram)*step,0,box)
        b=(1+np.sqrt(1+4*a*a))/2
        y=u+(a-1)/b*(u-x)
        x,a=u,b
    if np.any(lo>hi+1e-6):raise ValueError('unstable cross-frame bounds')
    return np.minimum(lo,hi),hi

def paired(x,detail,fail,cap,high,atoms,obs,s):
    """Intervals indexed by [unit, time, failure], or by adjacent transition."""
    out={}
    def put(k,l,h=None):
        out[k]=(l,l if h is None else h)
    if obs is not None:put('observed_loss',obs)
    if cap is None:return out
    D=detail['raw_loss']
    L,H=detail['lower'],detail['upper']
    put('raw_loss',D)
    put('model_loss',L,H)
    put('made_up',D-H,D-L)
    put('reserve',1-H,1-L)
    frac=np.where(D>1e-12,D,np.nan)
    put('fraction',1-H/frac,1-L/frac)
    # Normalize each frame in its own total-output units BEFORE crossing.
    if atoms is None:
        V=x-x.mean(2,keepdims=True)
        G=(V.swapaxes(-1,-2)@V)**2
        X=(V[:,:-1].swapaxes(-1,-2)@V[:,1:])**2
    else:
        G=atoms@atoms.swapaxes(-1,-2)
        X=atoms[:,:-1]@atoms[:,1:].swapaxes(-1,-2)
    S=np.sqrt(G.sum((-2,-1),keepdims=True))
    G=G/(S*S)
    X=X/(S[:,:-1]*S[:,1:])
    def crossed(target,pool,cross):
        args=G[:,pool],fail@cross,D[:,target]
        def solve(c):
            return cost(*args,c[:,pool,None,:]*(1-fail),s['iterations'])
        l,h=solve(cap)
        if high is not None:l=solve(high)[0]
        return l,h
    a,b=slice(None,-1),slice(1,None)
    # Row = demand frame, column = substitute frame.
    l01,h01=crossed(a,b,X)
    l10,h10=crossed(b,a,X.swapaxes(-1,-2))
    put('old_target_new_pool',l01,h01)
    put('new_target_old_pool',l10,h10)
    put('raw_rise',D[:,b]-D[:,a])
    dl,dh=L[:,b]-H[:,a],H[:,b]-L[:,a]
    put('residual_rise',dl,dh)
    put('made_up_fall',dl-D[:,b]+D[:,a],dh-D[:,b]+D[:,a])
    # Average the two possible paths, while retaining both individual effects.
    put('fixed_old_loss_rise',l01-H[:,a],h01-L[:,a])
    put('fixed_new_loss_rise',L[:,b]-h10,H[:,b]-l10)
    put('pool_effect',(dl+l01-h10)/2,(dh+h01-l10)/2)
    put('demand_effect',(dl+l10-h01)/2,(dh+h10-l01)/2)
    return out

def enrich(H,curves,times,s):
    """Include failure-specific contrasts in the SAME simultaneous family."""
    for k,(l,h) in curves.items():
        H['paired.'+k]=(l.reshape(len(l),-1),h.reshape(len(h),-1))
        if k not in ('observed_loss','model_loss') or s['axis']=='unordered' or len(times)<4:continue
        n=len(times)
        E=np.eye(n)
        dt=np.diff(times)
        d=np.diff(E,axis=0)
        sharp=d[1:-1]-.5*dt[1:-1,None]*(d[:-2]/dt[:-2,None]+d[2:]/dt[2:,None])
        for name,M in [('jump',d[1:-1]),('persist',E[3:]-E[1:-2]),('sharp',sharp)]:
            def project(x,y):
                return (M.clip(0)@x+M.clip(max=0)@y).reshape(len(x),-1)
            H['paired.'+k+'_'+name]=(project(l,h),project(h,l))

def attach(result,bands,H,s):
    """Require a common failing subset, timing and (for models) fixed demand."""
    failures=result['failures']
    p=len(failures)
    rows=[dict(id=i,deleted=f) for i,f in enumerate(failures)]
    for key in list(bands):
        if not key.startswith('paired.'): continue
        band=bands.pop(key)
        for i,r in enumerate(rows):
            r[key[7:]]={k:v[i::p] for k,v in band.items()}
    if len(rows[0])==2:return
    result['paired_failures']=rows
    result['paired_note']='Zero-based failure IDs. Transition effects follow adjacent frames. Costs use each frame’s total-output norm. Model capacities are assumptions.'
    t=result['times']
    bias=s['bias']
    # Report ties rather than inventing a unique worst failure.
    for kind in ('model','observed'):
        loss=kind+'_loss'
        if loss not in rows[0]: continue
        block=result[kind]
        def mat(k,end):return H['paired.'+k][end].reshape(result['units'],-1,p)
        l,h=mat(loss,0),mat(loss,1)
        possible=h+1e-7>=l.max(2,keepdims=True)
        block['possible_worst_counts']=possible.sum(0).tolist()
        block['forced_worst_switch_count']=(~(possible[:,:-1]&possible[:,1:]).any(2)).sum(0).tolist()
        originally=block['status']
        for i,w in enumerate(block['windows']):
            j=i+1
            dt=np.diff(t[i:i+4])
            thresholds=dict(jump=s['drop']+2*bias,persist=s['drop']+2*bias,
                         sharp=s['sharp']+bias*(2+dt[1]/dt[0]+dt[1]/dt[2]))
            mask=(H['relation_distance'][1][:,i:i+4].max(1)+bias<s['relation_limit'])
            mask=mask & (dt[1]<=s['max_gap'])
            for k,v in thresholds.items():mask &= H[kind+'_'+k][0][:,i]>v
            active=possible[:,j+1] & mask[:,None]
            tests=[(loss+'_'+k,i,v) for k,v in thresholds.items()]
            if kind=='model':
                tests += [(k,j,s['pool_drop']+2*bias) for k in ('fixed_old_loss_rise','fixed_new_loss_rise')]
            accepts=np.ones(p,bool)
            for k,ix,lim in tests:
                active &= mat(k,0)[:,ix,:]>lim
                accepts &= np.array([row[k]['lo'][ix] is not None and row[k]['lo'][ix]>lim for row in rows])
            accepts &= active.any(0)
            w['envelope_passed']=w['passed']
            w['matched_ids']=np.flatnonzero(accepts).tolist()
            w['matched_counts']=active.sum(0).tolist()
            w['checks']['matched_failure']=bool(accepts.any())
            w['passed']=all(w['checks'].values())
            if kind=='model':
                why=w['why']
                why['envelope_only']=True
                # Keep the old descriptive gap. It is never a decision statistic.
                unchanged=all(x is not None and abs(x)+2*bias<=1e-6 for row in rows
                     for k in ('made_up_fall','fixed_old_loss_rise','fixed_new_loss_rise')
                     for x in (row[k]['lo'][j],row[k]['hi'][j]))
                why['reason']=('matched_pool_loss' if accepts.any() else
                    'concentration_only' if unchanged else 'unclear')
        if originally=='candidate' and not any(w['passed'] for w in block['windows']):
            good=[w for w in block['windows'] if w['envelope_passed']]
            block['status']=('concentration_only' if kind=='model' and good and
                    all(w['why']['reason']=='concentration_only' for w in good) else 'inconclusive')
