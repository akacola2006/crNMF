"""Paired relation, common-role displacement, support turnover and deletion reserve."""
import numpy as np
from scipy.stats import t as student
from . import __version__
from . import reserve
from html import escape
DEFAULT=dict(support=.01,relation_limit=.10,role_limit=.15,turnover_limit=.1,
             drop=.10,sharp=.05,alpha=.05,max_gap=None,axis='unordered',
             resamples=0,seed=1616,iterations=100,min_units=8,min_signal=1.e-10,
             bias=0.,retain_units=False,pool_drop=.05)

def capacity_bounds(Q, cap, fail, iterations=100):
    """Bracket for relative deletion error plus feasible reallocation."""
    Q,cap,fail=map(lambda a:np.asarray(a,float),(Q,cap,fail))
    if (Q.ndim!=3 or Q.shape[-2:]!=(cap.shape[-1],)*2 or Q.shape[:2]!=cap.shape or
        fail.ndim!=2 or fail.shape[1]!=Q.shape[1] or not len(fail) or
        not np.isin(fail,[0,1]).all() or (fail.sum(1)<1).any() or
        any(not np.isfinite(x).all() for x in (Q,cap,fail)) or (cap<0).any()
        or not np.allclose(Q,Q.swapaxes(1,2)) or iterations<1):
        raise ValueError('invalid Gram, failure set or caps')
    scale=abs(Q).sum(2).max(1)
    den=Q.sum((1,2))
    if np.any(den<=1e-13*scale) or np.any(np.linalg.eigvalsh(Q)[:,0]<-1e-10*scale):
        raise ValueError('zero/unstable total or indefinite Gram')
    Q=Q/den[:,None,None]
    step=(den/scale)[:,None,None]
    box=cap[:,None,:]*(1-fail)
    lo=np.zeros(box.shape[:2])
    hi=lo+np.inf
    x=y=best=np.zeros_like(box)
    a=1.
    for _ in range(iterations+1):
        g=(fail-x)@Q
        d=np.sqrt(np.maximum(((fail-x)*g).sum(2),0))
        dual=((g*fail).sum(2)-(box*g.clip(0)).sum(2))/np.maximum(1e-14,d)
        best=np.where((d<hi)[...,None],x,best)
        hi=np.minimum(hi,d)
        lo=np.maximum(lo,np.where(d>1e-7,dual,0))
        if np.max(hi-lo)<1e-7: break
        u=np.clip(y+((fail-y)@Q)*step,0,box)
        b=(1+np.sqrt(1+4*a*a))/2
        y=u+((a-1)/b)*(u-x)
        a,x=b,u
    if np.any(lo>hi+1e-6): raise ValueError('dual bound numerically unstable')
    return np.minimum(lo,hi),hi,best

def _measure(x,s,fail,caps=None,atoms=None,observed=None,active=None):
    u,t,m,p=x.shape
    v=x-x.mean(2,keepdims=True)
    a=v[:,:1]
    q=v.swapaxes(-1,-2)@v
    mass=np.diagonal(q,axis1=2,axis2=3)
    norm=np.sqrt((q*q).sum((2,3)))
    if (norm/m<=s['min_signal']).any(): raise ValueError('no readable relation at one or more frames')
    common=a.swapaxes(-1,-2)@v
    rel=1-(common**2).sum((2,3))/(norm*norm[:,:1])
    on=np.sqrt(mass/m)>s['support'] if active is None else active
    shared=on & on[:,:1]
    dead=on[:,:1] & ~on
    born=on & ~on[:,:1]
    def unit(w):
        n=np.sqrt((w*w).sum((2,3),keepdims=True))
        return w/np.where(n>0,n,np.nan)
    r,b=unit(v*shared[:,:,None,:]),unit(a*shared[:,:,None,:])
    w=mass/mass.sum(2,keepdims=True)
    loss=(dead*w[:,:1]).sum(2)
    gain=(born*w).sum(2)
    out=dict(relation_distance=rel.clip(0),amplitude=norm/norm[:,:1],
             role_distance=np.sqrt(((r-b)**2).sum((2,3))),signed=(r*b).sum((2,3)),
             turnover=np.maximum(loss,gain),lost_mass=loss,gained_mass=gain,
             shared_count=shared.sum(2),switched_count=(dead|born).sum(2))
    role_change=((r-b)**2).sum(2)
    shares=(np.linalg.norm(r,axis=2)-np.linalg.norm(b,axis=2))**2
    detail=dict(shares=w,lost=dead,gained=born,role_change=role_change,
                share_energy=shares,direction_energy=(role_change-shares).clip(0))
    if caps is not None:
        Q=q*q if atoms is None else atoms@atoms.swapaxes(-1,-2)
        lo,hi,best=capacity_bounds(Q.reshape(-1,p,p),caps.reshape(-1,p),fail,s['iterations'])
        detail['raw_loss']=np.sqrt(np.maximum(np.einsum('li,btij,lj->btl',fail,Q,fail),0)/Q.sum((2,3))[:,:,None])
        zero=detail['raw_loss'].max(2)
        out['no_reallocation_loss']=zero
        out['restorable_fraction_lo']=1-hi.max(1).reshape(u,t)/np.where(zero>1e-12,zero,np.nan)
        out['restorable_fraction_hi']=1-lo.max(1).reshape(u,t)/np.where(zero>1e-12,zero,np.nan)
        out['model_lo']=lo.max(1).reshape(u,t)
        out['model_hi']=hi.max(1).reshape(u,t)
        detail.update(lower=lo.reshape(u,t,-1),upper=hi.reshape(u,t,-1),moves=best.reshape(u,t,-1,p))
    if observed is not None:
        out['observed_lo']=out['observed_hi']=observed.max(-1)
    return out,detail

def _curve(d,s,times):
    H={}
    for key in ('model','observed'):
        if key+'_lo' not in d: continue
        l,h=d[key+'_lo'],d[key+'_hi']
        H[key+'_loss']=(l,h)
        if s['axis']=='unordered' or len(times)<4: continue
        eye=np.eye(len(times))
        diff=np.diff(eye,axis=0)
        dt=np.diff(times)
        for name,M in [('jump',diff[1:-1]),('persist',eye[3:]-eye[1:-2]),
                      ('sharp',diff[1:-1]-.5*dt[1:-1,None]*(diff[:-2]/dt[:-2,None]+diff[2:]/dt[2:,None]))]:
            H[key+'_'+name]=(l@M.clip(0).T+h@M.clip(max=0).T,
                              h@M.clip(0).T+l@M.clip(max=0).T)
    if 'restorable_fraction_lo' in d: H['restorable_fraction']=(d['restorable_fraction_lo'],d['restorable_fraction_hi'])
    for k,x in d.items():
        if not k.endswith(('_lo','_hi')): H[k]=(x,x)
    return H

def _list(a):
    return [float(v) if np.isfinite(v) else None for v in a]

def _bands(H,boot,s,eligible):
    # Simultaneous intervals for mean endpoints incl. optimization gap.
    n=len(H['relation_distance'][0])
    m=sum(l.shape[1] for l,h in H.values())
    q=student.isf(s['alpha']/(2*m),n-1) if n>1 else np.inf
    if boot:
        Z=[]
        for k in H:
            for y,z in zip(H[k],boot[k]):
                se=z.std(0,ddof=1)
                Z.append(abs(z-y)/np.maximum(se,1.e-12))
        q=np.quantile(np.nanmax(np.column_stack(Z),axis=1),1-s['alpha'],method='higher')
    out={}
    for k,(l,h) in H.items():
        def margin(x,i):
            if not eligible: return np.full(x.shape[1],np.nan)
            return q*(boot[k][i].std(0,ddof=1) if boot else x.std(0,ddof=1)/np.sqrt(n))
        out[k]=dict(value=_list(((l+h)/2).mean(0)),lo=_list(l.mean(0)-margin(l,0)),
                    hi=_list(h.mean(0)+margin(h,1)))
    return out

def _scan(b,s,times,key):
    if key+'_loss' not in b: return dict(status='not_measured',windows=[])
    if key+'_jump' not in b or s['max_gap'] is None:
        return dict(status='no_localization',windows=[])
    windows=[]
    bias=s['bias']
    for i in range(len(times)-3):
        j=i+2
        width=times[j]-times[j-1]
        rel=b['relation_distance']['hi'][i:i+4]
        jump,post,sharp=[b[key+'_'+k]['lo'][i] for k in ('jump','persist','sharp')]
        usable=all(v is not None for v in [*rel,jump,post,sharp])
        dt=np.diff(times[i:i+4])
        checks=dict(narrow=bool(width<=s['max_gap']),equivalent=usable and max(rel)+bias<s['relation_limit'],
                    jump=usable and jump>s['drop']+2*bias,persistent=usable and post>s['drop']+2*bias,
                    sharp=bool(usable and sharp>s['sharp']+bias*(2+width/dt[0]+width/dt[2])))
        windows.append(dict(start=float(times[j-1]),end=float(times[j]),checks=checks,
                            passed=all(checks.values()),estimable=usable))
    status='candidate' if any(w['passed'] for w in windows) else (
        'inconclusive' if any(w['estimable'] and w['checks']['narrow'] for w in windows) else 'not_estimable')
    return dict(status=status,windows=windows)

def _joint_units(H,key,s,times):
    # Individual descriptive co-occurrence, no substitution of marginal tests.
    if key+'_jump' not in H or s['max_gap'] is None: return []
    from scipy.stats import beta
    r=H['relation_distance'][1]
    n=len(r)
    count=len(times)-3
    ans=[]
    for i in range(count):
        width=times[i+2]-times[i+1]
        dt=np.diff(times[i:i+4])
        bias=s['bias']
        ok=((r[:,i:i+4].max(1)+bias<s['relation_limit']) &
            (H[key+'_jump'][0][:,i]>s['drop']+2*bias)&
            (H[key+'_persist'][0][:,i]>s['drop']+2*bias)&
            (H[key+'_sharp'][0][:,i]>s['sharp']+bias*(2+width/dt[0]+width/dt[2]))&
            (width<=s['max_gap']))
        m=int(ok.sum())
        ans.append(dict(start=float(times[i+1]),end=float(times[i+2]),count=m,total=n,
            screen_rate_lower=float(beta.ppf(s['alpha']/(2*count),m,n-m+1)) if m else 0.))
    return ans

def _why(metrics, boot, windows, eligible, alpha):
    """Legacy summary only. Maxima may be attained at different failures."""
    Z = metrics['no_reallocation_loss']
    made = (Z - metrics['model_hi'], Z - metrics['model_lo'])
    n, k = len(Z), max(len(windows), 1)
    for i, w in enumerate(windows):
        a, b = i + 1, i + 2
        rise = Z[:, b] - Z[:, a]
        fall = (made[0][:, a] - made[1][:, b], made[1][:, a] - made[0][:, b])
        out = {}
        for name, (l, h) in dict(concentration_rise=(rise, rise), made_up_fall=fall).items():
            if not eligible:
                lo = hi = None
            elif boot:
                c = boot['no_reallocation_loss'][0]
                x = [c - boot['model_loss'][1], c - boot['model_loss'][0]]
                d = (c[:, b] - c[:, a],) * 2 if name == 'concentration_rise' else (x[0][:, a] - x[1][:, b], x[1][:, a] - x[0][:, b])
                lo, hi = float(np.quantile(d[0], alpha / (2 * k))), float(np.quantile(d[1], 1 - alpha / (2 * k)))
            else:
                q = student.isf(alpha / (4 * k), n - 1) / np.sqrt(n)
                lo, hi = float(l.mean() - q * l.std(ddof=1)), float(h.mean() + q * h.std(ddof=1))
            out[name] = dict(value=float((l + h).mean() / 2), lo=lo, hi=hi)
        w['why'] = out


def _measure_range(x,s,fail,cap,atoms,obs,on,high):
    d,h=_measure(x,s,fail,cap,atoms,obs,on)
    if high is not None:
        other,aux=_measure(x,s,fail,high,atoms,obs,on)
        d['model_lo']=other['model_lo']
        d['restorable_fraction_hi']=other['restorable_fraction_hi']
        h['lower']=aux['lower']
    return d,h

def analyze(data,options=None):
    """activities[units,times,rows,carriers]. All rows and columns must be aligned."""
    if options and options.keys()-DEFAULT.keys(): raise ValueError('unknown option')
    s={**DEFAULT,**(options or {})}
    if (s['axis'] not in ('time','state','unordered') or not 0<s['alpha']<.5
        or any(not np.isfinite(s[k]) or s[k]<0 for k in ('support','drop','sharp','bias',
            'role_limit','turnover_limit','relation_limit','min_signal','pool_drop'))
        or any(type(s[k]) is not int or s[k]<0 for k in ('min_units','resamples','iterations','seed'))
        or s['min_units']<4 or s['iterations']<1 or (s['max_gap'] is not None and
        (not np.isfinite(s['max_gap']) or s['max_gap']<=0))):
        raise ValueError('invalid settings')
    x=np.asarray(data['activities'],float)
    if x.ndim!=4 or not np.isfinite(x).all() or (x<0).any():
        raise ValueError('need complete finite nonnegative activities in four dimensions')
    u,t,m,p=x.shape
    times=np.asarray(data['times'],float)
    if min(t,m,p)<2 or u<1 or times.shape!=(t,) or not np.isfinite(times).all() or (np.diff(times)<=0).any():
        raise ValueError('check dimensions / strictly increasing times')
    def declared(k):
        v=np.asarray(data.get(k,False))
        return v.ndim==0 and v.dtype.kind=='b' and bool(v)
    def names(k,n):
        a=np.asarray(data[k]).astype(str)
        if a.shape!=(n,) or len(set(a))!=n or any(not i.strip() for i in a):
            raise ValueError('invalid identifiers '+k)
        return a.tolist()
    if not declared('aligned'): raise ValueError('align all carriers and rows before analysis')
    unit=names('unit_ids',u)
    names('row_ids',m)
    ids=names('carrier_ids',p)
    fail=np.asarray(data.get('failures',np.eye(p)),float)
    if fail.ndim!=2 or fail.shape[1]!=p or not len(fail) or not np.isin(fail,[0,1]).all() or (fail.sum(1)<1).any():
        raise ValueError('need nonempty binary failure groups')
    cap=None if 'caps' not in data else np.broadcast_to(np.asarray(data['caps'],float),(u,t,p))
    high=None if 'caps_upper' not in data else np.broadcast_to(np.asarray(data['caps_upper'],float),(u,t,p))
    if high is not None and (cap is None or (high<cap).any()):
        raise ValueError('caps_upper requires lower caps no larger than upper')
    atoms=None if 'atoms' not in data else np.asarray(data['atoms'],float)
    if atoms is not None and (cap is None or atoms.ndim!=4 or atoms.shape[:3]!=(u,t,p)):
        raise ValueError('atoms require matching caps and [unit,time,carrier,output]')
    obs=None if 'observed_loss' not in data else np.asarray(data['observed_loss'],float)
    if obs is not None and (obs.shape!=(u,t,len(fail)) or not np.isfinite(obs).all() or (obs<0).any()
                            or not declared('matched_challenges')):
        raise ValueError('require matched challenges and complete nonnegative losses')
    on=None if 'active' not in data else np.asarray(data['active'])
    if on is not None and (on.shape!=(u,t,p) or on.dtype.kind!='b'): raise ValueError('invalid active mask')
    metrics,detail=_measure_range(x,s,fail,cap,atoms,obs,on,high)
    H=_curve(metrics,s,times)
    paired=reserve.paired(x,detail,fail,cap,high,atoms,obs,s)
    reserve.enrich(H,paired,times,s)
    B=s['resamples']
    boot=None
    eligible=declared('independent_units') and u>=s['min_units']
    method='paired_t_bonferroni' if eligible else 'descriptive'
    if B:
        if (u!=1 or not declared('independent_rows') or m<s['min_units'] or B<199 or
                obs is not None or atoms is not None):
            raise ValueError('row bootstrap needs one table, independent rows, >=199 draws, no fixed outputs')
        rng=np.random.default_rng(s['seed'])
        draws=[]
        for j in range(0,B,32):
            idx=rng.integers(m,size=(min(32,B-j),m))
            rep=lambda w: None if w is None else np.repeat(w,len(idx),axis=0)
            a=x[0].transpose(1,0,2)[idx].transpose(0,2,1,3)
            d,h=_measure_range(a,s,fail,rep(cap),None,None,rep(on),rep(high))
            curves=_curve(d,s,times)
            reserve.enrich(curves,reserve.paired(a,h,fail,rep(cap),rep(high),None,None,s),times,s)
            draws.append(curves)
        boot={k:tuple(np.vstack([r[k][i] for r in draws]) for i in range(2)) for k in H}
        eligible=True
        method='paired_row_bootstrap_max'
    b=_bands(H,boot,s,eligible)
    for k,c in [('relation_distance','relation_limit'),('role_distance','role_limit'),('turnover','turnover_limit')]:
        b[k]['states']=['unknown' if l is None or h is None else 'within' if h+s['bias']<s[c]
                         else 'beyond' if l-s['bias']>s[c] else 'uncertain' for l,h in zip(b[k]['lo'],b[k]['hi'])]
    result=dict(analysis='roles',version=__version__,units=u,rows=m,times=times.tolist(),carriers=ids,
                support_source='mask' if on is not None else 'centered_rms',
                failures=[[ids[i] for i in np.flatnonzero(g)] for g in fail],
                options=s,method=method,metrics=b,
                target='given_additive_outputs' if atoms is not None else 'row_gram',
                model=_scan(b,s,times,'model'),observed=_scan(b,s,times,'observed'),
                warning='A model candidate only describes the supplied failure and headroom assumptions. A measured result is limited to the tested challenges.')
    result['role_energy']={key:_list(detail[key].sum(2).mean(0)) for key in ['share_energy','direction_energy']}
    if cap is not None and atoms is None:
        # Equalizing variance changes the estimand. It is a stress test only.
        v=x-x.mean(2,keepdims=True)
        rms=np.sqrt((v*v).mean(2,keepdims=True))
        alt=v/np.where(rms>0,rms,1.)
        extra,_=_measure_range(alt,s,fail,cap,None,None,on,high)
        result['equal_scale_check']=dict(loss_lower=_list(extra['model_lo'].mean(0)),
                   loss_upper=_list(extra['model_hi'].mean(0)),distance=_list(extra['relation_distance'].mean(0)))
    for key in ['observed','model']:
        if eligible and u>1:
            units=_joint_units(H,key,s,times)
            result[key]['within_unit_screen']=units
            for w,row in zip(result[key]['windows'],units):
                w['checks']['cooccurrence']=row['count']>0
                w['passed']=all(w['checks'].values())
            if result[key]['status']=='candidate' and not any(w['passed'] for w in result[key]['windows']):
                result[key]['status']='inconclusive'
        if key+'_loss' in b:
            b[key+'_reserve']={k:[None if v is None else 1-v for v in b[key+'_loss'][j]]
                            for k,j in [('value','value'),('lo','hi'),('hi','lo')]}
    if cap is not None:
        result['interval_headroom']=high is not None
        result['gap_max']=float((metrics['model_hi']-metrics['model_lo']).max())
        result['caps_min_max']=[float(cap.min()),float((cap if high is None else high).max())]
    if cap is not None and result['model']['windows']:
        _why(metrics, boot, result['model']['windows'], eligible, s['alpha'])
    reserve.attach(result,b,H,s)
    if cap is not None:
        b['concentration'] = b.pop('no_reallocation_loss')
        result['made_up'] = {k: [None if z is None or l is None else z - l for z, l in zip(b['concentration'][k], b['model_loss'][j])]
                             for k, j in [('value', 'value')]}
        result['made_up']['note'] = 'Difference of maxima only. Use paired_failures for restoration of the same deletion.'
        result['made_up']['envelope_only']=True
    if s['retain_units']:
        def clean(x):
            if x.ndim==1: return _list(x)
            return [clean(a) for a in x]
        result['per_unit']=[dict(unit=v,paired={k:dict(lower=clean(l[i]),upper=clean(h[i])) for k,(l,h) in paired.items()},
                     **{k:clean(a[i]) for k,a in {**metrics,**detail}.items()}) for i,v in enumerate(unit)]
    return result

def render(r):
    def fmt(x):
        return '—' if x is None else f'{x:.4g}'
    def series(k):
        d=r['metrics'][k]
        return ''.join(f'<td>{fmt(x)}<br><small>[{fmt(l)}, {fmt(h)}]</small></td>' for x,l,h in zip(d['value'],d['lo'],d['hi']))
    h=''.join('<tr><th>'+k+'</th>'+series(k)+'</tr>' for k in r['metrics'] if k.split('_')[-1] not in ('jump','persist','sharp'))
    times=''.join(f'<th>{t:g}</th>' for t in r['times'])
    if 'made_up' in r: h+='<tr><th>最悪値どうしの差</th>'+''.join(f'<td>{fmt(x)}</td>' for x in r['made_up']['value'])+'</tr>'
    windows=''.join(f"<p>{k} · {r[k]['status']}</p>"+''.join(f"<div>{w['start']} → {w['end']}　"+('候補' if w['passed'] else '未通過　'+', '.join(a for a,b in w['checks'].items() if not b))+'</div>' for w in r[k]['windows']) for k in ('model','observed'))
    paired=''
    def cell(r,key,j):
        if key not in r:return '<td>—</td>'
        v=r[key]
        return f'<td>{fmt(v["value"][j])}<br><small>[{fmt(v["lo"][j])}, {fmt(v["hi"][j])}]</small></td>'
    for item in r.get('paired_failures',[]):
        name=escape(' + '.join(item['deleted']))
        lines=''
        for j,t in enumerate(r['times'][1:]):
            hit='・'.join(k for k in ('model','observed') for w in r[k]['windows']
                if w['passed'] and w['end']==t and item['id'] in w.get('matched_ids',[]))
            lines+=f'<tr><td>{r["times"][j]:g} → {t:g}</td><td>{hit or "—"}</td>'
            lines+=''.join(cell(item,key,j) for key in ('raw_rise','made_up_fall','residual_rise','pool_effect','demand_effect'))
            lines+=cell(item,'observed_loss',j+1)+'</tr>'
        paired+=f'<details><summary>脱落 {item["id"]}　{name}</summary><table><tr><th>区間</th><th>候補</th><th>当初損失の増加</th><th>補填量の減少</th><th>残る損失の増加</th><th>代役側の寄与</th><th>要求側の寄与</th><th>実測損失（後）</th></tr>{lines}</table></details>'
    if paired:paired='<h2>同じ脱落を追跡した結果</h2><p>残る損失の増加は、代役側と要求側の寄与の和。代役側が正なら、同じ要求を補いにくくなった。両時点の要求に対して悪化したかは別々に判定した。観測項目には試した負荷での損失を示す。</p>'+paired
    return ('<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>crNMF</title><style>body{font:16px system-ui;color:#15364b;margin:5%}th,td{padding:.7em;text-align:right;border-bottom:1px solid #ccd}small{color:#567}p{color:#08685a}summary{cursor:pointer;padding:.65em}section,details{overflow-x:auto}</style><h1>crNMF　関係と、欠けたときの補い</h1>'
            +escape(r['method'])+'　'+escape(r['options']['axis'])+'<p>距離と損失が小さいほど保存。最悪の脱落は時点や再配分の有無で交代しうる。最悪値どうしの差から代替能力を判定しない。モデルは指定した寄与と上限の下での計算。実測は指定した負荷の範囲に限る。</p>'
            +windows+paired+'<section><table><tr><th>指標</th>'+times+'</tr>'+h+'</table></section><p>— は未推定または候補なし。単位、対応、閾値と全区間は result.json 参照。</p></html>')
