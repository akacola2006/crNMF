"""Three separable estimands. No implied output, phase labels or counterfactuals."""
import json
from html import escape
import numpy as np
from scipy.stats import t
from . import function, layers, __version__
from .recovery import _levels, _finite

def _flag(d,key):
    v=np.asarray(d.get(key,False))
    if v.ndim or v.dtype.kind!='b':raise ValueError(key+' must be boolean')
    return bool(v)

def _number(d,k,positive=False):
    if k not in d:return None
    a=np.asarray(d[k])
    if a.ndim or a.dtype.kind not in 'iuf' or not np.isfinite(a) or a<0 or (positive and a<=0):
        raise ValueError('invalid '+k)
    return float(a)

def _ids(d,k,n):
    ids=[i.strip() for i in _levels(d,k,n)]
    if len(set(ids))!=n:raise ValueError('duplicate '+k)
    return ids

def _missing(reason):
    return dict(decision='not_identifiable',reason=reason)

def _inner(x,y,cross):
    # Per-unit average over all ordered pairs of DISTINCT replicate indices.
    n,r=x.shape[:2]
    x=x.reshape(n,r,-1); y=y.reshape(n,r,-1)
    diagonal=(x*y).mean((1,2))
    if not cross:return diagonal
    return (r*(x.mean(1)*y.mean(1)).mean(1)-diagonal)/(r-1)

def _energy(fields,alpha,cross,system):
    n=next(iter(fields.values())).shape[0]
    q=float(t.isf(alpha/(2*len(fields)),n-1)/np.sqrt(n)) if n>1 else None
    out={}
    for name,x in fields.items():
        vals=_inner(x,x,cross)
        m=float(vals.mean())
        w=None if q is None else float(q*vals.std(ddof=1))
        interval=None if w is None or m+w<0 else [max(0.,float(np.sqrt(max(0.,m-w)))-system[name]),
                                              float(np.sqrt(m+w))+system[name]]
        out[name]=dict(mean_square=m,sampling_halfwidth=w,rms_interval=interval,
                       rms_bias_bound=system[name],negative_estimate=m<0)
    return out

def _ratio(z,i,j):
    a=z[i]['rms_interval']; b=z[j]['rms_interval']
    return [a[0]/b[1],a[1]/b[0]] if a and b and b[0]>0 else None

def _cos(x,y):
    n=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.sum(x*y)/n) if n>0 else None

def _geom(a,b):
    # Pool Frobenius products, never construct feature x feature matrices.
    if a.shape[-2]>a.shape[-1]:
        g=_geom(a.swapaxes(-2,-1),b.swapaxes(-2,-1))
        g['row_gram'],g['column_gram']=g['column_gram'],g['row_gram']
        return g
    x=a@a.swapaxes(-2,-1); y=b@b.swapaxes(-2,-1)
    den=np.linalg.norm(x)*np.linalg.norm(y)
    col=float(np.sum((a@b.swapaxes(-2,-1))**2)/den) if den else None
    return dict(row_gram=_cos(x,y),column_gram=col,signed=_cos(a,b))

def _design(d,arrays,flag):
    n,r=arrays[0].shape[:2]
    if not _flag(d,flag) or r<2:return False
    for i in range(r):
        for j in range(i):
            if any(np.array_equal(a[:,i],a[:,j]) for a in arrays):
                raise ValueError('duplicate assay, cannot assume independent measurements')
    return True

def _reason(d,cross,n,bias,margin):
    if not _flag(d,'independent_units') or n<2:return 'independent_units_required'
    if not cross:return 'independent_replicates_required'
    if bias is None:return 'uncalibrated_bias'
    if margin is None:return 'missing_margin'
    return None

def _control_bound(contrasts,alpha):
    """Readouts that cannot respond show the systematic error. Upper limit of the RMS of every contrast (noise removed by products
    of different assays), halved because a contrast holds the error of two tables. Valid if the error of the readouts of interest
    is not larger than that of the controls."""
    out=0.
    for v in contrasts:
        q=_inner(v,v,True)
        out=max(out,q.mean()+t.isf(alpha/len(contrasts),len(q)-1)*q.std(ddof=1)/np.sqrt(len(q)))
    return float(np.sqrt(max(out,0.))/2)

def _persons(x,limits,bias,alpha,radius=None):
    """Two tiers. Candidate screen uses cross-assay products, never column df.
    A certified individual result requires a supplied simultaneous worst-case
    RMS bound for assay means, plus per-unit systematic error calibration."""
    n,_,r,_,k=x.shape
    floor,match,limit,loss=limits
    base=x[:,0,:,0]
    h=x[:,:,:,1]-x[:,:,:,0]
    contrasts=[h[:,0],h[:,1],x[:,1,:,0]-base,h[:,1]-h[:,0],
               x[:,0,:,-1]-base,x[:,1,:,-1]-base,x[:,1,:,-1]-x[:,1,:,0]]
    factors=np.array([2,2,2,4,2,2,2])[:,None]
    def decide(a,b):
        ratio=lambda v,q:np.divide(v,q,out=np.full_like(v,np.inf),where=q>0)
        matched=(a[0]>=floor)&(a[1]>=floor)&(np.maximum(b[2],b[3]) < match*a[0])
        index=matched&(b[4]<limit*a[0])
        # Both targets must agree: initial and own pre-challenge baselines.
        lo=ratio(np.minimum(a[5],a[6]),b[1])
        hi=ratio(np.maximum(b[5],b[6]),a[1])
        f=index&(lo>limit)&(lo>loss+ratio(b[4],a[0]))
        g=index&(hi<limit)&(hi<loss+ratio(a[4],b[0]))
        return f,g,matched,index
    def screen(z):
        m=np.sqrt(np.maximum(0.,np.array([_inner(v,v,True) for v in z])))
        lo=np.maximum(m-factors*bias,0.)
        hi=m+factors*bias
        return (*decide(lo,hi),np.minimum(lo[5],lo[6])/np.maximum(hi[1],1e-30))
    f,g,matched,index,score=screen(contrasts)
    if r>=3:
        # Avoid a single bad technical repeat deciding the entire screen.
        loo=[]
        for j in range(r):
            a,b,_,_,q=screen([np.delete(v,j,axis=1) for v in contrasts])
            f&=a
            g&=b
            loo.append(q)
        # Descriptive stability filter only, not a confidence bound.
        scatter=np.std(loo,axis=0)*np.sqrt(r-1)
        f&=score>limit+2*scatter
    co=None
    if radius is not None:
        m=np.array([np.sqrt(np.mean(v.mean(1)**2,1)) for v in contrasts])
        w=factors*(radius+bias)
        a,b,_,_=decide(np.maximum(m-w,0.),m+w)
        co=dict(lost=int(a.sum()),retained=int(b.sum()),unresolved=int(n-a.sum()-b.sum()),
                lost_indices=np.flatnonzero(a).tolist(),radius=float(radius),
                fraction_lost=[function._lower_count(int(a.sum()),n,alpha/2),
                               1.-function._lower_count(int(b.sum()),n,alpha/2)])
    return dict(status='read',mode='exploratory_screen',lost=int(f.sum()),retained=int(g.sum()),
                lost_indices=np.flatnonzero(f).tolist(),unresolved=int(n-f.sum()-g.sum()),
                matched=int(matched.sum()),eligible=int(index.sum()),independent_readouts_assumed=False,
                channels=k,maximum_local_bias=float(np.max(bias)),certified=co,
                fraction_lost=[0.,1.] if co is None else co['fraction_lost'])

def _collapse_copies(x):
    # Columns are coordinates, not sampling units. Discard exact copies;
    # preserve first-seen order and never derive df from their number.
    idx=np.unique(x.reshape(-1,x.shape[-1]),axis=1,return_index=True)[1]
    return x if len(idx)==x.shape[-1] else x[...,np.sort(idx)]

def structure(d,n,alpha):
    if 'reference_frames' not in d or 'test_frames' not in d:return _missing('no_paired_frames')
    x,y=[_finite(d[k],k) for k in ('reference_frames','test_frames')]
    if x.shape!=y.shape or x.ndim not in (3,4) or len(x)!=n or min(x.shape[-2:])<2 or not x.size:
        raise ValueError('frames need matching [unit,(assay),row,feature]')
    if x.ndim==3:x=x[:,None]; y=y[:,None]
    for k,j in [('row_ids',-2),('feature_ids',-1)]:_ids(d,k,x.shape[j])
    if not _flag(d,'aligned'):return _missing('alignment_required')
    def center(a):
        a=a-a.mean(-1,keepdims=True)
        return a-a.mean(-2,keepdims=True)
    cross=_design(d,[x,y],'independent_replicates')
    x=center(x);y=center(y)
    delta=y-x
    e=_number(d,'structure_error');source='declared' if e is not None else None
    if e is None and {'control_reference_frames','control_test_frames'}<=d.keys() and cross:
        a,b=[_finite(d[k],k) for k in ('control_reference_frames','control_test_frames')]
        if a.shape!=b.shape or a.ndim!=4 or a.shape[:3]!=x.shape[:3]:raise ValueError('control frames need [unit,assay,row,control feature]')
        e=_control_bound([b-a],alpha);source='negative_controls'
    limit=_number(d,'structure_margin',True)
    fields=dict(reference=x,test=y,difference=delta)
    system=dict(reference=e or 0.,test=e or 0.,difference=2*(e or 0.))
    rank=None
    if 'readout_map' in d:
        w=_finite(d['readout_map'],'readout_map')
        if w.ndim!=2 or w.shape[0]!=x.shape[-1] or not w.size:raise ValueError('map needs [feature,output]')
        rank=int(np.linalg.matrix_rank(w))
        v=np.linalg.svd(w,full_matrices=False)[0][:,:rank]
        projected=(delta@v)@v.T
        fields.update(visible=projected,kernel=delta-projected)
        system.update(visible=system['difference'],kernel=system['difference'])
    z=_energy(fields,alpha,cross,system)
    a,b=[z[k]['mean_square'] for k in ('reference','test')]
    cosine=float(_inner(x,y,cross).mean()/np.sqrt(a*b)) if cross and min(a,b)>0 else None
    ratio=_ratio(z,'difference','reference')
    reason=_reason(d,cross,n,e,limit)
    call='undetermined'
    if not reason and ratio:
        if ratio[1]<limit:call='same_within_margin'
        if ratio[0]>limit:call='different'
    kind=None
    if cross and n>3:
        low=(z['reference']['rms_interval'] or [0.])[0]
        q=np.inf if e and low<=0 else (e or 0.)/max(low,1e-300)
        # a perturbation of relative size q moves a normalized Gram matrix by at most about this much
        slack=2*np.sqrt(min(x.shape[-2:]))*(2*q+q*q) if e else 0.
        kind=layers.describe(x,y,alpha,limit=_number(d,'relation_limit',True) or .8,
                             margin=_number(d,'amplitude_margin',True) or limit or .25,slack=slack)
        if reason or (kind['kind']=='same' and call!='same_within_margin'):
            kind.update(kind='undetermined',provisional=kind['kind'],label=layers.NAMES['undetermined'])
    return dict(decision=call,kind=kind,bias_source=source,reason=reason or ('weak_reference_or_inconsistent' if not ratio else None),
                observed=_geom(x.mean(1),y.mean(1)),cross_cosine=cosine,paired_assays=x.shape[1],
                independent_assays=cross,readout_rank=rank,energy=z,relative_interval=ratio,
                structure_margin=limit,scope='Double-centered, signed, fixed coordinates. Readout kernel is conditional on a specified map.')

def reserve(d,n,alpha):
    if not {'trials','sham_trials','times','load','episode_ids'}<=d.keys() or not _flag(d,'released'):
        return _missing('repeat_release_and_matched_sham_required')
    y=_finite(d['trials'],'trials');s=_finite(d['sham_trials'],'sham_trials')
    if y.ndim!=5 or len(y)!=n or y.shape!=s.shape or y.shape[-2]<3 or not y.size:
        raise ValueError('trials need matching [unit,episode,assay,time,readout]')
    if y.shape[1]!=2:return _missing('two_episodes_required')
    _ids(d,'episode_ids',2)
    if len(set(_levels(d,'load',2)))!=1:return _missing('different_load')
    times=_finite(d['times'],'times')
    if times.shape!=(y.shape[-2],) or np.any(np.diff(times)<=0):raise ValueError('invalid time axis')
    if any(np.array_equal(a,b) for a,b in zip(y[:,0],y[:,1])):raise ValueError('episode copy')
    x=_collapse_copies(y-(s-s[:,:,:,:1]))
    cross=_design(d,[x[:,0],x[:,1]],'independent_trial_replicates')
    base=x[:,0,:,0]; h=x[:,:,:,1]-x[:,:,:,0]
    fields=dict(initial=h[:,0],second=h[:,1],impact_difference=h[:,1]-h[:,0],
                baseline=x[:,1,:,0]-base,first_end=x[:,0,:,-1]-base,second_end=x[:,1,:,-1]-base)
    # Optional trajectory summaries. Fixed clock, same target and assay pairing.
    # Diagnostic only, separate from endpoint intervals.
    dt=np.diff(times[1:]);weights=np.r_[dt,0.]+np.r_[0.,dt]
    weights/=weights.sum()
    path_margin=_number(d,'path_margin',True)
    burden_margin=_number(d,'burden_margin',True)
    if path_margin is not None and burden_margin is not None:raise ValueError('choose one path criterion')
    burden=[]
    for j in (0,1):
        v=x[:,j,:,1:]-base[:,:,None,:]
        if path_margin is not None or burden_margin is not None:
            fields['path'+str(j+1)]=v*np.sqrt(len(weights)*weights)[None,None,:,None]
        avg=np.array([_inner(v[:,:,k],v[:,:,k],cross).mean() for k in range(len(weights))])
        den=_inner(h[:,j],h[:,j],cross).mean()
        burden.append(float(weights@avg/den) if den>0 else None)
    bias=_number(d,'trial_error');source='declared' if bias is not None else None
    local=np.full(n,bias or 0.)
    has_controls={'control_trials','control_sham'}<=d.keys() and cross
    if has_controls:
        a,b=[_finite(d[k],k) for k in ('control_trials','control_sham')]
        if a.shape!=b.shape or a.shape[:4]!=y.shape[:4]:raise ValueError('control trials need [unit,episode,assay,time,control readout]')
        a=_collapse_copies(a-(b-b[:,:,:,:1]))
        # Errors that sit still in all contrasts are not seen, and do no harm: every quantity below is a contrast.
        nulls=[a[:,j,:,k]-a[:,0,:,0] for j in (0,1) for k in range(a.shape[3]) if j or k]
        # The population bound cannot calibrate an individual. Use that
        # person's strongest unpooled negative-control RMS in the screen.
        local=np.maximum(local,np.max([np.sqrt((v*v).mean((1,2))) for v in nulls],axis=0)/2)
        if bias is None:
            bias=_control_bound(nulls,alpha/2);source='negative_controls'
            alpha/=2
    system={k:(4 if k=='impact_difference' else 2)*(bias or 0.) for k in fields}
    extra=int(burden_margin is not None)
    z=_energy(fields,alpha*len(fields)/(len(fields)+extra),cross,system)
    a,b,pre,imp=[_ratio(z,i,j) for i,j in [('first_end','initial'),('second_end','second'),
                                             ('baseline','initial'),('impact_difference','initial')]]
    limits=[_number(d,k,True) for k in ('min_impact','match_margin','return_limit','loss_margin')]
    if any(v is not None and v>=1 for v in limits[1:]):raise ValueError('relative margins must be below one')
    floor,match,limit,loss=limits
    reason=_reason(d,cross,n,bias,None if None in limits else 1.)
    first='undetermined'; call='undetermined'
    delta=[b[0]-a[1],b[1]-a[0]] if a and b else None
    if reason is None:
        if not a or z['initial']['rms_interval'][0]<floor:reason='weak_initial'
        elif a[0]>limit:first='not_returned';reason='no_index_return'
        elif a[1]>=limit:reason='uncertain_index_return'
        else:
            first='returned'
            if not b or z['second']['rms_interval'][0]<floor:reason='weak_second'
            elif not pre or not imp or max(pre[1],imp[1])>=match:reason='unmatched_start_or_impact'
            elif b[1]<limit and delta[1]<loss:call='retained'
            elif b[0]>limit and delta[0]>loss:call='lost'
            else:reason='uncertain_second'
    horizon_call=call
    path_increase=None
    if path_margin is not None:
        p1=_ratio(z,'path1','initial');p2=_ratio(z,'path2','second')
        if p1 and p2:path_increase=[p2[0]-p1[1],p2[1]-p1[0]]
        if call=='retained':
            if path_increase and path_increase[0]>path_margin:
                call='lost';reason='excess_path_burden'
            elif not path_increase or path_increase[1]>=path_margin:
                call='undetermined';reason='path_uncertain'
    contrast=None
    if burden_margin is not None and n>1 and cross:
        # Test E[B2^2 - B1^2 - margin * I1^2] directly. Pair BEFORE estimating variance.
        terms=dict(path2=1.,path1=-1.,initial=-burden_margin)
        u=sum(c*_inner(fields[k],fields[k],True) for k,c in terms.items())
        half=float(t.isf(alpha/(2*(len(fields)+1)),n-1)*u.std(ddof=1)/np.sqrt(n))
        if bias is not None and all(z[k]['rms_interval'] for k in terms):
            # RMS upper includes bias; sufficient via | ||X||² - ||X+b||² |.
            inflation=sum(abs(c)*system[k]*(2*z[k]['rms_interval'][1]+system[k]) for k,c in terms.items())
            contrast=[float(u.mean()-half-inflation),float(u.mean()+half+inflation)]
        if call=='retained':
            if contrast and contrast[0]>0:call='lost';reason='excess_squared_burden'
            elif not contrast or contrast[1]>=0:call='undetermined';reason='burden_uncertain'
    population_call=call
    persons=None
    if cross and bias is not None and limit is not None and reason not in ('independent_units_required','independent_replicates_required','missing_margin'):
        radius=_number(d,'trial_unit_radius')
        if radius is not None and source!='declared':
            raise ValueError('individual certification also requires a declared per-unit trial_error')
        persons=_persons(x,limits,local,alpha,radius)
        persons['removed_duplicates']=int(y.shape[-1]-x.shape[-1])
        if (persons['certified'] or persons)['lost']>0 and first=='returned' and (call=='retained' or reason=='uncertain_second'):
            call='lost_in_some';reason='some_units_do_not_return' if radius is not None else 'minority_screen_only'
    return dict(decision=call,population_decision=population_call,units=persons,bias_source=source,bias_bound=bias,reason=reason,burden_margin=burden_margin,burden_contrast=contrast,horizon_decision=horizon_call,path_margin=path_margin,
                path_rms_increase=path_increase,first=first,first_residual=a,second_residual=b,
                increase=delta,baseline_difference=pre,impact_difference=imp,energy=z,
                relative_squared_burden=burden,horizon=float(times[-1]-times[1]),assays=y.shape[2],independent_assays=cross,
                thresholds=dict(min_impact=floor,match=match,return_limit=limit,loss_margin=loss),
                scope='Population RMS at observed horizon and matched repeat only. No all-direction or individual guarantee.')

def _kind(d,k):
    kind=str(np.asarray(d.get(k,'unspecified')))
    if kind not in ('unspecified','functional','molecular_proxy','structural'):raise ValueError('invalid '+k)
    return kind

def analyze(data,options=None):
    """Use a shared independent unit axis. Missing channels remain non-identifiable."""
    d=data;opt=dict(options or {})
    if set(opt)-{'alpha','function'}:raise ValueError('unknown axes option')
    alpha=_number(dict(alpha=opt.get('alpha',.05)),'alpha',True)
    if not .00001<=alpha<.5:raise ValueError('invalid alpha')
    if 'unit_ids' not in d or np.asarray(d['unit_ids']).ndim!=1 or not len(d['unit_ids']):
        raise ValueError('nonempty unit_ids required')
    n=len(d['unit_ids']);_ids(d,'unit_ids',n)
    # Fixed multiplicity budget; removing an endpoint cannot make others pass.
    level=alpha/3
    S=structure(d,n,level)
    F=_missing('external_output_required')
    proxy=None
    kind=_kind(d,'output_kind')
    if {'reference_output','test_output'}<=d.keys():
        fopts=dict(opt.get('function',{}))
        if 'alpha' in fopts:raise ValueError('alpha is shared across axes')
        raw=function.analyze(dict(d,independent_units=_flag(d,'independent_units')),dict(fopts,alpha=level))
        if kind!='functional':
            proxy=raw;F=_missing('readout_is_not_verified_function')
        elif 'systematic_error' not in d:
            F=dict(raw,decision='undetermined',reason='uncalibrated_bias')
        else:F=raw
    R=reserve(d,n,level)
    R['kind']=_kind(d,'recovery_kind')
    if R['kind']=='unspecified' and R['decision']!='not_identifiable':
        R.update(decision='undetermined',reason='unknown_recovery_readout')
    return dict(analysis='axes',version=__version__,n=n,alpha=alpha,alpha_per_axis=level,
                structure=S,function=F,output_kind=kind,proxy=proxy,reserve=R,
                decisions=[v['decision'] for v in (S,F,R)],
                scope='Inference conditional on fixed design, calibrated bias and independent units. t intervals are approximate.')

REASONS=dict(minority_screen_only='個体別の探索候補。独立の誤差校正が必要',independent_units_required='独立な個体の測定であるという宣言がない',independent_replicates_required='同じものを独立に2回以上測っていない',
    uncalibrated_bias='系統誤差の上限も、反応しないはずの項目（陰性対照）もない',missing_margin='許容幅が決められていない',
    weak_reference_or_inconsistent='もとの値が弱く、比を取れない',weak_initial='1回目の負荷で十分に動いていない',weak_second='2回目の負荷で十分に動いていない',
    no_index_return='1回目から戻っていない',uncertain_index_return='1回目に戻ったかが決まらない',uncertain_second='2回目に戻ったかが決まらない',
    unmatched_start_or_impact='2回の始まりか動きの大きさがそろわない',some_units_do_not_return='2回目に戻らない個体がある',
    excess_path_burden='戻るまでの道のりが長い',excess_squared_burden='戻るまでの道のりが長い',path_uncertain='道のりが決まらない',burden_uncertain='道のりが決まらない',
    unknown_recovery_readout='何を測ったかの指定がない',alignment_required='行と列の対応が決まっていない',external_output_required='機能を直接測った値がない',
    repeat_release_and_matched_sham_required='解除つきの2回の負荷と、対応する無負荷がない',two_episodes_required='負荷が1回しかない',
    independent_pairs_required='対応のある独立な個体が足りない',margin_required='許容幅が決められていない')
LAYER=dict(signed='符号付きの直接対応',relation='関係（行どうし）',carriers='列どうしの幾何',correspondence='対応（両者のつなぎ方と符号）',log_amplitude='大きさ（対数の差）')
STATE=dict(kept='同じ',left='違う',undetermined='保留')

def render(result):
    from .report import _CSS,_h,_p,_table
    labels=dict(same_within_margin='許容範囲内で一致',different='差あり',not_identifiable='識別に必要な観測なし',
                undetermined='保留',equivalent='範囲内で同値',retained='維持',lost='低下',lost_in_some='個体別の低下候補')
    whole=result['analysis']=='axes'
    if whole:
        items=[('構造',result['structure']),('機能',result['function']),('再負荷後の復元',result['reserve'])]
        if result['proxy']:items.append(('参考（代替指標）',result['proxy']))
    else:items=[('入力された出力',result)]
    kind=result['structure'].get('kind') if whole else None
    cards=[(k,labels[v['decision']],REASONS.get(v.get('reason'),v.get('reason') or '')) for k,v in items]
    if kind:cards.insert(1,('構造の変化の種類',kind['label'],''))
    body='<div class="cards">'+''.join(f'<div class="card"><span>{escape(a)}</span><b>{escape(b)}</b><span>{escape(c)}</span></div>' for a,b,c in cards)+'</div>'
    if kind:
        f=lambda v:'—' if v is None else f'{v:.2f}'
        rows=[(LAYER[k],f(v['value']),'—' if v['interval'] is None else f"{v['interval'][0]:.2f} 〜 {v['interval'][1]:.2f}",STATE[kind['state']['amplitude' if k=='log_amplitude' else k]]) for k,v in kind['layers'].items()]
        body+=_h('何が変わり、何が残ったか')+_table(['層','値','範囲','判定'],rows)+_p('行と列の幾何は 1 が同じ、0 が直交。対応は 1 が同じ、−1 が反転。大きさは 0 が同じ。')
    units=result['reserve'].get('units') if whole else None
    if units and units['status']=='read':
        body+=_h('個体ごとの探索')+_table(['低下候補','維持候補','決まらない'],[(units['lost'],units['retained'],units['unresolved'])])
        body+=_p('探索では出力の列を独立標本とせず、2回の開始条件・負荷・初回の戻りと差の大きさも確認する。候補数から有病率は推定できない。')
        if units['certified']:
            v=units['certified']
            body+=_p(f"指定した同時誤差上限の下で低下 {v['lost']}、維持 {v['retained']}、保留 {v['unresolved']}。")
    source=result['reserve'].get('bias_source') if whole else None
    if source=='negative_controls':body+=_p(f"系統誤差の上限 {result['reserve']['bias_bound']:.3f} は、反応しないはずの項目から見積もった。目的の項目の誤差がこれより大きければ、判定は成り立たない。")
    raw=escape(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return ('<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>crNMF 測定結果</title><style>{_CSS}</style><main><header><small>crNMF {escape(__version__)}</small><h1>構造、機能、復元を別々に読む</h1></header>'
            '<p>判定は、与えられた座標、出力、負荷、観測期限に限る。すべての方向の能力や因果は示さない。</p>'
            +body+f'<details><summary>数値と判定の根拠</summary><pre>{raw}</pre></details></main></html>')
