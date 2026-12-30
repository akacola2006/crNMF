"""Sensitivity analyses of frozen temporal motifs. Never tune thresholds on the reruns."""
import numpy as np

def remove_qc(x,qc):
    x,q=np.asarray(x,float),np.asarray(qc,float)
    if q.ndim==x.ndim-1:q=q[...,None]
    if q.shape[:-1]!=x.shape[:-1] or not np.isfinite(q).all():
        raise ValueError("qc must match units x time x anchors, optionally with a final covariate axis")
    z=q-q.mean(0,keepdims=True)
    reg=z.reshape(-1,z.shape[-1])
    residual=(x-x.mean(0)).reshape(-1,x.shape[-1])
    if np.linalg.matrix_rank(reg)>=reg.shape[0]-x.shape[1]:
        raise ValueError("QC adjustment leaves no residual degrees of freedom")
    return x-(reg@(np.linalg.pinv(reg)@residual)).reshape(x.shape)

def audit(data,options):
    from .temporal import analyze
    p=dict(options)
    for k in ('anchors','discovery','unit_ids','feature_names'):
        if k in data:p[k]=data[k]
    times=data['times'];x=np.asarray(data['frames'],float)
    if x.ndim not in [3,4]:raise ValueError('frames: [time, anchor, feature] or [unit, time, anchor, feature]')
    r=analyze(x,times,**p)
    a,b,c=r['indices']
    locked={**p,'triplet':[a,b,c],'top':0}
    locked.pop('feature_names',None)
    verdict=lambda v:(v['discovery']['returns']>0 if v['status']=='descriptive' else v['status']=='replicated_shape_pattern')
    tests={}
    for label in sorted(data):
        if not label.startswith('view_') and label!='qc':continue
        if label=='qc':
            if not p.get('aligned_features',True):raise ValueError("QC regression requires matched features")
            v=remove_qc(x,data['qc']) if x.ndim==3 else np.stack([remove_qc(u,q) for u,q in zip(x,data['qc'],strict=True)])
        else:v=np.asarray(data[label],float)
        if v.shape[:-1]!=x.shape[:-1]:raise ValueError('each view must share the units, times and anchors')
        z=analyze(v,times,**locked)
        tests[label]=dict(passes=verdict(z),summary=z['evaluation'] or z['discovery'],
                          from_start=z['median_distance'][a])
    r['stress_checks']=tests
    r['stress_status']=('not_checked' if not tests else
                        'sensitive' if any(t['passes']!=verdict(r) for t in tests.values()) else
                        'concordant')
    if r['stress_status']=='sensitive' and r['status']=='replicated_shape_pattern':
        r['status']='sensitive'
    return r
