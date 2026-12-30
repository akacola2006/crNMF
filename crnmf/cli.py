"""File-oriented interface. All results are written to a new directory."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from . import __version__,core,temporal,pooling,capacity,report,demo

def _read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))

def _load(path,config):
    if path.suffix.lower()=='.h5ad':
        from .h5 import load
        if config is None:raise ValueError('H5AD requires --config')
        return load(path,_read(config))
    if path.suffix.lower()!='.npz':raise ValueError('expected .npz or .h5ad')
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def _write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def save(out,result,model=None):
    from .time_report import render as time_render
    from .grid_report import render as grid_render
    from .return_report import render as ret_render
    from .axes import render as axes_render
    from .specific_report import render as specific_render
    from .roles import render as roles_render
    from .find_report import render as find_render
    from .view21 import render as render21
    page={'readback':render21,'transfer':render21,'find':find_render,'confirm':find_render,"roles":roles_render,'axes':axes_render,'specific':specific_render,'function':axes_render,'recovery':ret_render,'probes':ret_render,'temporal':time_render,'grid':grid_render}.get(result.get('analysis'),report.render)(result)
    out.mkdir(exist_ok=False,parents=True)
    _write(out/'result.json',result)
    (out/'report.html').write_text(page,encoding='utf8')
    if model is not None:_write(out/'model.json',model)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    _write(out/'manifest.json',dict(version=__version__,outputs=hashes))
    print(out/'report.html')

def _groups(path,config):
    """Tables of several groups: NPZ with groups, counts__G, samples__G, features__G, optional covariates__G, case_samples, case;
    or H5AD, whose nuclei are summed per sample and group (settings as for the other commands: donor, kind, kind_map, feature, covariates, group, case, control, require)."""
    if path.suffix.lower()=='.h5ad':
        from .find import bulk_h5ad
        if config is None:raise ValueError('H5AD requires --config with donor and kind')
        return bulk_h5ad(path,**_read(config))
    if path.suffix.lower()!='.npz':raise ValueError('expected .npz or .h5ad')
    with np.load(path,allow_pickle=False) as z:
        G=[str(g) for g in z['groups']]
        d={k:{g:z[n+'__'+g] for g in G} for k,n in [('tables','counts'),('samples','samples'),('features','features')]}
        d['covariates']={g:z['covariates__'+g] for g in G if 'covariates__'+g in z.files}
        if len(set(G))!=len(G):raise ValueError('duplicate group')
        for name in ['case','blocks']:
            if name not in z.files:continue
            ids=list(map(str,z['case_samples' if name=='case' else 'block_samples']))
            val=z[name]
            if len(ids)!=len(set(ids)) or len(ids)!=len(val):raise ValueError('duplicate or missing labels')
            if name=='case' and (val.ndim!=1 or not np.isin(val,[0,1]).all()):raise ValueError('use 0/1 labels')
            d[name]={s:bool(c) if name=='case' else c for s,c in zip(ids,val)}
    return d

def datajob(a,settings):
    cfg=a.config
    if a.command=='readback':
        from .readback21 import analyze as paired_prediction
        d=_load(a.input,cfg)
        if not {'x','unit_ids'}<=d.keys():raise ValueError('need x and unit_ids')
        u=d['unit_ids']
        if u.ndim!=1 or len(set(u))!=len(u) or d['x'].ndim!=3 or len(u)!=d['x'].shape[1]:
            raise ValueError('need one aligned unique unit id per donor')
        r=paired_prediction(d['x'],d.get('quality'),**settings)
        r.update(analysis='readback',version=__version__)
        return r,None
    if a.command in ('transfer','apply','holdout'):
        from . import transport as trans
        source=_groups(a.input,cfg)
        if a.command=='holdout':return trans.holdout(source,**settings)
        if a.command=='transfer':return trans.transfer(source,_groups(a.target,a.target_config),**settings)
        m=_read(a.model)
        if m.get('analysis')!='frozen21':raise ValueError('apply requires a 2.1 frozen model')
        if not a.independent and not settings.get('paired'):raise ValueError('verify source independence or set paired=true')
        return trans.evaluate(m,source,**settings),None
    if a.command in ('find','confirm'):
        from . import find
        d=_groups(a.input,cfg)
        if a.command=='find':
            if 'blocks' in d:raise ValueError('use holdout with block-aware partition for clustered samples')
            return find.analyze(options=settings,**d),None
        m=_read(a.model)
        if m.get('analysis')!='find':raise ValueError('--model must be the result.json of find')
        return find.confirm(m,options=settings,**d),None
    d=_load(a.input,cfg)
    cmd=a.command
    if cmd=='auto':
        cmd=("roles" if "activities" in d else 'specific' if {'anchor','target'}<=d.keys() else 'axes' if set(d)&{'reference_frames','reference_output','trials'} else 'probes' if 'pulses' in d else 'recovery' if 'frames' in d and
             (d['frames'].ndim==5 or 'sham' in d or 'matrix_error' in d)
             else 'trajectory' if 'frames' in d else 'analyze')
    if cmd=="roles":
        from . import roles
        return roles.analyze(d,settings),None
    if cmd=='specific':
        from . import specific
        return specific.analyze(d,settings),None
    if cmd in ('axes','function'):
        from . import axes,function
        return (axes if cmd=='axes' else function).analyze(d,settings),None
    if cmd in ('recovery','probes'):
        from . import recovery,probes
        return (recovery if cmd=='recovery' else probes).analyze(d,settings),None
    if cmd in ('trajectory','shape'):
        if not {'times','frames'}<=d.keys():raise ValueError(cmd+' needs frames and times')
        if cmd=='trajectory':
            from .grid import analyze
            return analyze(d,settings),None
        from .stress import audit
        return audit(d,settings),None
    if cmd=='evaluate':
        m=_read(a.model)
        return core.evaluate(m,d,external=True),None
    if cmd=='budget':
        from . import legacy
        from scipy.sparse import issparse
        allowed={'k','seed','n_perm','restarts','mode','splits'}
        if settings.keys()-allowed:raise ValueError('unknown budget option')
        ref=core.reference(d,settings.get('seed',0))
        x=d['X']
        if x.shape[0]*x.shape[1]>60000000:
            raise ValueError('budget needs a preselected matrix <=60 million entries; use NPZ')
        return legacy.run(x.toarray() if issparse(x) else x,d['donor'],d['kind'],
                          np.asarray(d['case'],bool),ref,**settings),None
    kw={}
    if getattr(a,'panels',None):kw['panels']=_read(a.panels)
    if getattr(a,'quad',None):kw['quad']=a.quad
    m=core.fit(d,settings,**kw)
    if cmd=='fit':
        return dict(analysis='training',version=__version__,quad=m['quad'],ref_complete=m['ref_complete'],
                    reference_log=m['reference_log'],note='Model only. Evaluate with independent donors.'),m
    return core.evaluate(m,d),m

def main(argv=None):
    parser=argparse.ArgumentParser(prog='crnmf',description='crNMF 2.1 | transfer, holdout, apply, find (relations shared by groups, whatever carries them), confirm (in another cohort), roles (four axes), axes (kind of change, function, reserve), specific (is a coupling special to a gene set), function, observed return (recovery), untested directions (probes), geometry, mixture and capacity')
    parser.add_argument('--version',action='version',version=__version__)
    actions=parser.add_subparsers(dest='command',required=True)
    for cmd in ['demo','readback','transfer','holdout','apply','find','confirm','roles','axes','specific','function','recovery','probes','auto','analyze','fit','evaluate','trajectory','shape','budget','mix','capacity']:
        sub=actions.add_parser(cmd)
        if cmd!='demo':sub.add_argument('input',type=Path)
        sub.add_argument('--out',required=True,type=Path,help='New output directory')
        if cmd not in ('demo','mix','capacity'):
            sub.add_argument('--config',type=Path,help='H5AD column map, JSON')
            if cmd!='evaluate':sub.add_argument('--settings',type=Path,help='Analysis options, JSON')
            if cmd=='transfer':
                sub.add_argument('--target',required=True,type=Path)
                sub.add_argument('--target-config',type=Path)
            if cmd=='apply':sub.add_argument('--independent',action='store_true')
            if cmd in ('evaluate','confirm','apply'):sub.add_argument('--model',required=True,type=Path)
            if cmd in ('analyze','auto','fit'):
                sub.add_argument('--panels',type=Path,help='Disjoint feature lists, JSON')
                sub.add_argument('--quad',nargs=4,type=int,help='Zero-based program indices')
    a=parser.parse_args(argv)
    try:
        if a.out.exists():raise ValueError('output already exists. Use a new directory')
        if a.command=='demo':
            a.out.mkdir(parents=True)
            from . import challenge_demo,recovery,probes
            from . import sim15,axes,specific,find,simfind
            world,_=simfind.world(1,donors=48,groups=4,genes=1200,carriers=90,size=.5,depth=2e5)
            pack={'groups':list(world['tables'])}
            for g in pack['groups']:
                pack.update({'counts__'+g:world['tables'][g].astype(np.uint32),'samples__'+g:world['samples'][g],'features__'+g:world['features'][g],'covariates__'+g:world['covariates'][g]})
            np.savez_compressed(a.out/'groups.npz',**pack)
            save(a.out/'find',find.analyze(**world))
            world=sim15.axes(0,'carried_over',failing=.1)
            np.savez_compressed(a.out/'axes.npz',**world)
            save(a.out/'axes',axes.analyze(world))
            world=sim15.nuclei(0,'shared')
            np.savez_compressed(a.out/'nuclei.npz',**dict(world,X=world['X'].astype(np.uint16)))
            save(a.out/'specific',specific.analyze(world))
            trial=challenge_demo.panel(6,mode='loss')
            np.savez_compressed(a.out/'trial.npz',**trial)
            save(a.out/'recovery',recovery.analyze(trial))
            probe=dict(pulses=[[1.,0.]],residuals=[[.1]])
            spec=dict(norm_bound=1.,limit=.25)
            np.savez_compressed(a.out/'pulses.npz',**probe)
            _write(a.out/'probe_settings.json',spec)
            save(a.out/'probes',probes.analyze(probe,spec))
            t=demo.series();d=demo.scores()
            np.savez_compressed(a.out/'series.npz',**t)
            np.savez_compressed(a.out/'data.npz',**d)
            from . import grid
            g=demo.nine()
            np.savez_compressed(a.out/'nine.npz',**g)
            save(a.out/'grid',grid.analyze(g))
            save(a.out/'shape',temporal.analyze(t['frames'],t['times'],unit_ids=t['unit_ids']))
            m,r=core.analyze(d,quad=[0,1,2,3])
            save(a.out/'relations',r,m)
            save(a.out/'mix',pooling.analyze(dict(moments=[[9,9,9,9],[16,4,8,8]],weights=[1,0])))
            return 0
        if a.command in ('mix','capacity'):
            spec=_read(a.input)
            save(a.out,capacity.analyze(spec) if a.command=='capacity' else pooling.analyze(spec))
        else:
            s=_read(a.settings) if getattr(a,'settings',None) else {}
            r,m=datajob(a,s)
            save(a.out,r,m)
    except (OSError,ValueError,KeyError,TypeError,ImportError,RuntimeError,OverflowError) as e:
        parser.error(str(e))
    return 0
