"""python scripts/quickstart21.py NEW_DIRECTORY   (generated data only)"""
import sys,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from crnmf import simfind,transport as t,cli
from bench_reserve21 import fixture
def demo(out):
    out.mkdir(parents=True,exist_ok=False)
    d,_=simfind.world(1211,donors=90,groups=4,genes=1600,size=.5,carriers=120,same=False)
    for key,w in [('train',t.index(d)[:50]),('test',t.index(d)[50:])]:
        data=t.subset(d,w)
        kw={'groups':list(data['tables'])}
        for k in ('samples','features','tables','covariates'):
            for g,a in data[k].items():kw[('counts' if k=='tables' else k)+'__'+g]=a
        np.savez_compressed(out/(key+'.npz'),**kw)
    (out/'options.json').write_text(json.dumps(dict(fit_options=dict(relations=3,carriers=30,panels=2),detail=[1],support=True,B=300)),'utf8')
    cli.main(['transfer',str(out/'train.npz'),'--target',str(out/'test.npz'),'--settings',str(out/'options.json'),'--out',str(out/'discovery')])
    (out/'roles.json').write_text(json.dumps(dict(axis='time',max_gap=1.)),'utf8')
    for k in ('pool','demand','concentration'):
        np.savez_compressed(out/(k+'.npz'),**fixture(k))
        cli.main(['roles',str(out/(k+'.npz')),'--settings',str(out/'roles.json'),'--out',str(out/k)])
    rng=np.random.default_rng(24)
    x=rng.normal(size=(1,30,1))+rng.normal(size=(4,30,12))*.25
    np.savez_compressed(out/'series.npz',x=x,unit_ids=np.arange(30))
    cli.main(['readback',str(out/'series.npz'),'--out',str(out/'longitudinal')])
if __name__=='__main__':demo(Path(sys.argv[1]))
