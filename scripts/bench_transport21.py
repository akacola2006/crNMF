"""End-to-end train/held-out benchmark. All axes searched. CPU only."""
import os,sys,json
from pathlib import Path
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
import numpy as np
from multiprocessing import Pool
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from crnmf import transport as t,simfind

def one(task):
    seed,mode=task
    def world(null):
        return simfind.world(seed+61358,donors=100,groups=4,genes=1600,carriers=110,
                             size=.42 if mode!='weak' else .17,noise=.36,private=.4,genotype=.28,
                             leak=.025,depth=350000,null=null,same=False)[0]
    d=world(mode=='null')
    ids=t.index(d);train=t.subset(d,ids[:55]);test=t.subset(d,ids[55:])
    if mode=='shuffled':
        rng=np.random.default_rng(seed+718)
        for g in test['tables']:
            j=rng.permutation(45)
            for k in ['tables','covariates']:test[k][g]=test[k][g][j]
    q,m=t.transfer(train,test,fit_options=dict(relations=4,panels=2,carriers=35),B=0)
    hit=[];found=0;reserve=0
    for a in q['axes']:
        on=[i for i,row in enumerate(a['groups']) if row['panels'][0]['screen']]
        if len(on)>=2:found+=1
        if on==[0,1,2]:
            hit.append(a['id'])
            reserve+=int(all(h['qualified_count']==2 for h in a['groups'][:3]))
    return dict(seed=seed,mode=mode,any_relation=bool(found),exact_three=bool(hit),two_panels=bool(reserve))

if __name__=='__main__':
    path=root/'validation/transport21.json'
    runs=int(sys.argv[1]) if len(sys.argv)>1 else 100
    modes=['null','weak','strong','shuffled']
    with Pool(3) as pool:
        rows=list(pool.imap(one,[(s,k) for k in modes for s in range(runs)],chunksize=2))
    counts={k:{key:sum(r[key] for r in rows if r['mode']==k) for key in ['any_relation','exact_three','two_panels']} for k in modes}
    print(counts)
    (Path(__file__).resolve().parents[1] / "validation").mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(repetitions_per_condition=runs,counts=counts,replicates=rows),indent=1),'utf8')
