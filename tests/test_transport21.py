import unittest, json,tempfile
import numpy as np
from pathlib import Path
from crnmf import simfind,transport as t,parallel21,readback21,cli,find

class TestLocked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d,_=simfind.world(1211,donors=90,groups=4,genes=1600,size=.5,carriers=120,same=False)
        ids=t.index(d)
        cls.all=d;cls.train=t.subset(d,ids[:50]);cls.test=t.subset(d,ids[50:])
        cls.fit=dict(relations=3,panels=2,carriers=30)
        cls.r,cls.m=t.transfer(cls.train,cls.test,fit_options=cls.fit,detail=[1],B=30)

    def test_cross_data(self):
        self.assertTrue(any(q['relation_status']=='supported' for q in self.r['axes']))
        self.assertEqual(self.r['family'],24)
        self.assertEqual(self.r['subjects'],40)
        self.assertTrue(self.r['axes'][0]['exchange']['eligible']>0)

    def test_private(self):
        for v in [self.r,self.m]:
            text=json.dumps(v,allow_nan=False)
            self.assertTrue(all('"'+s+'"' not in text for s in t.index(self.all)))
    def test_duplicate(self):
        with self.assertRaises(ValueError):t.transfer(self.all,self.test)
    def test_disjoint(self):
        for a in self.m['axes']:
            z=[k for p in a['groups'].values() for q in p if q for side in q['sides'] for k,_ in side]
            self.assertTrue(z);self.assertEqual(len(z),len(set(z)))
    def test_project_one(self):
        ids,w,_=t.project(self.m,self.test)
        y=t.subset(self.test,ids[6:7])
        _,v,_=t.project(self.m,y)
        np.testing.assert_allclose(w[6],v[0],atol=1.e-11)
    def test_permuted_genes(self):
        d=dict(self.test)
        for key in ('tables','features'):d[key]={g:np.flip(x,axis=-1) for g,x in d[key].items()}
        np.testing.assert_allclose(t.project(self.m,self.test)[1],t.project(self.m,d)[1],atol=1.e-12)
    def test_missing(self):
        d=dict(self.test)
        d['features']={g:np.char.add('u',x) for g,x in d['features'].items()}
        r=t.evaluate(self.m,d,detail=[1],B=0)
        self.assertTrue(all(v['mean_r'] is None for v in r['axes']))
        self.assertEqual(r['axes'][0]['exchange']['eligible'],0)
        json.dumps(r,allow_nan=False)
    def test_49(self):
        rng=np.random.default_rng(34)
        s=rng.normal(size=50)
        X=np.outer(s,rng.normal(size=49))
        r=find._parts([X,X],[np.ones(49)]*2,[np.arange(49)]*2,np.c_[s,s],np.ones(2),np.ones(2,bool),10,rng)
        self.assertEqual(r[0]['kind'],'unread')
    def test_null_anchor(self):
        d=t.subset(self.all,t.index(self.all))
        for k in d:
            d[k]={g:v for g,v in d[k].items() if g in ['group0','group1']}
        v=t.holdout(d,fit_options=self.fit,detail=[1])[0]
        self.assertEqual(v['axes'][0]['exchange']['eligible'],0)
    def test_components(self):
        d=dict(self.test);ids=t.index(d)
        d['blocks']={s:i//4 for i,s in enumerate(ids)}
        d['case']={s:bool(i>=20) for i,s in enumerate(ids)}
        q=t.evaluate(self.m,d,axes=[1],detail=[1],B=40)
        self.assertEqual(q['components'],10)
        self.assertEqual(q['axes'][0]['level']['status'],'hold')
        self.assertEqual(q['axes'][0]['relation_status'],'descriptive')
    def test_new_latent(self):
        rng=np.random.default_rng(751)
        x=np.repeat(rng.normal(size=(300,1,2)),4,axis=1)+rng.normal(scale=.1,size=(300,4,2))
        r=parallel21.together(x,[np.ones((300,1))]*4,np.ones(4),None,None,B=0)
        self.assertTrue(min(r['means'])>.95)
        self.assertLess(abs(r['cross_panel'][0][1]),.15)
    def test_shared_latent(self):
        rng=np.random.default_rng(751)
        x=rng.normal(size=(300,1,1))+rng.normal(scale=.1,size=(300,4,2))
        r=parallel21.together(x,[np.ones((300,1))]*4,np.ones(4),None,None,B=0)
        self.assertGreater(min(map(min,r['cross_panel'])),.96)
    def test_press(self):
        rng=np.random.default_rng(69)
        y=rng.normal(size=(15,5));x=rng.normal(size=y.shape);q=np.c_[np.ones(15),rng.normal(size=15)]
        expected=[]
        for j in range(5):
            scores=[]
            for z,l in [(q,np.zeros(2)),(np.c_[q,np.delete(x,j,1)],np.array([0,0,4,4,4,4]))]:
                error=[]
                for i in range(15):
                    k=np.arange(15)!=i
                    b=np.linalg.solve(z[k].T@z[k]+np.diag(l),z[k].T@y[k,j])
                    error.append((y[i,j]-z[i]@b)**2)
                scores.append(sum(error))
            expected.append(scores[1]/scores[0])
        np.testing.assert_allclose(expected,readback21._loss(y,x,q,4),atol=1.e-10)
    def test_supply_identity(self):
        x=np.random.default_rng(0).normal(size=(24,6))
        v,_=readback21.crossing(x,x,np.empty((24,0)),1.)
        np.testing.assert_allclose(v,[1,1,0,0,0,0,0],atol=1e-10)
    def test_cli(self):
        with tempfile.TemporaryDirectory() as x:
            p=Path(x)
            for k,d in [('a',self.train),('b',self.test)]:
                kw={'groups':list(d['tables'])}
                for key in d:
                    for g,v in d[key].items():
                        kw[('counts' if key=='tables' else key)+'__'+g]=v
                np.savez(p/(k+'.npz'),**kw)
            (p/'s.json').write_text(json.dumps(dict(fit_options=self.fit,detail=[1],B=10)))
            cli.main(['transfer',str(p/'a.npz'),'--target',str(p/'b.npz'),'--out',str(p/'res'),'--settings',str(p/'s.json')])
            cli.main(['apply',str(p/'b.npz'),'--model',str(p/'res/model.json'),'--independent','--out',str(p/'external')])
            a=json.loads((p/'res/result.json').read_text('utf8'))
            b=json.loads((p/'external/result.json').read_text('utf8'))
            self.assertEqual(a['axes'][0]['mean_r'],b['axes'][0]['mean_r'])
if __name__=='__main__':unittest.main()

class TestScale(unittest.TestCase):
    def test_scale_invariant(self):
        rng=np.random.default_rng(765)
        x=rng.normal(size=(22,8))
        y=rng.normal(size=(22,8))
        q=rng.normal(size=(22,1))
        a=readback21.standardized_crossing(x,y,q)
        b=readback21.standardized_crossing(x,y*np.geomspace(.1,10,8),q)
        np.testing.assert_allclose(a,b,atol=1.e-10)
    def test_explicit_scaled_ridge(self):
        rng=np.random.default_rng(22)
        x,y,z=rng.normal(size=(3,18,5))
        Q=np.c_[np.ones(18),z[:,0]]
        q=readback21.standardized_crossing(x,y,Q[:,1:],5.)
        for j in range(5):
            num=den=0.
            for k in range(len(x)):
                t=np.arange(len(x))!=k
                X=np.delete(y,j,axis=1)
                a=x[:,j]-Q@np.linalg.lstsq(Q[t],x[t,j],rcond=None)[0]
                X=X-Q@np.linalg.lstsq(Q[t],X[t],rcond=None)[0]
                X/=X[t].std(0)
                b=np.linalg.solve(X[t].T@X[t]+5*np.eye(4),X[t].T@a[t])
                num+=(a[k]-X[k]@b)**2;den+=a[k]**2
            self.assertAlmostEqual(num/den,q[0,1,j],places=9)
    def test_no_reserve_from_readback(self):
        r=readback21.analyze(np.random.default_rng(13).normal(size=(2,15,4)))
        self.assertEqual(r['biological_reserve'],'not_measured')
