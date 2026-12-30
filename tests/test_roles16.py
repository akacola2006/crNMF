import unittest as ut
import numpy as np
from scipy.optimize import lsq_linear
from crnmf import roles
import json

class TestFour(ut.TestCase):
    def setUp(self):
        v=np.array([[1,-1,0,0],[0,0,1,-1.]],float).T
        x=np.repeat(v,2,axis=1)
        self.d=dict(activities=np.tile(2+x,(12,6,1,1)),aligned=True,unit_ids=np.arange(12),
                    row_ids=list('ABCD'),carrier_ids=list('abcd'),times=np.arange(6),
                    independent_units=True,caps=1.)
        self.cfg=dict(axis='time',max_gap=1)
    def r(self,**kw):
        return roles.analyze(dict(self.d,**kw),self.cfg)
    def test_dual_against_scipy(self):
        rng=np.random.default_rng(234)
        for p,d in [(3,10),(9,3),(5,5),(8,8)]:
            a=rng.normal(size=(p,d))
            if p==5:a[-1]=a[0]
            cap=rng.random(p)*2
            f=np.eye(p)
            f[-1,-2]=1
            l,h,m=roles.capacity_bounds((a@a.T)[None],cap[None],f,220)
            self.assertTrue(np.all((m>=0)&(m<=cap*(1-f))))
            for i,b in enumerate(f):
                ix=b==0
                sol=lsq_linear(a[ix].T,b@a,bounds=(0,cap[ix]),method='bvls')
                exact=np.linalg.norm(sol.fun)/np.linalg.norm(a.sum(0))
                self.assertLessEqual(l[0,i],exact+1e-7)
                self.assertLessEqual(exact,h[0,i]+1e-7)
                self.assertAlmostEqual(h[0,i],np.linalg.norm((b-m[0,i])@a)/np.linalg.norm(a.sum(0)),places=6)
    def test_same_geometry_different_caps(self):
        cap=np.ones((12,6,4))
        cap[:,3:]=0
        r=self.r(caps=cap)
        self.assertEqual(r['model']['status'],'candidate')
        self.assertAlmostEqual(r['metrics']['model_jump']['value'][1],.5/np.sqrt(2))
        for k in ('turnover','relation_distance','role_distance'):
            self.assertEqual(r['metrics'][k]['states'][-1],'within')
        self.assertEqual(self.r(caps=cap,caps_upper=1.)['model']['status'],'inconclusive')
    def test_scale_check(self):
        self.d['activities'][:,3:,:,0]*=3
        r=self.r()
        self.assertLess(r['equal_scale_check']['loss_upper'][-1],1e-6)
        self.assertGreater(r['metrics']['model_loss']['value'][-1],.5)
        self.assertAlmostEqual(sum(v[-1] for v in r['role_energy'].values()),r['metrics']['role_distance']['value'][-1]**2)
    def test_unmeasured(self):
        self.d.pop('caps')
        r=self.r()
        self.assertEqual([r[k]['status'] for k in ['model','observed']],['not_measured']*2)
    def test_matched_observations(self):
        z=np.zeros((12,6,4))
        z[:,3:,2]=.6
        with self.assertRaises(ValueError): self.r(observed_loss=z)
        r=self.r(observed_loss=z,matched_challenges=True)
        self.assertEqual(r['observed']['status'],'candidate')
        self.assertEqual(r['model']['status'],'inconclusive')
    def test_orientation(self):
        self.d['activities'][:,3:]=4-self.d['activities'][:,3:]
        b=self.r()['metrics']
        self.assertAlmostEqual(b['signed']['value'][-1],-1)
        self.assertEqual(b['role_distance']['states'][-1],'beyond')
        self.assertEqual(b['turnover']['states'][-1],'within')
    def test_disjoint_undefined(self):
        x=self.d['activities']
        x[:,:3,:,[1,3]]=2
        x[:,3:,:,[0,2]]=2
        self.cfg['retain_units']=True
        r=self.r()
        json.dumps(r,allow_nan=False)
        b=r['metrics']
        self.assertIsNone(b['role_distance']['value'][-1])
        self.assertEqual(b['turnover']['states'][-1],'beyond')
        self.assertEqual(b['relation_distance']['states'][-1],'within')
    def test_grouped_loss_and_external_outputs(self):
        self.assertAlmostEqual(self.r(failures=[[1,1,0,0]])['metrics']['model_loss']['value'][0],2**-.5)
        r=self.r(atoms=np.tile(np.eye(4),(12,6,1,1)))
        self.assertAlmostEqual(r['metrics']['model_loss']['value'][0],.5)
    def test_bad_inputs(self):
        for kw in [dict(row_ids=[1]*4),dict(aligned=False),dict(caps=-1.),dict(caps_upper=.5),
                   dict(activities=np.ones((12,6,4,4))),dict(times=[1]*6)]:
            with self.assertRaises(ValueError): self.r(**kw)
    def test_forbidden_time_claim(self):
        self.assertEqual(roles.analyze(self.d)['model']['status'],'no_localization')
        self.assertEqual(self.r(independent_units=False)['model']['status'],'not_estimable')
    def test_irregular_linear(self):
        times=np.array([0,1,3,6,7,11])
        curve=roles._curve(dict(model_lo=times[None,:]*.1,model_hi=times[None,:]*.1),self.cfg,times)
        self.assertTrue(np.allclose(curve['model_sharp'][0],0))
    def test_paired_bootstrap(self):
        x=np.random.default_rng(3).random((1,6,12,4))
        self.cfg['resamples']=199
        d=dict(activities=x,unit_ids=[1],row_ids=np.arange(12))
        with self.assertRaises(ValueError): self.r(**d)
        a=self.r(**d,independent_rows=True)
        self.assertEqual(a['method'],'paired_row_bootstrap_max')
    def test_cooccurrence(self):
        c=np.ones((12,6,4))
        c[:6,3:]=0
        self.d['activities'][:6,3:,:,[2,3]]=2
        r=self.r(caps=c)
        self.assertEqual(r['model']['within_unit_screen'][1]['count'],0)
    def test_concentration_alone_is_no_boundary(self):
        x=self.d['activities']-2
        x[:,3:]*=np.sqrt([1.8,.2,1.8,.2])
        r=self.r(activities=2+x,caps=0.)
        self.assertEqual(r['model']['status'],'concentration_only')
        self.assertGreater(r['model']['windows'][1]['why']['concentration_rise']['lo'],.2)
        self.assertLess(max(map(abs,r['made_up']['value'])),1e-9)
