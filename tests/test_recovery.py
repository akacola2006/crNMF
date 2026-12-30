import unittest
import numpy as np
from crnmf.recovery import analyze
from crnmf.guards import radii
from crnmf.challenge_demo import panel
from crnmf.dual import Blind
from crnmf.return_report import render

class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.d=panel(5,1742,'loss',noise=.04)
    def test_not_equivalent(self):
        a=self.d
        b=panel(5,1742,'stable',noise=.04)
        self.assertTrue(np.array_equal(a['frames'][:,0],b['frames'][:,0]))
        for d,label in [(a,'failed_on_tested_load'),(b,'retained_on_tested_loads')]:
            out=analyze(dict(d,matrix_error=.0001))
            self.assertIn(label,out['certificate']['counts'])
            self.assertIn('初回',render(out))
    def test_no_envelope(self):
        self.assertNotIn('failed_on_tested_load',analyze(self.d)['certificate']['counts'])
    def test_big_error(self):
        self.assertEqual(analyze(dict(self.d,matrix_error=1000))['certificate']['counts'],{'undetermined':5})
    def test_pseudoreplicates(self):
        for patch in [dict(unit_ids=[1]*5),dict(episode_ids=[1,1]),
                      dict(frames=np.repeat(self.d['frames'][:,:1],2,axis=1))]:
            with self.assertRaises(ValueError):analyze(dict(self.d,**patch))
    def test_sham(self):
        a=self.d.copy(); a.pop('sham')
        self.assertEqual(analyze(a)['certificate']['counts'],{'not_identifiable':5})
    def test_load(self):
        for patch in [dict(load=['a','b']),dict(released=False)]:
            self.assertEqual(analyze(dict(self.d,**patch))['protocol'],'unverified_repeats')
    def test_initial_displacement(self):
        for mode in ['change','weak','drift','absent']:
            a=analyze(dict(panel(5,1742,mode,noise=.02),matrix_error=.0001))
            self.assertEqual(a['certificate']['counts'],{'undetermined':5})
    def test_nonmonotone(self):
        with self.assertRaises(ValueError):analyze(dict(self.d,times=[0,1,1,2,3]))
    def test_no_correspondence(self):
        a=analyze(dict(self.d,aligned=False))
        self.assertNotIn('coupling',a['summary'])
        self.assertNotIn('carrier',a['summary'])
    def test_external(self):
        y=np.tile([0,1,.5,.1,.01],(5,2,1))[...,None]
        y[:,1,-1]=.9
        r=analyze(dict(self.d,output=y,output_sham=y*0))
        self.assertEqual(r['summary']['output']['repeat']['repeat_failed'],5)
    def test_confirm(self):
        b=panel(5,1742,'stable',noise=.04,replicate=True)
        r=analyze(dict(self.d,confirmation=b['frames'],confirmation_sham=b['sham'],independent_assay=True,matrix_error=0))
        self.assertEqual(r['certificate']['counts'],{'undetermined':5})
        self.assertAlmostEqual(r['detail'][0]['signed_cross_cosine'][0][0],1.)
    def test_signed_cross_products(self):
        from crnmf.recovery import _signed_check
        a=np.random.default_rng(500).normal(size=(1,4,6,40))
        a[:,1]=-a[:,0];a[:,2]=0;a[:,3]=a[:,0]
        self.assertEqual(_signed_check(a,a),[[1.,-1.,None,1.]])
    def test_shift_removal(self):
        t=np.arange(12)/12.
        offset=np.random.default_rng(8).normal(size=self.d['frames'].shape)
        a=analyze(dict(self.d,frames=self.d['frames']+offset,technical_offset=offset,nuisance=t[:,None]))
        b=analyze(dict(self.d,nuisance=t[:,None]))
        self.assertEqual(a['summary'],b['summary'])
    def test_projected_bound(self):
        rng=np.random.default_rng(6883)
        p=Blind(10)
        for _ in range(64):
            x=rng.normal(size=(10,8))
            y=x+.01*rng.normal(size=x.shape)
            v=[p.matrix(a@a.T) for a in [x,y]]
            dist=np.linalg.norm(v[0]/np.linalg.norm(v[0])-v[1]/np.linalg.norm(v[1]))
            self.assertLessEqual(dist,radii(x,p,np.linalg.norm(y-x)))
    def test_signed(self):
        x=np.random.default_rng(880).normal(size=(12,80))
        r=analyze(dict(frames=np.stack([x,-x,x]),times=np.arange(3),aligned=True,row_ids=np.arange(12),feature_ids=np.arange(80)))
        self.assertEqual(r['summary']['coupling']['index'],dict(returned=1))
        self.assertEqual(r['summary']['carrier']['index'],dict(no_departure=1))
        self.assertEqual(r['protocol'],'observed_only')
    def test_missing(self):
        with self.assertRaises(ValueError):analyze(dict(self.d,matrix_error=-1))
        with self.assertRaises(ValueError):analyze(self.d,dict(sustain=5))
        with self.assertRaises(ValueError):analyze(dict(self.d,qc=np.ones(12)))
        with self.assertRaises(ValueError):analyze(dict(self.d,independent_units='no'))
        with self.assertRaises(ValueError):analyze(dict(self.d,feature_ids=[0]*144))
    def test_unknown(self):
        r=analyze(dict(self.d,blocks=np.zeros(144,dtype=int)))
        self.assertEqual(r['summary']['relation']['index'],{'unreadable':5})
    def test_delay(self):
        d=panel(8,731,'delayed',noise=.01)
        self.assertNotIn('repeat_retained',analyze(d,dict(sustain=2))['summary']['relation']['repeat'])
        self.assertIn('repeat_retained',analyze(d)['summary']['relation']['repeat'])
