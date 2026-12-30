import unittest
import numpy as np
from crnmf import programs,axes,direction
from crnmf.sim14 import make

class Extra14(unittest.TestCase):
    def test_project(self):
        m=dict(basis_features=['a','b'],basis=[[.8,.2],[.1,.9]])
        v=programs.project([[.55,.45,1.]],['b','a','d'],m)
        np.testing.assert_allclose(v,[[.5,.5]],atol=1.e-7)
        with self.assertRaises(ValueError):programs.project([[0,0,1.]],['b','a','d'],m)
        with self.assertRaises(ValueError):programs.project([[1.]],['a'],m)
    def test_direction(self):
        x=np.random.default_rng(66).normal(size=(12,2,7))
        x[:,1]=-x[:,0]
        r=direction.analyze(x,np.arange(12),['t0','t1'],np.arange(7))
        m=r['pairs'][0]['parts']
        gold=np.mean([x[i,0]@x[j,1]/7 for i in range(12) for j in range(12) if i!=j])
        self.assertAlmostEqual(m['total']['cross'],gold)
        self.assertAlmostEqual(m['mean']['cross']+m['profile']['cross'],gold)
    def test_dynamic_definition(self):
        d=make(lost=False)
        d['trials'][:,1,:,2]+=.65*(d['trials'][:,1,:,1]-d['trials'][:,1,:,0])
        self.assertEqual(axes.analyze(d)['reserve']['decision'],'retained')
        b=axes.analyze(dict(d,burden_margin=.18))['reserve']
        self.assertEqual((b['decision'],b['horizon_decision']),('lost','retained'))
        with self.assertRaises(ValueError):axes.analyze(dict(d,burden_margin=.18,path_margin=.18))
    def test_labels(self):
        d=make()
        for patch in [dict(released='true'),dict(unit_ids=[0]*48),dict(feature_ids=['1']*16),
                      dict(times=[0,1,3,2]),dict(output_kind='rna'),dict(structure_margin=-1)]:
            with self.assertRaises(ValueError):axes.analyze(dict(d,**patch))
    def test_identity_is_relative(self):
        d=make()
        d['test_frames']=d['reference_frames']+3.
        r=axes.analyze(d)
        self.assertEqual(r['structure']['decision'],'same_within_margin')
    def test_independence(self):
        d=make()
        d['independent_units']=False
        self.assertEqual(axes.analyze(d)['decisions'],['undetermined']*3)
