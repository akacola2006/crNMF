"""Tests for the antisymmetric signal hidden by the legacy normalized link."""
import json
import unittest
import numpy as np
from crnmf import dual, grid, grid_report, pairs, worlds

def rotation(angles):
    r=np.random.default_rng(652)
    def mat(n):
        a=r.normal(size=(n,2))
        return np.linalg.qr(a-a.mean(0))[0]
    u,v=mat(12),mat(1600)
    def frame(angle):
        t,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        return u@np.array([[t,-s],[s,t]])@v.T
    return np.stack([frame(a) for a in angles])+1.

class Rotation16(unittest.TestCase):
    def test_degenerate_plane(self):
        for angle in (60,75,90,120):
            with self.subTest(angle=angle):
                x=rotation([0,0,angle])
                z=dual.read_unit(x)
                self.assertEqual(z['relation_state'],'kept')
                self.assertEqual(z['carrier_state'],'kept')
                self.assertEqual(z['verdict'],'rewired')
                self.assertEqual(z['correspondence_end'],'left')
                self.assertAlmostEqual(z['symmetry'][-1]['similarity'],np.cos(np.deg2rad(angle))**2,delta=.01)
                if angle!=90:
                    self.assertGreater(abs(z['correspondence'][-1]['similarity']),.99)

    def test_stability_and_reversal(self):
        for a,expected in [(0,'stable'),(15,'stable'),(180,'reversed')]:
            self.assertEqual(dual.read_unit(rotation([0,0,a]))['verdict'],expected)

    def test_transient_rotation_and_quarter_turn(self):
        for a in (60,75,90):
            z=grid.analyze(dict(frames=rotation([0,a,0]),times=np.arange(3)))
            self.assertEqual(z['counts'],{'link_lapse':1})
            self.assertIn('対称成分の割合',grid_report.render(z))
            json.dumps(z,allow_nan=False)

    def test_explicit_column_pair_sum(self):
        r=np.random.default_rng(37)
        a=r.normal(size=(8,24))
        c=a+.7*r.normal(size=a.shape)
        result=pairs.compare(a,c)['symmetry']['similarity']
        h=lambda b:b-b.mean(1,keepdims=True)-b.mean(0)+b.mean()
        m=[np.outer(u,v) for u,v in zip(h(a).T,h(c).T)]
        s=[(v+v.T)/2 for v in m]
        def product(seq):
            return sum((v*w).sum() for i,v in enumerate(seq) for j,w in enumerate(seq) if i!=j)
        self.assertAlmostEqual(result,product(s)/product(m),12)

    def test_aligned_identity_and_order(self):
        x=rotation([0,0,75])
        names=np.array(['gene'+str(i) for i in range(x.shape[-1])])
        n=np.arange(3)
        ref=grid.analyze(dict(frames=x,times=n,feature_names=names))
        r=np.random.default_rng(42)
        order=[r.permutation(len(names)) for _ in x]
        f=np.array([v[:,k] for v,k in zip(x,order)])
        keys=np.array([names[k] for k in order])
        shuffled=grid.analyze(dict(frames=f,times=n,feature_names=keys),dict(seed=4923))
        self.assertEqual(shuffled['detail'],ref['detail'])
        a=pairs.compare(*x[::2],feature_names=names)
        b=pairs.compare(*f[::2],feature_names=keys[::2],seed=100)
        self.assertEqual(a,b)
        keys[1,0]='fake'
        with self.assertRaises(ValueError):
            grid.analyze(dict(frames=f,times=n,feature_names=keys))
        keys[1,0]=keys[1,1]
        with self.assertRaises(ValueError):
            dual.read_unit(f,names=keys)

    def test_seed_cannot_select_a_decision(self):
        x=worlds.world('kept','kept',columns=1600,rng=[70,0,0])[0]
        a,b=[dual.read_unit(x,seed=s) for s in (0,1)]
        self.assertEqual(a['verdict'],b['verdict'])
        for key in ('relation','carriers','correspondence','symmetry'):
            self.assertEqual(a[key],b[key])

if __name__=='__main__':
    unittest.main()
