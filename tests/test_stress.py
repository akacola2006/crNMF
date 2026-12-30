import unittest,numpy as np
from crnmf import stress,demo,core
class TestStress(unittest.TestCase):
    def test_qc(self):
        v=demo.series('swap')
        v['qc']=np.zeros(v['frames'].shape[:-1])
        v['view_alt']=demo.series('persistent')['frames']
        r=stress.audit(v,{})
        self.assertTrue(r['stress_checks']['qc']['passes'])
        self.assertFalse(r['stress_checks']['view_alt']['passes'])
        self.assertEqual(r['status'],'sensitive')
    def test_residual(self):
        rng=np.random.default_rng(777)
        c=rng.normal(size=(4,6));c-=c.mean(0)
        y=np.ones((4,6,1))*np.arange(6)[None,:,None]+c[:,:,None]
        self.assertLess(np.max(np.abs(stress.remove_qc(y,c)-np.arange(6)[None,:,None])),1.e-10)
    def test_kl(self):
        d=demo.scores()
        rng=np.random.default_rng(6)
        d.pop('H')
        Z=rng.gamma(.25,2,(len(d['donor']),4))
        d['X']=rng.poisson(np.repeat(Z,10,axis=1)*10.+1.)
        d['features']=np.array(['g'+str(i) for i in range(40)])
        m,r=core.analyze(d,dict(k=4,panel_size=3,genes=40,restarts=3,iters=50,permutations=199))
        self.assertEqual(len(m['readout']['basis']),4)
        self.assertEqual(r['excluded'],12)
        self.assertGreater(r['min_stability'],.80)
