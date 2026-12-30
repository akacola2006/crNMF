"""Regression, invariance, and independent convex solver checks."""
import unittest as ut
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import lsq_linear
from crnmf import roles
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bench_reserve21 import fixture

class TestPairedReserve(ut.TestCase):
    def run_model(self,kind,**cfg):
        return roles.analyze(fixture(kind),dict(axis='time',max_gap=1,**cfg))
    def test_legacy_counterexample(self):
        r=self.run_model('concentration')
        self.assertEqual(r['model']['status'],'concentration_only')
        self.assertTrue(r['model']['windows'][0]['envelope_passed'])
        self.assertFalse(r['model']['windows'][0]['passed'])
        self.assertGreater(r['made_up']['value'][1]-r['made_up']['value'][2],.15)
        for f in r['paired_failures']:
            self.assertAlmostEqual(f['made_up_fall']['value'][1],0,places=6)
    def test_value_demand_vs_pool(self):
        for kind in ('demand','pool'):
            r=self.run_model(kind)
            f=r['paired_failures'][0]
            v={k:f[k]['value'][1] for k in ('residual_rise','pool_effect','demand_effect')}
            self.assertAlmostEqual(v['residual_rise'],1/np.sqrt(8))
            self.assertAlmostEqual(v[kind+'_effect'],v['residual_rise'])
            self.assertEqual(r['model']['status']=='candidate',kind=='pool')
    def test_matched_gate(self):
        r=self.run_model('step')
        self.assertEqual(r['model']['windows'][0]['matched_ids'],[0,1])
        for kind in ('linear','pulse','interval','structural','opposite','stable'):
            self.assertNotEqual(self.run_model(kind)['model']['status'],'candidate',kind)
        self.assertNotEqual(self.run_model('step',pool_drop=.8)['model']['status'],'candidate')
    def test_telescope(self):
        d=fixture('stable')
        rng=np.random.default_rng(433)
        d['atoms']=rng.normal(size=(16,4,4,9))
        d['caps']=rng.uniform(0,.2,(16,4,4))
        d['caps_upper']=1.3
        r=roles.analyze(d)
        for f in r['paired_failures']:
            x=lambda k:np.array(f[k]['value'])
            np.testing.assert_allclose(x('raw_rise')+x('made_up_fall'),x('residual_rise'),atol=1e-10)
            np.testing.assert_allclose(x('pool_effect')+x('demand_effect'),x('residual_rise'),atol=1e-10)
    def test_cross_bounds_independent_check(self):
        d=fixture('stable')
        rng=np.random.default_rng(3123)
        z=rng.normal(size=(16,4,4,6))
        cap=rng.uniform(.1,.9,(16,4,4))
        d.update(atoms=z,caps=cap,failures=[[1,1,0,0],[1,0,0,0]])
        r=roles.analyze(d,dict(iterations=120,retain_units=True))
        for idx in (0,2,7):
            vals=r['per_unit'][idx]['paired']
            for i,j,k in [(0,1,'old_target_new_pool'),(1,0,'new_target_old_pool')]:
                for ix,f in enumerate(np.array(d['failures'],bool)):
                    v=z[idx,i];w=z[idx,j]
                    target=v[f].sum(0)/np.linalg.norm(v.sum(0))
                    B=w[~f].T/np.linalg.norm(w.sum(0))
                    sol=lsq_linear(B,target,bounds=(0,cap[idx,j,~f]),method='bvls')
                    self.assertLessEqual(vals[k]['lower'][0][ix],np.linalg.norm(sol.fun)+1e-8)
                    self.assertGreaterEqual(vals[k]['upper'][0][ix],np.linalg.norm(sol.fun)-1e-8)
    def test_matching_observed(self):
        d=fixture('stable')
        del d['caps']
        d['matched_challenges']=True
        d['observed_loss']=np.zeros((16,4,4))
        d['observed_loss'][:,2,0]=.4
        d['observed_loss'][:,3,1]=.4
        r=roles.analyze(d,dict(axis='time',max_gap=1))
        self.assertTrue(r['observed']['windows'][0]['envelope_passed'])
        self.assertNotEqual(r['observed']['status'],'candidate')
        self.assertEqual(r['observed']['forced_worst_switch_count'][-1],16)
    def test_invariant_scale_row_gram(self):
        d=fixture('step')
        rng=np.random.default_rng(99)
        d['activities']*=rng.uniform(.1,5,(16,4,1,1))
        r=roles.analyze(d,dict(axis='time',max_gap=1))
        self.assertAlmostEqual(r['paired_failures'][0]['pool_effect']['value'][1],.6/1.3,places=6)
    def test_render_and_zero_target(self):
        d=fixture('stable')
        d['carrier_ids']=['<script>a</script>','b','c','d']
        d['activities'][:,:,:,0]=2
        r=roles.analyze(d)
        self.assertIsNone(r['paired_failures'][0]['fraction']['value'][0])
        self.assertNotIn('<script>',roles.render(r))
        json.dumps(r,allow_nan=False)
    def test_high_caps_conservative(self):
        r=self.run_model('interval')
        q=r['paired_failures'][0]['fixed_old_loss_rise']
        self.assertLessEqual(q['lo'][1],1e-6)
        self.assertGreater(q['hi'][1],.4)
    def test_rank_mismatch(self):
        with self.assertRaises(ValueError):self.run_model('stable',pool_drop=-1)
    def test_symmetric_target_flip(self):
        r=self.run_model('opposite')
        a=r['paired_failures'][0]
        self.assertGreater(a['fixed_old_loss_rise']['value'][1],.3)
        self.assertLess(a['fixed_new_loss_rise']['value'][1],-.3)
        self.assertAlmostEqual(a['pool_effect']['value'][1],0)

if __name__=='__main__':ut.main()
