import json,unittest
import numpy as np
from crnmf import temporal,demo,time_report
from crnmf.interactions import u_center

class TestTime(unittest.TestCase):
    def run_case(self,condition):
        d=demo.series(condition)
        r=temporal.analyze(d['frames'],d['times'],unit_ids=d['unit_ids'])
        json.dumps(r,allow_nan=False)
        return r
    def test_swapped(self):
        r=self.run_case('swap')
        self.assertEqual(r['evaluation']['returns'],16)
        self.assertGreater(r['ending_metrics']['labeled'],.5)
        self.assertLess(r['ending_metrics']['permuted'],.1)
        self.assertEqual(r['shape_back_but_labeled_far'],16)
        self.assertTrue(r['local_motifs'][0]['confirmed'])
        self.assertGreater(r['feature_shares']['displaced_mass_at_end'],0)
    def test_no_excursion(self):
        self.assertEqual(self.run_case('flat')['evaluation']['returns'],0)
    def test_nonreturn(self):
        self.assertEqual(self.run_case('persistent')['status'],'not_confirmed')
    def test_scale(self):
        r=self.run_case('scale')
        self.assertAlmostEqual(r['ending_metrics']['log_scale_change'],np.log(3),delta=.02)
        self.assertEqual(r['shape_back_but_labeled_far'],0)
    def test_rotation_and_expansion(self):
        x=demo.series()['frames'][0]
        Q=np.linalg.qr(np.random.default_rng(9).normal(size=(11,5)))[0]
        a=temporal.analyze([x[0],x[2],x[0]@Q.T],[0,1,2],aligned_features=False)
        self.assertLess(a['discovery']['median_end_distance'],1.e-6)
        self.assertIsNone(a['feature_shares'])
        self.assertEqual(a['status'],'descriptive')
    def test_u(self):
        x=np.random.default_rng(8).normal(size=(6,5))
        h=np.arange(6,dtype=float)
        self.assertTrue(np.allclose(u_center(x@x.T+h[:,None]+h[None,:]),u_center(x@x.T)))
        self.assertTrue(np.allclose(u_center(x@x.T).sum(0),0))
    def test_repeat_or_bad(self):
        x=demo.series()['frames']
        with self.assertRaises(ValueError):temporal.analyze(x,[1,2,3,4,5],unit_ids=[1]*len(x))
        with self.assertRaises(ValueError):temporal.analyze(x,[1,2,2,4,5])
        with self.assertRaises(ValueError):temporal.analyze(np.ones_like(x),range(5))
        with self.assertRaises(ValueError):temporal.analyze(x,range(5),discovery=[1]*len(x))
    def test_selection_independent(self):
        X=demo.series()['frames']
        a=temporal.analyze(X,range(5))
        X[16:]=X[16:,0:1]
        b=temporal.analyze(X,range(5))
        self.assertEqual(a['indices'],b['indices'])
        self.assertEqual([x['indices'] for x in a['local_motifs']],[x['indices'] for x in b['local_motifs']])
        self.assertEqual(b['evaluation']['returns'],0)
    def test_html(self):
        X=demo.series()['frames']
        r=temporal.analyze(X,range(5),anchors=['<script>']*0+['<script>'+str(i) for i in range(7)],feature_names=list('abcde'))
        self.assertNotIn('<script>',time_report.render(r))
        self.assertTrue(len(r['feature_shares']['reapproached'])>=1)
