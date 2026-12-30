import json,unittest
import numpy as np
from crnmf import recovery,challenge_demo
from crnmf.sim14 import make
from crnmf.axes import analyze,render,_inner,_geom

class TestAxes(unittest.TestCase):
    def test_cube(self):
        from itertools import product
        for c,f,l in product((False,True),repeat=3):
            r=analyze(make(changed=c,different=f,lost=l))
            self.assertEqual(r['decisions'],['different' if c else 'same_within_margin',
                             'different' if f else 'equivalent','lost' if l else 'retained'])
            json.dumps(r,allow_nan=False)
            self.assertIn('構造',render(r))
    def test_nullspace(self):
        r=analyze(make(noise=.01))
        v=r['structure']['energy']
        self.assertLess(v['visible']['rms_interval'][1],.02)
        self.assertGreater(v['kernel']['rms_interval'][0],.8)
        self.assertEqual(r['function']['decision'],'equivalent')
    def test_margin_missing(self):
        d=make()
        for key in ('margin','structure_margin','return_limit'):del d[key]
        self.assertEqual(analyze(d)['decisions'],['undetermined']*3)
    def test_calibration_required(self):
        d=make()
        for key in ('systematic_error','structure_error','trial_error'):del d[key]
        self.assertEqual(analyze(d)['decisions'],['undetermined']*3)
    def test_proxy(self):
        r=analyze(dict(make(),output_kind='molecular_proxy'))
        self.assertEqual(r['function']['decision'],'not_identifiable')
        self.assertEqual(r['proxy']['decision'],'equivalent')
    def test_mismatch(self):
        d=make()
        d['trials'][:,1,:,1]*=-1
        self.assertEqual(analyze(d)['reserve']['decision'],'undetermined')
    def test_no_eligibility(self):
        for opts in (dict(released=False),dict(load=['a','b'])):
            self.assertEqual(analyze(dict(make(),**opts))['reserve']['decision'],'not_identifiable')
        self.assertEqual(analyze(make(step=.03))['reserve']['decision'],'undetermined')
    def test_two_grams_sign(self):
        d=make(reverse=True,noise=.001)
        r=analyze(d)['structure']
        self.assertLess(r['cross_cosine'],-.99)
        for k in ['row_gram','column_gram']:self.assertGreater(r['observed'][k],.99)
        self.assertEqual(r['decision'],'different')
    def test_copy(self):
        d=make()
        for k,i in [('trials',1),('test_frames',1),('reference_frames',1)]:
            v=d[k].copy()
            v[:,i]=v[:,0]
            with self.assertRaises(ValueError):analyze(dict(d,**{k:v}))
    def test_fixed_alignment(self):
        d=make()
        p=np.random.default_rng(14).permutation(len(d['feature_ids']))
        a=analyze(d)['structure']
        for k in ('reference_frames','test_frames','feature_ids'):d[k]=d[k][...,p]
        d['readout_map']=d['readout_map'][p]
        b=analyze(d)['structure']
        np.testing.assert_allclose(a['relative_interval'],b['relative_interval'])
        self.assertAlmostEqual(a['cross_cosine'],b['cross_cosine'])
    def test_cross_exact(self):
        rng=np.random.default_rng(71)
        x,y=rng.normal(size=(2,8,6,2,3))
        gold=np.mean([(x[:,i]*y[:,j]).mean((1,2)) for i in range(6) for j in range(6) if i!=j],0)
        np.testing.assert_allclose(gold,_inner(x,y,True))
    def test_weak(self):
        d=make()
        d['reference_frames']*=1e-10
        d['structure_error']=.05
        self.assertEqual(analyze(d)['structure']['decision'],'undetermined')
    def test_partial(self):
        d=make()
        a=analyze({k:d[k] for k in ['reference_output','test_output','output_kind','unit_ids','independent_units','systematic_error','margin']})
        self.assertEqual(a['decisions'],['not_identifiable','equivalent','not_identifiable'])
    def test_legacy_signed_flip(self):
        d=challenge_demo.panel(8,778410,'stable',noise=0.)
        x=d['frames'];s=d['sham']
        x[:,1,2]+=.02*(x[:,1,1]-s[:,1,1])
        x[:,1,-1]=2*(s[:,1,-1]-s[:,1,0])-x[:,1,-1]
        d['matrix_error']=0.
        self.assertEqual(recovery.analyze(d)['certificate']['counts'],{'failed_on_tested_load':8})
        self.assertEqual(recovery.analyze(d,dict(primary='relation'))['certificate']['metric'],'relation')
    def test_output_certificate(self):
        d=challenge_demo.panel(5,1742,'stable',noise=.04)
        y=np.tile([0,1,.4,.1,.01],(5,2,1))[...,None]
        y[:,1,-1]=.9
        d.update(output=y,output_sham=y*0,matrix_error=0.)
        for e,label in [(None,'unbounded_measurement_error'),(.01,'failed_on_tested_load')]:
            if e is not None:d['output_error']=e
            self.assertEqual(recovery.analyze(d,dict(primary='output'))['certificate']['counts'],{label:5})
