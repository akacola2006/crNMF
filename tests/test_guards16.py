import sys as _s, pathlib as _p; _s.path.insert(0,str(_p.Path(__file__).resolve().parents[1]/'scripts'))
"""Adversarial examples from the 1.5 audit and new guardrails."""
import unittest
import numpy as np
from crnmf import axes, sim15, specific
from check_guards16 import challenge, only_comparison_moves, flip

def reserve(d):
    return axes.reserve(d,48,.05/3)

class TestGuard16(unittest.TestCase):
    def test_same_person_prerequisites(self):
        for test in ('initial_failed','baseline_shift','small_change','weak_load'):
            with self.subTest(test=test):
                self.assertEqual(reserve(challenge(3,test)[0])['units']['lost_indices'],[])

    def test_local_artifact(self):
        z=reserve(challenge(4,'local_artifact')[0])
        self.assertGreater(z['units']['maximum_local_bias'],z['bias_bound'])
        self.assertEqual(z['units']['lost'],0)
        self.assertNotEqual(z['decision'],'lost_in_some')

    def test_copies_do_not_buy_confidence(self):
        for case in ('near','two'):
            d,_=challenge(1,case)
            a=reserve(d)
            for k in ('trials','sham_trials'):
                d[k]=np.repeat(d[k],16,axis=-1)
            b=reserve(d)
            self.assertEqual(a['decision'],b['decision'])
            self.assertEqual(a['units']['lost_indices'],b['units']['lost_indices'])
            self.assertEqual(b['units']['removed_duplicates'],360)
            self.assertFalse(b['units']['independent_readouts_assumed'])

    def test_uncalibrated_is_screen_only(self):
        d,mask=challenge(2,'two')
        z=reserve(d)
        self.assertEqual(z['units']['lost_indices'],np.flatnonzero(mask).tolist())
        self.assertIsNone(z['units']['certified'])
        self.assertEqual(z['units']['fraction_lost'],[0.,1.])
        self.assertEqual(z['reason'],'minority_screen_only')

    def test_conditional_certification(self):
        d,mask=challenge(2,'certified_two')
        z=reserve(d)['units']['certified']
        self.assertEqual(z['lost_indices'],np.flatnonzero(mask).tolist())
        z=reserve(dict(d,trial_unit_radius=.8))['units']['certified']
        self.assertEqual(z['unresolved'],48)

    def test_no_individual_certification_from_population_control(self):
        d,_=challenge(2,'local_artifact')
        with self.assertRaises(ValueError):
            reserve(dict(d,trial_unit_radius=.02))

    def test_comparison_alone_is_not_shared(self):
        z=only_comparison_moves()
        self.assertEqual(z['decision'],'not_seen')
        self.assertLess(z['change']['alike']['p'],.05)

    def test_inversion_in_weaker_component(self):
        z=flip()
        self.assertEqual(z['decision'],'different')
        self.assertEqual(z['kind']['state']['correspondence'],'kept')
        self.assertEqual(z['kind']['state']['signed'],'left')
        self.assertNotEqual(z['kind']['kind'],'same')

    def test_keep_requires_column_geometry(self):
        d=sim15.axes(15)
        x=d['reference_frames']
        # Slight random column perturbation, allow a broad amplitude margin.
        d['test_frames']=x+.4*np.random.default_rng(77).normal(size=(48,1,6,16))
        d.update(structure_margin=1.,amplitude_margin=1.)
        base=axes.analyze(d)['structure']['kind']
        d['relation_limit']=base['layers']['carriers']['value']
        z=axes.analyze(d)['structure']['kind']
        self.assertEqual(z['state']['carriers'],'undetermined')
        self.assertNotIn(z['kind'],('same','rescaled'))

    def test_column_change_is_geometric_only(self):
        z=axes.analyze(sim15.axes(3,'carried_over'))['structure']['kind']
        self.assertEqual(z['kind'],'carried_over')
        self.assertEqual(z['carrier_identity'],'not_identifiable_from_geometry')

if __name__=='__main__':
    unittest.main()
