"""Checks on the external-output comparison API."""
import json
import unittest
import numpy as np
from scipy.stats import t
from crnmf.function import analyze


def pairs(n=60, c=2, k=3):
    return dict(unit_ids=[str(i) for i in range(n)],
                reference_output=np.zeros((n,c,k)),test_output=np.zeros((n,c,k)),margin=1.)


class TestFunctionalOutput(unittest.TestCase):
    def test_round_trip(self):
        x = json.loads(json.dumps(analyze(pairs()), allow_nan=False))
        self.assertEqual(x['decision'],'equivalent')
        self.assertAlmostEqual(x['fraction_bounds'][0], .0125**(1/60))
        self.assertFalse(x['error_declared'])

    def test_margin_needed(self):
        d=pairs()
        del d['margin']
        x=analyze(d)
        self.assertEqual(x['decision'],'undetermined')
        self.assertIsNotNone(x['lower'])

    def test_unit_count(self):
        self.assertEqual(analyze(pairs(1))['reason'],'independent_pairs_required')
        self.assertEqual(analyze(pairs(19))['decision'],'undetermined')
        self.assertEqual(analyze(pairs(20))['decision'],'equivalent')
        self.assertIsNone(analyze(dict(pairs(),independent_units=False))['lower'])

    def test_single_condition_and_cancellation(self):
        z=np.tile([[-1.2],[1.2]], (40,1))
        d=dict(unit_ids=np.arange(80), reference_output=0*z, test_output=z,
               margin=[1], difference_range=[-1.2,1.2])
        x=analyze(d, dict(method='bounded'))
        self.assertEqual(x['conditions'],1)
        self.assertEqual(x['decision'],'different')
        self.assertEqual(x['mean_decision'],'equivalent')
        self.assertTrue(x['cancellation_warning'])
        self.assertEqual(x['counts']['outside'],80)
        self.assertAlmostEqual(x['upper'][0][0], 2.4*np.sqrt(np.log(80)/160))

    def test_simultaneous(self):
        d=pairs()
        z=np.linspace(-1.,1.,60)
        d['test_output'][:,1,0]=z
        x=analyze(d)
        width = np.std(z,ddof=1)*t.isf(.05/(4*6),59)/np.sqrt(60)
        self.assertAlmostEqual(x['upper'][1][0],width)

    def test_tie(self):
        d=pairs()
        d['test_output'][:,0,0]=1.
        x=analyze(d)
        self.assertEqual(x['counts']['unresolved'],60)
        self.assertEqual(x['fraction_bounds'],[0.,1.])
        self.assertEqual(x['decision'],'undetermined')

    def test_asymmetric_joint(self):
        d=pairs(500)
        d['test_output'][:50,1,2] = 20.
        x=analyze(d)
        self.assertEqual(x['fraction_decision'],'equivalent')
        self.assertEqual(x['decision'],'different')

    def test_bias_bound(self):
        d=pairs()
        d['test_output'][:,0,2]=1.2
        self.assertEqual(analyze(d)['decision'],'different')
        d['systematic_error']=[0,0,.3]
        x=analyze(d)
        self.assertAlmostEqual(x['lower'][0][2],.9)
        self.assertEqual(x['decision'],'undetermined')
        self.assertEqual(x['counts']['unresolved'],60)
        d['margin']=[[1.,1.,2.],[1.,1.,1.]]
        self.assertEqual(analyze(d)['decision'],'equivalent')

    def test_invalid(self):
        for extra in [dict(unit_ids=['1']*60),dict(unit_ids=['']+list(range(59))),
                      dict(margin=0.),dict(margin=[1,2]),dict(test_output=[1]),
                      dict(systematic_error=-1.),dict(margin=np.nan),
                      dict(independent_units='1')]:
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    analyze(dict(pairs(),**extra))
        for limits in (None, [-2.,-1.],[0.,0.]):
            with self.assertRaises(ValueError):
                analyze(dict(pairs(),difference_range=limits),dict(method='bounded'))

    def test_invalid_options(self):
        for opt in (dict(required_fraction=1),dict(alpha=.7),dict(method='bootstrap'),
                    dict(unknown='x')):
            with self.assertRaises(ValueError):
                analyze(pairs(), opt)


if __name__ == '__main__':
    unittest.main()
