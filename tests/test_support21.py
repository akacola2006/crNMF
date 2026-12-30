"""Exact distinct-donor products and adversarial examples."""
import itertools
import unittest
import json
import numpy as np

from crnmf.support21 import compare, _formula, _ORDERS, _moments


class Support21(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(128)
        self.z=rng.normal(size=64)
        self.x=rng.normal(size=(64,100))*.07
        self.x[:,:40]+=self.z[:,None]
        self.ids=np.array(['col'+str(i) for i in range(100)])

    def check(self,Y,**kw):
        r=compare(self.x,Y,self.ids,self.ids,self.z,**kw)
        json.dumps(r,allow_nan=False)
        return r

    def test_signed_and_gain(self):
        r=self.check(-2*self.x)
        self.assertEqual((r['support'],r['orientation'],r['strength']),('shared','reversed','y_larger'))
        self.assertAlmostEqual(r['gain_ratio'],2)
        self.assertAlmostEqual(r['signed_cosine'],-1)
        self.assertAlmostEqual(r['overlap'],1)
        self.assertEqual(r['id_bounds']['jaccard'],[1.,1.])

    def test_mixed(self):
        r=self.check(self.x*((np.arange(100)%2)*2-1))
        self.assertEqual((r['support'],r['orientation']),('shared','mixed'))

    def test_unreadable(self):
        r=compare(self.x,self.x,self.ids,np.r_[self.ids[:49],np.char.add('z',self.ids[49:])],self.z)
        self.assertEqual((r['support'],r['reason'],r['n_common']),('unresolved','few_common_ids',49))
        self.assertEqual(self.check(np.ones_like(self.x))['reason'],'few_variable_common_ids')
        self.assertEqual(compare(self.x,self.x,self.ids,self.ids,self.z*0)['reason'],'constant_anchor')
        self.assertEqual(compare(self.x[:12],self.x[:12],self.ids,self.ids,self.z[:12])['reason'],'few_donors')

    def test_distinct(self):
        r=self.check(np.roll(self.x,50,axis=1))
        self.assertEqual(r['support'],'distinct')
        self.assertEqual(r['orientation'],'unresolved')
        self.assertEqual(r['id_bounds']['jaccard'],[0.,0.])

    def test_ids_shuffled(self):
        r=compare(self.x,self.x[:,::-1],self.ids,self.ids[::-1],self.z)
        self.assertEqual((r['support'],r['orientation']),('shared','aligned'))
        self.assertEqual(r['n_common'],100)

    def test_no_signal(self):
        rng=np.random.default_rng(1)
        r=self.check(rng.normal(size=self.x.shape))
        self.assertEqual(r['support'],'unresolved')
        self.assertEqual(r['strength'],'unresolved')

    def test_invalid_input(self):
        with self.assertRaises(ValueError): self.check(self.x[:,:50])
        with self.assertRaises(ValueError): self.check(self.x*np.nan)
        with self.assertRaises(ValueError): self.check(self.x,alpha=0)
        with self.assertRaises(ValueError):
            compare(self.x,self.x,np.zeros(100),self.ids,self.z)

    def test_exact_u(self):
        # Check the combinatorial expansion independently, with nonzero means.
        rng=np.random.default_rng(111)
        x,y,a=rng.normal(size=(3,8))+np.array([[2],[1],[-.4]])
        orders=np.array(list(itertools.permutations(range(8))))
        i=orders[:,::2];j=orders[:,1::2]
        dx=(x[i]-x[j])*(a[i]-a[j])/2
        dy=(y[i]-y[j])*(a[i]-a[j])/2
        moments={(b,c,d):np.sum(x**b*y**c*a**d) for b in range(5) for c in range(5-b) for d in range(5)}
        for b,c in _ORDERS:
            expected=(dx[:,:b].prod(1)*dy[:,b:b+c].prod(1)).mean()
            got=sum(v*np.prod([moments[k] for k in t]) for t,v in _formula(b,c,8).items())
            self.assertAlmostEqual(got,expected,places=8)

    def test_delete_blocks(self):
        rng=np.random.default_rng(7)
        x,y,a=rng.normal(size=(3,21))
        folds=np.arange(len(a))%5
        all_rows=_moments(x[:,None],y[:,None],a,folds)
        for idx in range(5):
            mask=folds!=idx
            check=_moments(x[mask,None],y[mask,None],a[mask],np.arange(mask.sum())%5)
            np.testing.assert_allclose(all_rows[idx+1],check[0],atol=1e-10)


if __name__=='__main__':
    unittest.main()
