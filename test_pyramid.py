import unittest

import numpy as np

from pyramid import GhostPyramid,linear_budget,split_budget,tile_peaks
from sunlight import halo


class PyramidTests(unittest.TestCase):
    def test_budget(self):
        for levels in range(65):
            for g in range(levels//2+1):
                h,e=split_budget(levels,g)
                self.assertAlmostEqual(linear_budget(h)+e,linear_budget(levels-g))
                self.assertAlmostEqual(e,linear_budget(g))
        with self.assertRaises(ValueError):
            split_budget(5,3)

    def test_tile_bounds(self):
        a=np.random.default_rng(8).normal(size=(120,180,3)).astype('f')
        flux=np.array([1.,.5,3.])
        peaks=tile_peaks(a,flux,60)
        expected=abs(a*flux).reshape(2,60,3,60,3).max(axis=(1,3,4))
        np.testing.assert_array_equal(peaks,expected)

    def test_sparse_reconstruction(self):
        layers=np.full((3,120,180,3),.01,'f')
        layers[0,10:12,45:47]=.5
        layers[1,90,115]=1
        layers[2]+=np.linspace(0,.01,180,dtype='f')[None,:,None]
        flux=np.array([1.,2.,.5])
        plan=GhostPyramid(layers,flux,halo(8),1.,32,4)
        self.assertGreater(plan.factor,1)
        self.assertGreater(plan.fraction,0)
        weights={i:flux*f for i,f in enumerate([.35,.5,.15])}
        acc=np.zeros_like(layers[0])
        plan.add(acc,weights)
        ref=sum(layers[i]*w for i,w in weights.items())
        self.assertLessEqual(abs(ref-acc).max(),linear_budget(plan.g)+1e-6)

    def test_dense_fallback(self):
        layers=np.random.default_rng(99).random((2,120,180,3),dtype='f')
        for budget in [0,16]:
            plan=GhostPyramid(layers,np.ones(3),halo(8),1.,budget,4)
            self.assertEqual(plan.factor,1)
