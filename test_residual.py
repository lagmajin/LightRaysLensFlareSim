import unittest

import numpy as np

from ghost_modes import reconstruct
from residual import kernel,midpoint
from train_residual import fit


class MidpointTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(2026)

    def test_exact_polynomials(self):
        for degree in range(4):
            images=[np.full((4,6,3),100+t**degree,'f') for t in (-3,-1,1,3)]
            np.testing.assert_array_equal(midpoint(*images),100+0**degree)

    def test_constant_and_scaling(self):
        img=self.rng.random((4,6,3),dtype='f')
        np.testing.assert_array_equal(midpoint(img,img,img,img,True),img)
        args=self.rng.random((4,4,6,3),dtype='f')
        a=midpoint(*args,True)
        self.assertTrue((a>=0).all())
        np.testing.assert_array_equal(midpoint(*(args*8),True),8*a)

    def test_native_equivalence(self):
        if kernel() is None:
            self.skipTest('AVX2 extension unavailable')
        for learned in (True,False):
            args=self.rng.random((4,40,64,3),dtype='f')
            np.testing.assert_array_equal(midpoint(*args,learned),midpoint(*args,learned,False))

    def test_irregular_and_endpoints(self):
        layers=[np.full((1,3,3),v,'f') for v in [1,2,8,7]]
        out=reconstruct([0,1,2,3,4,5],[0,2,4,5],layers,'residual')
        np.testing.assert_array_equal(out[1],1.5)
        np.testing.assert_array_equal(out[3],5.)
        self.assertIs(out[-1],layers[-1])

    def test_fit(self):
        batch=self.rng.normal(size=(1024,4)).astype('f')
        batch[:,3]=.1*batch[:,0]
        w=fit(batch,300)
        pred=np.maximum(batch[:,:3]@w[:3],0)@w[3]
        self.assertLess(np.mean((pred-batch[:,3])**2),.001)
