import unittest

import cv2 as cv
import numpy as np

from sunlight import finite_psf,halo,illuminate,integrate_core,shade_halo
from transport import RayBundle,SeparablePSF


class TransportTests(unittest.TestCase):
    def test_bundle(self):
        v,u=np.mgrid[-.7:.7:31j,-1.2:1.2:51j]
        bundle=RayBundle(u,v,.31)
        for p in [.302,.31,.318]:
            f=np.cos(p)-v*np.sin(p)
            a=np.sin(p)+v*np.cos(p)
            lon,lat=bundle.angles(.8,p)
            np.testing.assert_allclose(lon,np.arctan2(u,f)-.8,rtol=0,atol=6e-7)
            np.testing.assert_allclose(lat,np.arctan2(a,np.hypot(u,f)),rtol=0,atol=6e-7)

    def test_halo_clipping(self):
        for source in [(-2.3,9.5),(24.7,19.1),(57.,9.),(1.2,-30.)]:
            a=np.zeros((30,40,3),'f')
            b=np.zeros_like(a)
            rgb=np.array([7.,.15,11.3])
            kernel=halo(12)
            illuminate(a,source,kernel,rgb)
            shade_halo(b,source,kernel[:,:,0].copy(),rgb)
            np.testing.assert_allclose(a,b,atol=1e-7)

    def test_svd_orientation(self):
        rng=np.random.default_rng(71)
        field=rng.random((32,40,3),dtype='f')
        k=rng.random((9,9,3),dtype='f')
        k/=k.sum((0,1))
        expected=cv.merge([cv.filter2D(x,-1,h[::-1,::-1],borderType=cv.BORDER_CONSTANT)
                           for x,h in zip(cv.split(field),cv.split(k))])
        np.testing.assert_allclose(SeparablePSF(k,9).apply(field),expected,atol=1e-6)

    def test_grouping_near_edge(self):
        exposures={}
        k=halo(8)
        a=np.zeros((20,20,3),'f')
        b=np.zeros_like(a)
        for x in [-1.3,-1.05,.2,.49,.52]:
            points=(np.array([x]),np.array([2.1]),np.ones((1,3)))
            pos,core=finite_psf(k,points,(x,2.1))
            illuminate(a,pos,core,.6)
            exposures.setdefault(tuple(pos),[]).append(points)
        integrate_core(b,k,exposures,.6)
        np.testing.assert_allclose(a,b,atol=1e-7)

    def test_paraxial_jacobian(self):
        from lens import FOCAL,PAIRS
        from paraxial_bundle import path_matrix
        _,(a,b),_=path_matrix(None,550,100)
        self.assertAlmostEqual(a,0.,places=10)
        self.assertAlmostEqual(b,FOCAL,places=10)
        for pair in PAIRS:
            _,(a,b),power=path_matrix(pair,550,100)
            self.assertTrue(np.isfinite([a,b]).all())
            self.assertTrue(0<power<1)
