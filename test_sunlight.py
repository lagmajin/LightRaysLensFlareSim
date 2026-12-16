import unittest

import numpy as np

from sunlight import F, deposit, disc, finite_psf, halo, separate


class SunlightTests(unittest.TestCase):
    def test_solar_energy_and_isolation(self):
        hdr=np.ones((10,20,3),'f')
        hdr[5,2]=[100,80,60]
        hdr[5,3]=[80,80,80]
        hdr[1,16]=90
        sky,_,_,(_,_,flux)=separate(hdr)
        self.assertEqual(len(flux),2)
        np.testing.assert_array_equal(sky[1,16],hdr[1,16])
        solid_angle=2*np.pi/20*np.sin(np.pi/10)
        np.testing.assert_allclose(flux.sum(0),[80*solid_angle*F**2,70*solid_angle*F**2,60*solid_angle*F**2])
        with self.assertRaises(ValueError):
            separate(np.ones_like(hdr))

    def test_off_axis_flux(self):
        solar=np.zeros(1),np.zeros(1),np.ones((1,3))
        _,_,power=disc(solar,np.pi/3,0.)
        np.testing.assert_allclose(power,.5)

    def test_footprint(self):
        core=np.zeros((17,17,3),'f')
        core[8,8]=1
        points=(np.array([2.25,3.]),np.array([4.5,5.]),np.array([[1.,2.,3.],[4.,5.,6.]]))
        _,result=finite_psf(core,points,(2,4))
        target=deposit((17,17),points[0]+6,points[1]+4,points[2])
        np.testing.assert_allclose(result,target,atol=1e-6)
        np.testing.assert_allclose(result.sum((0,1)),[5,7,9])

    def test_edge_loss(self):
        image=deposit((10,10),np.array([-.25]),np.array([5.]),np.ones((1,3)))
        np.testing.assert_allclose(image.sum((0,1)),.75)
        np.testing.assert_allclose(halo().sum((0,1),dtype=float),1)
