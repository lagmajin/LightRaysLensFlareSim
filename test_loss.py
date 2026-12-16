import unittest

import numpy as np

from canal import display
from daylight import illuminate
from loss_budget import bounded_halo,linear_budget
from sunlight import halo,shade_halo


class LossBudgetTests(unittest.TestCase):
    def test_concave_curve(self):
        background=np.r_[0.,np.geomspace(1e-10,1e5,400)]
        for levels in [0,1,8,16,32,128,254]:
            delta=linear_budget(levels)
            change=display(background+delta).astype(int)-display(background)
            self.assertGreaterEqual(change.min(),0)
            self.assertLessEqual(change.max(),levels)
        for invalid in [-1,255,float('nan')]:
            with self.assertRaises(ValueError):
                linear_budget(invalid)

    def test_zero_and_insufficient_margin(self):
        k=halo(60)
        for flux,levels in [(100.,0),(0.,32),(1e9,1)]:
            self.assertIs(bounded_halo(k,flux,levels)[0],k)

    def test_off_axis_spike_and_minimal_square(self):
        k=halo(60)
        k[60,100,2]=1
        reduced,bound,hard=bounded_halo(k,1,16)
        self.assertEqual(hard,40)
        self.assertLess(len(reduced),len(k))
        r=len(reduced)//2
        self.assertEqual(reduced[r,r+40,2],1.)
        self.assertLessEqual(bound,linear_budget(16))

    def test_subpixel_motion_and_sensor_edges(self):
        kernel=halo()
        peak=3742.
        rng=np.random.default_rng(22)
        for levels in [16,32]:
            reduced,bound,_=bounded_halo(kernel,peak,levels)
            self.assertLess(len(reduced),len(kernel))
            ref=np.zeros((310,450,3),'f')
            new=np.zeros_like(ref)
            for i in range(8):
                source=rng.uniform([-80,-60],[530,370])
                flux=peak*rng.random(3)/8
                if i%2:
                    illuminate(ref,source,kernel,flux)
                    illuminate(new,source,reduced,flux)
                else:
                    shade_halo(ref,source,kernel[:,:,0],flux)
                    shade_halo(new,source,reduced[:,:,0],flux)
            self.assertGreaterEqual(float((ref-new).min()),-1e-6)
            self.assertLessEqual(float((ref-new).max()),bound+1e-6)
            self.assertLessEqual(int((display(ref).astype(int)-display(new)).max()),levels)

    def test_crop_preserves_fractional_phase(self):
        # Sample 502 crosses a warpAffine rounding boundary on a naive crop.
        source=(219.50843251474464,131.23486928853967)
        full=halo()
        ref=np.zeros((300,450,3),'f')
        flux=[3742.,1900.,1200.]
        shade_halo(ref,source,full[:,:,0].copy(),flux)
        for levels in [16,32]:
            reduced,_,_=bounded_halo(full,3742,levels)
            out=np.zeros_like(ref)
            shade_halo(out,source,reduced[:,:,0].copy(),flux,300)
            self.assertTrue((out<=ref).all())
            np.testing.assert_array_equal(out[90:170,180:260],ref[90:170,180:260])
