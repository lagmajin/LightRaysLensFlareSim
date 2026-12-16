import unittest
import numpy as np

from pupil_rays import Prescription, pupil
from rack_focus import NEAR, FAR, radius


class PupilTests(unittest.TestCase):
    def test_polygon_area_and_registration(self):
        for n in (3,6,9):
            points=pupil(32768,n,12)
            expected=n*np.sin(2*np.pi/n)/(2*np.pi)
            self.assertAlmostEqual(len(points)/32768,expected,delta=.002)
            np.testing.assert_array_equal(points,pupil(32768,n,12))

    def test_ideal_and_signed_defocus(self):
        points=pupil(64)
        far,near=Prescription().rays(points,NEAR)
        np.testing.assert_array_equal(near,0)
        np.testing.assert_allclose(far,points*radius(FAR,NEAR,1.2))

    def test_spherical_balance(self):
        points=pupil(16384)
        lens=Prescription(720.)
        shift=lens.error(points,1.)
        # At the chosen reference plane, RMS spot size is stationary to defocus.
        self.assertAlmostEqual(np.mean(shift*np.sum(points**2,axis=1)),0.,places=6)
        np.testing.assert_allclose(lens.error(points,2.),shift/8)
        self.assertLess(shift[0],0.)
        self.assertGreater(shift[-1],0.)

    def test_bad_inputs(self):
        for x in (np.nan,1601,-np.inf):
            with self.assertRaises(ValueError):
                Prescription(x)
        with self.assertRaises(ValueError):
            pupil(100,2)

    def test_chromatic_fringe_reverses(self):
        p=pupil(1000)
        model=Prescription(axial=200)
        def spread(index,focus,channel):
            xy=model.rays(p,focus,1.2,channel)[index]
            return np.sum(xy**2)
        self.assertGreater(spread(0,NEAR,1),spread(0,NEAR,0))
        self.assertLess(spread(1,FAR,1),spread(1,FAR,0))
        np.testing.assert_allclose(model.error(p,2,0),.5*model.error(p,1,0))
