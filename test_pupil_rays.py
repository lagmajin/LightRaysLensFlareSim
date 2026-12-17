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

    def test_ripple_is_optical_path_gradient(self):
        from rack_focus import PITCH
        p=np.column_stack((np.linspace(0,1,51),np.zeros(51)))
        lens=Prescription(ripple=.18,rings=6.5)
        for f in (1.,1.8,4.):
            def path(x):
                return lens.ripple*np.cos(2*np.pi*lens.rings*x/f)
            rho=p[:,0]
            dx=1e-6
            slope=(path(rho+dx)-path(rho-dx))/(2*dx)
            np.testing.assert_allclose(lens.error(p,f)*rho,2*f*slope/(PITCH*1e6),atol=1e-8)

    def test_chart_energy_and_sign(self):
        from bokeh_chart import spot
        points=pupil(32768)
        near=spot(points,Prescription(1200),-30)
        far=spot(points,Prescription(-1200),30)
        np.testing.assert_allclose(near.sum((0,1),dtype='d'),16,rtol=1e-5)
        np.testing.assert_allclose(near,far[::-1,::-1],atol=1e-8)

    def test_circular_intersection(self):
        from benchmark_pupil_field import overlap
        area,shift=overlap([0.,.12,2.12,3.])
        np.testing.assert_array_equal(area,[1,1,0,0])
        np.testing.assert_array_equal(shift,0.)
        with self.assertRaises(ValueError):
            overlap(-1.)
        x=np.linspace(-1,1,100001)
        for d in (.15,.5,1.,1.12,1.7):
            height=2*np.sqrt(np.maximum(0,np.minimum(1-x*x,1.12**2-(x-d)**2)))
            flux,center=overlap(d)
            self.assertAlmostEqual(float(flux),height.mean()*2/np.pi,delta=2e-5)
            self.assertAlmostEqual(float(center),np.sum(x*height)/height.sum(),delta=1e-6)
