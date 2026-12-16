import unittest
import numpy as np
from daylight import diffraction, illuminate


class OpticsTest(unittest.TestCase):
    def test_blades(self):
        y,x = np.mgrid[-128:129,-128:129]
        angle = np.arctan2(y,x)
        radius = np.hypot(x,y)
        for blades, rays in [(6,6),(7,14),(8,8)]:
            kernel = diffraction(blades,wavelengths=[550])
            np.testing.assert_allclose(kernel.sum((0,1),dtype=float),1,atol=1e-6)
            ring = kernel[:,:,1]*(radius>12)*(radius<48)
            modes = [abs(np.sum(ring*np.exp(1j*k*angle))) for k in range(1,21)]
            self.assertEqual(np.argmax(modes)+1,rays)

    def test_scale(self):
        def peak(fstop,nm):
            return diffraction(fstop=fstop,wavelengths=[nm])[128,128,1]
        self.assertGreater(peak(8,550),peak(16,550))
        self.assertGreater(peak(11,450),peak(11,650))

    def test_light_lost_outside_sensor(self):
        kernel = diffraction(wavelengths=[550])
        frame = np.zeros((300,300,3))
        illuminate(frame,(150.25,150.5),kernel,1)
        np.testing.assert_allclose(frame.sum((0,1)),1,atol=1e-5)
        frame.fill(0)
        illuminate(frame,(0,0),kernel,1)
        self.assertTrue(np.all(frame.sum((0,1))<.75))


class OrderingTest(unittest.TestCase):
    def test_slow_first_frame(self):
        from threading import Event
        from daylight import ordered_frames
        second_ready = Event()

        def process(index):
            if index == 0:
                self.assertTrue(second_ready.wait(timeout=5))
            if index == 1:
                second_ready.set()
            return index

        jobs = ((i,) for i in range(12))
        self.assertEqual(list(ordered_frames(jobs, process, 2)), list(range(12)))


class StarburstTest(unittest.TestCase):
    def test_windowed_psf(self):
        from starburst import soften_boundary
        kernel=soften_boundary(diffraction(8,16,3,12,wavelengths=[550]))
        np.testing.assert_allclose(kernel.sum((0,1),dtype=float),1,atol=1e-6)
        self.assertFalse(kernel[[0,-1]].any())
        self.assertFalse(kernel[:,[0,-1]].any())
        self.assertTrue(np.all(kernel>=0))

    def test_curved_blades_repeat_and_conserve_flux(self):
        from starburst import clip_pupil
        options=dict(curvature=.16,tolerance=.85,wavelengths=[550])
        axis=clip_pupil(0,.5,.5)
        edge=clip_pupil(.5,.25,.5)
        a=diffraction(transmission=axis,**options)
        b=diffraction(transmission=edge,**options)
        np.testing.assert_array_equal(b,diffraction(transmission=edge,**options))
        self.assertGreater(np.abs(a-b).sum(),.01)
        np.testing.assert_allclose(b.sum((0,1),dtype=float),1,atol=1e-6)
        with self.assertRaises(ValueError):
            diffraction(curvature=-1)

    def test_develop_is_monotone(self):
        from starburst import develop
        x=np.geomspace(1e-6,1e6,10000,dtype='f')[:,None]
        codes=develop(x)
        self.assertTrue((np.diff(codes.astype(int),axis=0)>=0).all())
        self.assertTrue((codes[-1]==255).all())
