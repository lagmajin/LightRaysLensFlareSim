import unittest
import numpy as np
from daylight import diffraction
from wear import light_surface, pupil_mask, surface


class WearTest(unittest.TestCase):
    def test_independent_patterns(self):
        shape = (270,480)
        dust = surface(shape,1,0,881)
        scratches = surface(shape,0,1,881)
        np.testing.assert_allclose(surface(shape,.6,.4,881),dust*.6+scratches*.4,atol=1e-6)
        self.assertFalse(np.array_equal(dust,surface(shape,1,0,882)))
        self.assertFalse(surface(shape,0,0,881).any())

    def test_repeatable_response(self):
        shape = (270,480)
        y,x = np.mgrid[:270,:480].astype('f')
        def render(center):
            plate = np.zeros((*shape,3),'f')
            light_surface(plate,surface(shape,.8,.9,881),center,np.ones(3)*800000,(x,y))
            return plate
        first = render((60,90))
        self.assertFalse(np.array_equal(first,render((400,120))))
        np.testing.assert_array_equal(first,render((60,90)))

    def test_pupil(self):
        np.testing.assert_array_equal(pupil_mask(0,0,881),1)
        mask = pupil_mask(1,1,881)
        self.assertTrue(np.all((mask>=0)&(mask<=1)))
        worn = diffraction(wavelengths=[550],transmission=mask)
        self.assertFalse(np.array_equal(worn,diffraction(wavelengths=[550])))
        np.testing.assert_allclose(worn.sum(axis=(0,1),dtype=float),1,atol=1e-6)


class LensSurfaceTests(unittest.TestCase):
    def test_modes(self):
        from wear import LensSurface
        surface = LensSurface((180,320),881)
        y,x = np.indices((180,320),dtype='f')
        image = np.stack((x/320,y/180,x*0+.3),axis=2)
        def render(values, source=(125,75)):
            return surface.shade(image,source,.7,.3,values)
        np.testing.assert_array_equal(render(np.zeros(5)),image)
        for mode in np.eye(5):
            result=render(mode)
            self.assertFalse(np.array_equal(result,image))
            self.assertTrue(np.isfinite(result).all())
            self.assertGreaterEqual(result.min(),0)
        both=render(np.ones(5))
        self.assertFalse(np.array_equal(both,render(np.ones(5),(270,130))))
        np.testing.assert_array_equal(both,render(np.ones(5)))
