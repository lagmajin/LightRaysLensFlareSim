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
