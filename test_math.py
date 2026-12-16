import unittest

import numpy as np

from daylight import pupil_intensity
from lens import PAIRS, trace


class Reductions(unittest.TestCase):
    def test_asymmetric_pupil_including_nyquist(self):
        pupil=np.random.default_rng(42).normal(size=(31,25)).astype('f')
        reference=np.fft.fftshift(abs(np.fft.fft2(pupil,s=(64,64)))**2)
        np.testing.assert_allclose(pupil_intensity(pupil,64),reference,
                                   rtol=2e-5,atol=.003)

    def test_shared_thin_film(self):
        cache={}
        for pair in PAIRS:
            args=((.19,-.08),pair,500,4096,5.6,6,33,.65)
            serial=trace(*args,film_nm=100)
            shared=trace(*args,film_nm=100,_cache=cache)
            for a,b in zip(serial,shared):
                np.testing.assert_array_equal(a,b)
