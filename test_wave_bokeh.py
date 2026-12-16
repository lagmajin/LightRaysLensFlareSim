import importlib.util
import unittest
import numpy as np

from pupil_rays import Prescription
from rack_focus import PITCH
from wave_bokeh import optical_path,compare,diffraction


class WaveTests(unittest.TestCase):
    def test_slope(self):
        p=np.linspace(.01,.99,64)
        points=np.column_stack((p,p*0))
        lens=Prescription(-750,125,.33,5)
        delta=1e-6
        for c in range(3):
            for n in (1.,1.8,3.2):
                def path(x):
                    return optical_path(x,-17.,lens,n,c)
                slope=(path(p+delta)-path(p-delta))/(2*delta)
                expected=(-17+lens.error(points,n,c))*p
                np.testing.assert_allclose(2*n*slope/(PITCH*1e6),expected,atol=1e-7)

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'SciPy for wave checks')
    def test_airy_pattern(self):
        from scipy.special import j1
        rho=(np.arange(4096)+.5)/4096
        x=np.linspace(.05,10,128)
        _,power=next(diffraction(rho,np.ones((len(rho),1),complex),x))
        np.testing.assert_allclose(power[:,0],2*j1(np.pi*x)**2/x,atol=2e-7)

    @unittest.skipUnless(importlib.util.find_spec('scipy'),'SciPy for wave checks')
    def test_energy_and_focus_symmetry(self):
        a,b,total=compare([-1.,1.],Prescription(),samples=512,extent=3.)
        np.testing.assert_allclose(total,1.,atol=.01)
        np.testing.assert_allclose(a[:,0],a[:,1],atol=1e-8)
        np.testing.assert_allclose(b[:,0],b[:,1],atol=1e-8)
