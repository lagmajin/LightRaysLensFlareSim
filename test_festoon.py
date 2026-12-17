import unittest
import numpy as np

from festoon import strand,pose,NEAR,FAR,W,H,MARGIN


class LampTests(unittest.TestCase):
    def test_emissive_rgba(self):
        a=strand()
        self.assertEqual(a.shape,(H+2*MARGIN,W+2*MARGIN,4))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreaterEqual(a.min(),0)
        self.assertGreater(a[:,:,:3].max(),100)
        self.assertEqual(a[:,:,3].max(),1.)
        self.assertTrue(np.any((a[:,:,3]>0)&(a[:,:,3]<1)))
        np.testing.assert_array_equal(a,strand())

    def test_focus_and_position(self):
        d,x=np.array([pose(i/149) for i in range(150)]).T
        self.assertAlmostEqual(d[0],NEAR)
        self.assertAlmostEqual(d[-1],FAR)
        self.assertTrue(np.all(np.diff(d)>=0))
        self.assertTrue(np.all(np.diff(x)<0))
        self.assertLess(np.abs(x-W/2).max()+64,MARGIN)
