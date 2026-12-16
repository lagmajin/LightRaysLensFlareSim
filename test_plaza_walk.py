import unittest
import numpy as np

from plaza_walk import Adaptation, Plaza, F, NEAR, WALL, H, W, R, ocular, offset


class WalkTests(unittest.TestCase):
    def test_adaptation_rates(self):
        eye=Adaptation()
        self.assertEqual(eye.update(0.,.1),0)
        bright=eye.update(100.,.14)
        self.assertGreater(bright,1.)
        self.assertGreater(eye.update(0.,.14),bright*.8)
        self.assertLess(eye.update(0.,4.),.03)

    def test_energy(self):
        k=ocular()
        self.assertGreaterEqual(k.min(),0.)
        np.testing.assert_allclose(k.sum((0,1),dtype='d'),1,atol=1e-6)

    def test_occlusion_and_parallax(self):
        scene=Plaza(np.ones((128,256,3),'f'))
        self.assertGreater(F*(offset(1)-offset(0))/NEAR,5*F*(offset(1)-offset(0))/WALL)
        center=(H//2+R,W//2+R)
        self.assertLess(scene.image(0)[center].max(),.1)
        np.testing.assert_allclose(scene.image(offset(1))[center],1,atol=1e-5)
        self.assertGreater(scene.inv_depth[-1,0],scene.inv_depth[0,0])
