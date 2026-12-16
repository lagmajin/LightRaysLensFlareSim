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

    def test_pupil_and_psf(self):
        from plaza_walk import VisualResponse
        model=VisualResponse()
        a=model.pupil(0.,1/30)
        b=model.pupil(1.65,1/30)
        c=model.pupil(1.65,1.)
        self.assertTrue(3.8<c<b<a)
        self.assertLess(a-b,.1)
        self.assertGreater(model.pupil(0.,1.),c)
        np.testing.assert_allclose(ocular(True).sum((0,1),dtype='d'),1,atol=1e-6)
        self.assertGreater(ocular(True)[R,R,0],ocular()[R,R,0])

    def test_trace_follows_gaze_and_recovers(self):
        from plaza_walk import Retina
        retina=Retina()
        scene=np.zeros((H,W,3),'f')
        scene[180:220,280:320]=200
        retina.update(scene,(300,200),1.)
        scene.fill(0)
        gain,trail=retina.update(scene,(500,400),.04)
        self.assertGreater(trail[400,500,0],.15)
        self.assertEqual(trail[200,300,0],0)
        self.assertLess(gain[400,500,0],.6)
        gain,trail=retina.update(scene,(500,400),.6)
        self.assertLess(trail.max(),.001)
        self.assertLess(gain[400,500,0],.85)
        gain,_=retina.update(scene,(500,400),8.)
        self.assertGreater(gain.min(),.999)
