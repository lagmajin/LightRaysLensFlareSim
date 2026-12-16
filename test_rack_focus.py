from pathlib import Path
import unittest

import numpy as np

from rack_focus import NEAR,FAR,W,H,PAD,POST,Rack,aperture,integral,radius,shot


class FocusTests(unittest.TestCase):
    def test_coc(self):
        self.assertAlmostEqual(radius(FAR,FAR,1.2),0)
        self.assertGreater(radius(FAR,NEAR,1.2),0)
        self.assertLess(radius(NEAR,FAR,1.2),0)
        self.assertAlmostEqual(radius(FAR,NEAR,2.4)*2,radius(FAR,NEAR,1.2))
        focus=[shot(t)[0] for t in np.linspace(0,1,150)]
        self.assertTrue(np.all(np.diff(focus)>=0))

    def test_pupil_area(self):
        for blades in (0,6,9):
            strips=aperture(1024,blades,12)
            area=np.maximum(0,strips[:,1]-strips[:,0]).mean()*2
            target=np.pi if not blades else .5*blades*np.sin(2*np.pi/blades)
            self.assertAlmostEqual(area,target,delta=.001)

    @unittest.skipUnless(Path(__file__).with_name('bokeh.so').exists(),'make bokeh.so')
    def test_occlusion(self):
        rack=Rack(np.zeros((64,128,3),'f'),(0,0),1,strips=32)
        rack.far=integral(np.ones((H+2*PAD,W+2*PAD,3),'f'))
        rack.near=integral(np.zeros((H+2*PAD,POST+3,3),'f'))
        x=W//2
        near=rack.linear(NEAR,x)
        far=rack.linear(FAR,x)
        self.assertTrue(np.isfinite(far).all())
        np.testing.assert_allclose(far[:,0],1,atol=1e-5)
        np.testing.assert_allclose(far[:,x],0)
        self.assertLess(near[H//2,x+POST//2-6,0],.001)
        self.assertGreater(far[H//2,x+POST//2-6,0],.1)
        with self.assertRaises(ValueError):
            rack.linear(0,x)
