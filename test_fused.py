from pathlib import Path
import unittest

import cv2 as cv
import numpy as np

from canal import display
from fused import Fused,nodes


class Shutter(unittest.TestCase):
    def test_moments(self):
        for n in range(3,65):
            offsets=((np.arange(n)+.5)/n-.5)*.75
            for power in range(4):
                self.assertAlmostEqual((offsets**power).mean(),
                                       (np.array(nodes(n,270))**power).mean())


@unittest.skipUnless(Path(__file__).with_name('fused_hdr.so').exists(),'make fused_hdr.so')
class FusedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sky=np.random.default_rng(412).random((7,13,3),dtype='f')
        cls.engine=Fused(cls.sky,2)

    def test_encode_boundaries(self):
        x=np.r_[0.,np.geomspace(1e-9,1e12,300000)].astype('f')
        out=self.engine.encode(x,4)
        self.assertLessEqual(abs(out.astype(int)-display(x/4)).max(),1)
        self.assertTrue(np.all(np.diff(out.astype(int))>=0))

    def test_wrap_and_accumulation(self):
        y,x=np.mgrid[:13:4,:17:4].astype('f')
        maps=[(x-3.25,y+5.125),(x+10.5,y-9.75)]
        out=np.ones((12,16,3),'f')
        self.engine.gather(out,maps,4)
        ref=np.ones_like(out)
        v,u=np.mgrid[:12,:16].astype('f')
        for a,b in maps:
            mx,my=[cv.remap(c,u/4,v/4,cv.INTER_LINEAR) for c in (a,b)]
            ref+=2*cv.remap(self.sky,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
        np.testing.assert_allclose(out,ref,atol=1e-6)

    def test_response(self):
        planes=np.random.default_rng(54).random((3,100,120,3),dtype='f')
        for gain,scatter in [(0,0),(0,1),(4,.013),(30,.5)]:
            expected=display((1-scatter)*planes[0]+scatter*planes[1]+gain*planes[2])
            out=self.engine.develop(planes,gain,scatter)
            self.assertLessEqual(abs(out.astype(int)-expected).max(),1)

    def test_bad_buffers(self):
        with self.assertRaises(ValueError):
            self.engine.gather(np.zeros((16,16,3),'f'),np.zeros((2,2,4,4)),2)
        with self.assertRaises(ValueError):
            self.engine.develop(np.zeros((3,4,4,3),'d'),1,1)
