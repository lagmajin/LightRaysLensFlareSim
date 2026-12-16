import unittest
from pathlib import Path

import numpy as np

from fused import Fused


@unittest.skipUnless(Path(__file__).with_name('fused_hdr.so').exists(),'make fused_hdr.so')
class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=Fused(np.zeros((1,1,3),'f'),2)

    def test_codes(self):
        p=np.zeros((3,1,3,3),'f')
        p[:,0,1,:]=np.array([2.**-16,2.**-16,2.**-30])[:,None]
        p[:,0,2,:]=1e9
        codes=self.engine.pack(p)
        self.assertEqual(codes[0,0,0],0)
        self.assertEqual(codes[0,1,0],1+(1<<11)+(1<<22))
        self.assertEqual(codes[0,2,0],0xffffffff)

    def test_dynamic_range(self):
        p=np.random.default_rng(42).uniform(-16,15,(3,64,160,3))
        p[2]-=14
        p=np.exp2(p).astype('f')
        packed=self.engine.pack(p)
        for gain,scatter in [(0,0),(0,1),(25,.02),(10000,.5)]:
            out=self.engine.packed_decoder(gain,scatter)(packed)
            ref=self.engine.develop(p,gain,scatter)
            self.assertLessEqual(int(abs(out.astype(int)-ref).max()),1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.engine.pack(np.ones((3,5,4,3)))
        with self.assertRaises(ValueError):
            self.engine.packed_decoder(1,0)(np.ones((3,2,3),'f'))
        with self.assertRaises(ValueError):
            self.engine.packed_decoder(-1,0)
