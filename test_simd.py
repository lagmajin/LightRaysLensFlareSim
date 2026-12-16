from pathlib import Path
import unittest

import numpy as np

from fused import Fused
from neural_probe import network,train


@unittest.skipUnless(Path(__file__).with_name('fused_hdr.so').exists(),'make fused_hdr.so')
class VectorTests(unittest.TestCase):
    def test_exact_with_tails_and_boundaries(self):
        sky=np.zeros((1,1,3),'f')
        ref=Fused(sky,1)
        vector=Fused(sky,2,simd=True)
        if not vector.simd:
            self.skipTest('No AVX2')
        rng=np.random.default_rng(17)
        for n in [1,2,3,4,5,6,7,8,2731,8193]:
            a=np.exp2(rng.uniform(-30,15,(3,1,n,3))).astype('f')
            a[:,0,0]=0
            words=ref.pack(a)
            for gain,scatter in [(0,0),(0,1),(25,.02),(10000,.9)]:
                np.testing.assert_array_equal(ref.develop(a,gain,scatter),
                                              vector.develop(a,gain,scatter))
                np.testing.assert_array_equal(ref.packed_decoder(gain,scatter)(words),
                                              vector.packed_decoder(gain,scatter)(words))

    def test_transition_table(self):
        engine=Fused(np.zeros((1,1,3),'f'),simd=True)
        cuts=engine.cut[engine.cut!=0xffffffff]
        x=np.stack([cuts-1,cuts,cuts+1],axis=1).view('f')
        planes=np.tile(x,(3,1,1,1))
        ref=Fused(engine.sky)
        np.testing.assert_array_equal(ref.develop(planes,0,0),engine.develop(planes,0,0))


class ProbeTests(unittest.TestCase):
    def test_learning(self):
        x=np.linspace(-1,1,10,dtype='f')[:,None]
        y=np.maximum(0,x)
        params=train(x,y,300)
        self.assertLess(np.mean((network(x,params)[2]-y)**2),.001)
