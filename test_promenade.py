import unittest

import cv2 as cv
import numpy as np

from promenade import Scene,W,H,N,camera


class PromenadeTests(unittest.TestCase):
    def test_pan_coverage_and_motion(self):
        scene=Scene()
        h,w=scene.image.shape[:2]
        dst=np.float64([[[0,0],[W-1,0],[0,H-1],[W-1,H-1]]])
        positions=[]
        for t in np.linspace(0,1,N):
            matrix=camera(w,h,t)
            src=cv.perspectiveTransform(dst,np.linalg.inv(matrix))
            self.assertTrue(np.all((src>=2)&(src<[w-2,h-2])))
            positions.append(cv.perspectiveTransform(scene.pos[None],matrix)[0])
        self.assertLess(np.abs(np.diff(positions,axis=0)).max(),4)
        a,b=scene.frame(75)
        self.assertTrue(np.all(b>=a))
        self.assertGreater(np.count_nonzero(b-a),5000)
        np.testing.assert_array_equal(b,scene.frame(75)[1])
        scene.gain=0
        np.testing.assert_array_equal(a,scene.frame(75)[1])
