import unittest

import cv2 as cv
import numpy as np

from night_video import Tracker,Night,detect


def lamp(x):
    frame=np.zeros((360,640,3),np.uint8)
    cv.circle(frame,(x,120),5,(255,255,255),-1)
    return frame


class NightTests(unittest.TestCase):
    def test_no_source(self):
        for value in (0,70,255):
            self.assertEqual(detect(np.full((360,640,3),value,np.uint8)),[])

    def test_moving_and_occluded(self):
        tracker=Tracker()
        for x in range(100,130,2):
            tracks=tracker.update(lamp(x))
            self.assertEqual(len(tracks),1)
            self.assertLess(np.linalg.norm(tracks[0].pos-[x,120]),1)
        self.assertEqual(tracker.update(np.zeros_like(lamp(0))),[])
        self.assertEqual(tracker.update(lamp(134))[0].age,1)

    def test_cut(self):
        tracker=Tracker()
        tracker.update(lamp(100))
        image=np.maximum(lamp(102),80)
        self.assertEqual(tracker.update(image)[0].age,4)

    def test_identity_and_locality(self):
        model=Night(gain=0)
        frame=lamp(40)
        np.testing.assert_array_equal(model.apply(frame),frame)
        model.gain=1
        enhanced=model.apply(frame)
        self.assertTrue(np.all(enhanced>=frame))
        self.assertGreater(int(enhanced.sum()),int(frame.sum()))
        np.testing.assert_array_equal(enhanced[:,200:],frame[:,200:])
