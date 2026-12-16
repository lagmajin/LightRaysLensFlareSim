from pathlib import Path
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

    def test_styles(self):
        for style,n in [('cross',4),('six',6),('fine',9),('scope',8)]:
            model=Night(style=style)
            self.assertEqual(model.blades,n)
            self.assertTrue(np.isfinite(model.kernel).all())
        self.assertGreater(model.kernel[320,500,2],model.kernel[320,500,0])
        self.assertEqual(model.kernel[500,320,2],0)

    def test_veil_only(self):
        frame=lamp(240)
        result=Night(gain=0,veil=1).apply(frame)
        self.assertGreater(result[120,400].sum(),result[120,600].sum())
        np.testing.assert_array_equal(result[120,240],frame[120,240])

    @unittest.skipUnless(Path(__file__).with_name('ray_bundle.so').exists(),'make ray_bundle.so')
    def test_opposite_ghost_motion(self):
        from night_video import Track,reflection_field
        def center(x):
            t=Track(np.array([x,122]),46.,np.ones(3),np.zeros(2),4)
            field=reflection_field((720,1280),[t],6,13.,1.,0)
            weights=field[:,640:].sum((0,2))
            self.assertGreater(weights.sum(),0)
            return np.average(np.arange(640),weights=weights)
        self.assertGreater(center(300),center(500))

    def test_extended_source(self):
        from night_optics import extended_source
        point=np.zeros((65,65,3),'f')
        point[32,32]=1
        result=extended_source(point,[10,3])
        self.assertGreater(result[32,35,0],result[35,32,0])
        np.testing.assert_allclose(result.sum((0,1)),1,atol=1e-5)
        model=Night(finite=True)
        model.apply(lamp(120))
        previous=model.tracker.tracks[0].spread.copy()
        frame=lamp(121)
        cv.circle(frame,(121,120),7,(255,255,255),-1)
        raw=detect(frame,extent=True)[0][-1]
        model.apply(frame)
        np.testing.assert_allclose(model.tracker.tracks[0].spread,.8*previous+.2*raw)

    def test_sensor_field(self):
        from night_optics import VideoField
        from unittest.mock import Mock
        field=VideoField('six',6,7.,3)
        # The SDR code discards the pupil's throughput, already in the input.
        def response(u,v,bands):
            k=np.zeros((257,257,3),'f')
            k[128,128+round(20*u)]=1
            return k,.25
        field.wave.diffraction=Mock(side_effect=response)
        left=field.lookup((360,640),(0,180))
        right=field.lookup((360,640),(639,180))
        self.assertEqual(field.wave.diffraction.call_count,9)
        self.assertLess(left[128,:,0].argmax(),128)
        self.assertGreater(right[128,:,0].argmax(),128)
        np.testing.assert_allclose(left.sum(axis=(0,1),dtype='d'),1,atol=1e-5)
