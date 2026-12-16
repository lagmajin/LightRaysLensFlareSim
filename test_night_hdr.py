import unittest

import cv2 as cv
import numpy as np

from night_hdr import Lens, Panorama, frames, integrate, radial_average


class NightHDRTests(unittest.TestCase):
    def setUp(self):
        self.shape=(20,32)
        self.rgb=np.zeros((64,128,3),'f')
        self.rgb[31,0]=[1000,500,100]
        rng=np.random.default_rng(126)
        k=rng.random((7,7,3))
        self.kernel=k/k.sum((0,1))
        self.lens=Lens(self.shape,self.kernel)

    def test_full_convolution(self):
        # A non-symmetric kernel catches accidentally computing correlation.
        a=np.zeros((26,38,3),'f')
        a[4,2]=[4,5,6]
        a[17,34]=[1,0,9]
        out=self.lens.apply(a)
        for j in range(3):
            ref=cv.filter2D(a[:,:,j].astype('d'),cv.CV_64F,self.kernel[::-1,::-1,j],
                            borderType=cv.BORDER_CONSTANT)
            np.testing.assert_allclose(out[:,:,j],ref[3:-3,3:-3],atol=1e-8)
        self.assertGreater(out[1,0].sum(),0)
        self.assertLess(out[1,-1].max(),1e-10)

    def test_projection(self):
        p=Panorama(self.rgb,self.shape,floor=10)
        yaw=p.lon[0]
        pitch=np.pi/128
        lit=p.lights(yaw,pitch,3)
        np.testing.assert_allclose(lit.sum((0,1)),p.flux[0],rtol=1e-6)
        np.testing.assert_allclose(lit[12:14,18:20].mean((0,1)),p.flux[0]/4,rtol=1e-6)
        self.assertFalse(p.lights(yaw+np.pi,pitch,3).any())
        np.testing.assert_allclose(p.background(yaw,pitch),p.background(yaw-2*np.pi,pitch),atol=1e-6)

    def test_shutter_linearity(self):
        p=Panorama(self.rgb,self.shape)
        poses=[(.1,.02),(.12,.025),(.14,.03)]
        direct=np.mean([integrate(p,self.lens,[angle]) for angle in poses],axis=0)
        np.testing.assert_allclose(integrate(p,self.lens,poses),direct,atol=1e-5)

    def test_radial_average(self):
        k=radial_average(self.kernel)
        np.testing.assert_allclose(k.sum((0,1)),1)
        np.testing.assert_allclose(k,np.rot90(k))
        np.testing.assert_allclose(k[3,3],self.kernel[3,3])
        p=Panorama(self.rgb,self.shape)
        result,control=next(frames(p,(0.,0.),1.,k,count=1,compare=True))
        np.testing.assert_array_equal(result,control)

    def test_validation(self):
        for a in (self.rgb[:,:64],self.rgb.astype('B'),-self.rgb):
            with self.assertRaises(ValueError):
                Panorama(a)
        with self.assertRaises(ValueError):
            self.lens.apply(self.rgb)

    def test_field_interpolation(self):
        from field_optics import interpolate
        from night_hdr import FieldLens
        table=np.array([[self.kernel*(1-i*.06-j*.03) for i in range(5)] for j in range(5)])
        lens=FieldLens(self.shape,table)
        a=np.zeros((26,38,3),'f')
        a[5,7]=[3,2,1]
        a[19,29]=[1,2,4]
        expected=np.zeros((*self.shape,3))
        for y,x in [(5,7),(19,29)]:
            k=interpolate(table,x/37,y/25)
            expected[max(0,y-6):y+1,x-6:x+1]+=k[max(0,6-y):]*a[y,x]
        np.testing.assert_allclose(lens.apply(a),expected,atol=1e-7)
        self.assertGreater(lens.gain[0,0],lens.gain[-1,-1])

    def test_phase(self):
        from field_optics import complex_intensity
        from daylight import pupil_intensity
        a=np.arange(25,dtype='f').reshape(5,5)/25
        np.testing.assert_allclose(complex_intensity(a,0*a,550.,32),
                                   pupil_intensity(a,32),rtol=1e-5,atol=1e-5)

    def test_field_matches_uniform_kernel(self):
        from night_hdr import FieldLens
        table=np.tile(self.kernel,(3,3,1,1,1))
        field=FieldLens(self.shape,table)
        a=np.random.default_rng(57).random((26,38,3),dtype=np.float32)
        np.testing.assert_allclose(field.apply(a),self.lens.apply(a),atol=2e-7)
        np.testing.assert_allclose(field.gain,1,atol=2e-7)

    def test_wavefront_clipping(self):
        from field_optics import Wavefront
        from night_hdr import optics
        wave=Wavefront(7,2.,9.,.007)
        center=wave.response(0.,0.,33)
        np.testing.assert_allclose(center,optics(7,2.,9.,.007),atol=1e-7)
        edge=wave.response(.9,.3,5)
        self.assertGreater(edge.min(),-1e-9)
        self.assertLess(edge.sum(),center.sum())
        self.assertGreater(np.abs(edge-edge[::-1,::-1]).sum(),.001)
