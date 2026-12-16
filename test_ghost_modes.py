import unittest

import cv2 as cv
import numpy as np

from ghost_modes import compress,compose,motion,reconstruct


class GhostModes(unittest.TestCase):
    def test_flat_field_and_padding(self):
        image=np.full((60,96,3),[.01,1,2],'f')
        for mode in ('haar','dct'):
            low=compress(image,mode)
            out=np.zeros_like(image)
            compose(out,{0:[.2,1,3]},[low],mode)
            np.testing.assert_allclose(out,image*[.2,1,3],atol=5e-6)

    def test_haar_ll(self):
        image=np.random.default_rng(8).random((20,28,3),dtype='f')
        ref=image.reshape(5,4,7,4,3).mean(axis=(1,3))
        np.testing.assert_allclose(compress(image,'haar'),ref,atol=1e-6)

    def test_mixed_keys(self):
        rng=np.random.default_rng(7)
        images=rng.random((2,32,64,3),dtype='f')
        for mode in ['haar','dct']:
            out=np.zeros_like(images[0])
            low=[compress(image,mode) for image in images]
            compose(out,{0:[1,2,3],1:[2,3,4]},low,mode)
            self.assertGreaterEqual(out.min(),0)
            self.assertTrue(np.isfinite(out).all())

    def test_irregular_key_spacing(self):
        a=np.ones((64,64,3),'f')
        for method in ['linear','motion']:
            layers=reconstruct([0,6,10,11],[0,2,3],[a,a*3,a*4],method)
            self.assertIs(layers[0],a)
            np.testing.assert_allclose(layers[1],2.2,atol=1e-6)
            np.testing.assert_array_equal(layers[-1],a*4)
            np.testing.assert_array_equal(motion(a*0,a*0,.5),a*0)

    def test_moving_light(self):
        y,x=np.mgrid[:192,:256]
        def light(center):
            q=np.exp(-((x-center)**2+(y-92)**2)/450).astype('f')
            return cv.merge((q,q,q))
        a,b=light(110),light(134)
        target=light(122)
        moved=motion(a,b,.5)
        self.assertLess(np.mean((target-moved)**2),np.mean((target-(a+b)/2)**2))
        self.assertIs(motion(a,b,0),a)
        self.assertIs(motion(a,b,1),b)

    def test_dct_high_band_removed(self):
        x=np.arange(64,dtype=float)
        wave=np.cos(np.pi*21*(x+.5)/64)
        image=np.broadcast_to(1+.8*wave[None,:,None],(32,64,3)).astype('f')
        np.testing.assert_allclose(compress(image,'dct'),1.,atol=1e-6)
