import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ghost_cache import GhostCache
from lens import FOCAL, PAIRS, SURFACES, fresnel, itinerary, trace, ghost_layer


class LensTests(unittest.TestCase):
    def test_fresnel(self):
        self.assertAlmostEqual(fresnel(1,1,1,1.5),.04)
        self.assertAlmostEqual(fresnel(1,1,1.5,1),.04)
        self.assertAlmostEqual(fresnel(0,.75,1,1.5),1)

    def test_paths(self):
        self.assertEqual(len(PAIRS),15)
        for a,b in PAIRS:
            route = itinerary((a,b))
            self.assertEqual(len(route),len(SURFACES)+2*(b-a))
            self.assertEqual(route[0],0)
            self.assertEqual(route[-1],6)
            self.assertNotIn(4,(a,b))
            self.assertTrue(all(abs(i-j)==1 for i,j in zip(route,route[1:])))

    def test_focus_and_sign(self):
        for angle in (-.02,0,.02):
            x,y,w = trace((angle,0),None,550,16384,11,7,12,1.)
            self.assertGreater(len(x),300)
            self.assertAlmostEqual(np.average(x,weights=w),FOCAL*angle,delta=.01)
            self.assertLess(np.sqrt(np.mean((x-x.mean())**2+y*y)),.01)
            self.assertTrue(np.all((0<w)&(w<=1)))

    def test_zero_reflection(self):
        params = dict(count=1024,bands=1,fstop=11,blades=7,rotation=12)
        dark = ghost_layer((54,96),(24,12),coating=0,**params)
        self.assertFalse(dark.any())
        lit = ghost_layer((54,96),(24,12),coating=1,**params)
        self.assertTrue(0<lit.sum()<.1)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = dict(width=12,height=4,frames=4)
            (root/'lens.json').write_text(json.dumps(settings))
            np.save(root/'0000.npy',np.zeros((4,12,3),'f'))
            with self.assertRaises(ValueError):
                GhostCache(tmp,settings)
            np.save(root/'0003.npy',np.full((4,12,3),3,'f'))
            cache = GhostCache(tmp,settings,sigma=0)
            for i in [3,1,2,0]:
                np.testing.assert_allclose(cache.at(i),i)
            np.save(root/'0002.npy',np.full((4,12,3),4,'f'))
            cubic = GhostCache(tmp,settings,sigma=0,method='cubic')
            for i in range(3):
                midpoint = cubic.at(i+.5)
                self.assertTrue(np.all(midpoint>=np.minimum(cubic.at(i),cubic.at(i+1))))
                self.assertTrue(np.all(midpoint<=np.maximum(cubic.at(i),cubic.at(i+1))))
            with self.assertRaises(ValueError):
                GhostCache(tmp,dict(width=13))

class PathConsistency(unittest.TestCase):
    def test_paraxial_ghost_positions(self):
        # Independent small-angle check. u is dy/dz even on return paths.
        from lens import SENSOR, indices
        media = indices(550)
        angle = 1e-4
        for pair in PAIRS:
            y, u, last = 0., angle, 0.
            bounces = list(pair)
            sign = 1
            for i in itinerary(pair):
                vertex,r,_,_ = SURFACES[i]
                y += u*(vertex-last)
                last = vertex
                if not r:
                    continue
                if bounces and i==bounces[-1]:
                    bounces.pop()
                    sign *= -1
                    u = -u-2*y/r
                else:
                    ratio = (media[i]/media[i+1])**sign
                    u = ratio*u+(ratio-1)*y/r
            expected = y+u*(SENSOR-last)
            # Single chief ray launched at the origin.
            from unittest.mock import patch
            zero = np.zeros(1)
            with patch('lens.samples',return_value=(zero,zero)):
                x,_,weight = trace((angle,0),pair,550,1,11,7,12,1)
            self.assertEqual(len(weight),1,pair)
            self.assertAlmostEqual(x[0],expected,delta=2e-7,msg=str(pair))

    def test_shared_prefix_is_exact(self):
        for field in ((0.,0.),(-.28,.15)):
            cache = {}
            for pair in reversed(PAIRS):
                args = (field,pair,485,4096,8,7,12,.65)
                serial = trace(*args)
                shared = trace(*args,_cache=cache)
                for a,b in zip(serial,shared):
                    np.testing.assert_array_equal(a,b)
            self.assertGreater(len(cache),0)


class ThinFilmTests(unittest.TestCase):
    def test_zero_thickness(self):
        from lens import film_reflectance
        ci = np.linspace(.01,1.,100)
        ct = np.sqrt(1-(1-ci**2)/1.52**2)
        np.testing.assert_allclose(film_reflectance(ci,1.,1.52,550,0),
                                   fresnel(ci,ct,1.,1.52),atol=1e-12)

    def test_quarter_wave(self):
        from lens import film_reflectance
        index = np.sqrt(1.52)
        self.assertAlmostEqual(float(film_reflectance(1.,1.,1.52,550,550/(4*index),index)),0.)

    def test_reverse_and_total_reflection(self):
        from lens import film_reflectance
        ci = np.linspace(.1,1.,100)
        ct = np.sqrt(1-(1-ci**2)/1.52**2)
        np.testing.assert_allclose(film_reflectance(ci,1.,1.52,500,100),
                                   film_reflectance(ct,1.52,1.,500,100),atol=1e-12)
        self.assertEqual(film_reflectance(.3,1.52,1.,500,100),1.)

    def test_ray_power(self):
        options = dict(count=4096,bands=3,fstop=11,blades=7,rotation=12)
        args = (108,192),(96,54)
        bare = ghost_layer(*args,coating=1,**options)
        np.testing.assert_allclose(bare,ghost_layer(*args,film_nm=0,**options),rtol=1e-5)
        self.assertLess(ghost_layer(*args,film_nm=100,**options).sum(),bare.sum())
