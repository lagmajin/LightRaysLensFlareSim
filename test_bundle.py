"""Geometry, spectral energy, native ABI and cache regression tests."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmark_kernel import reflectance_error
import bundle_trace as bundle
from lens import PAIRS,ghost_layer,steps
from spectral_filter import restore
from sunlight import prepared_key


class BundleTests(unittest.TestCase):
    def test_simd_opt_in(self):
        with patch.dict(os.environ,LUMA_EXPERIMENTAL_AVX512='0'), patch.object(bundle,'library') as lib:
            self.assertEqual(bundle.simd_mode(),1)
            lib.assert_not_called()
            os.environ['LUMA_EXPERIMENTAL_AVX512']='1'
            self.assertEqual(bundle.simd_mode(False),0)
            lib.return_value.bundle_avx512.return_value=0
            with self.assertRaisesRegex(RuntimeError,'AVX-512F'):
                bundle.simd_mode()
            lib.return_value.bundle_avx512.return_value=1
            self.assertEqual(bundle.simd_mode(),2)

    def test_prefix_tree(self):
        tree=bundle.tree()
        paths=[]
        def descend(i,path,sign):
            if i==-1:
                paths.append(tuple(path))
            elif i!=-2:
                surface,forward,a,b=tree[i]
                self.assertEqual(forward,sign)
                descend(a,path+[(surface,False)],sign)
                descend(b,path+[(surface,True)],-sign)
        descend(0,[],1)
        self.assertCountEqual(paths,[steps(pair) for pair in PAIRS])
        self.assertLess(len(tree),sum(len(p) for p in paths))
        for invalid in [(),((0,4),),(PAIRS[0],PAIRS[0])]:
            with self.assertRaises(ValueError):
                bundle.tree(invalid)

    def test_film_table(self):
        m=reflectance_error()
        self.assertLess(m['max_abs_sampled'],2e-6)
        self.assertLess(m['reverse_difference'],1e-6)
        for nm in [400.,550.,720.]:
            _,t=bundle.materials(nm,100.,2048)
            for i in [0,1,2,3,5,6]:
                self.assertAlmostEqual(t[i,0],1.)
                self.assertTrue(np.all((t[i]>=0)&(t[i]<=1)))

    def test_filter_invariants(self):
        image=np.random.default_rng(41).random((32,48,3),dtype='f')*1.e-8
        for s in (3,4):
            for method in ('none','linear','neural'):
                a=restore(image,s,method)
                self.assertTrue(np.all(a>=0))
                np.testing.assert_array_equal(restore(image*8,s,method),a*8)
                np.testing.assert_array_equal(restore(image*0,s,method),image*0)

    @patch('sunlight.trace_key')
    def test_cache_keeps_unfiltered_key(self,mock):
        image=np.random.default_rng(9).random((540,960,3),dtype='f')*1.e-8
        mock.return_value=image
        with tempfile.TemporaryDirectory() as d:
            job=((42,.1,100.),Path(d))
            filtered=prepared_key(job,'split3','neural')
            raw=prepared_key(job,'split3','none')
            self.assertEqual(mock.call_count,1)
            self.assertTrue(np.any(filtered!=raw))
            np.testing.assert_array_equal(raw,image)


@unittest.skipUnless(Path(__file__).with_name('ray_bundle.so').exists(),'make ray_bundle.so')
class NativeTests(unittest.TestCase):
    def test_experimental_width(self):
        lib=bundle.library()
        if not (lib.bundle_avx2() and lib.bundle_avx512()):
            self.skipTest('Needs both instruction sets')
        for count,strata in [(4099,1),(12288,3),(12288,4)]:
            for source in [(96,54),(-5,22)]:
                with patch.dict(os.environ,LUMA_EXPERIMENTAL_AVX512='0'):
                    ref=bundle.layer((108,192),source,count=count,strata=strata)
                with patch.dict(os.environ,LUMA_EXPERIMENTAL_AVX512='1'):
                    wide=bundle.layer((108,192),source,count=count,strata=strata)
                np.testing.assert_array_equal(wide,ref)

    def test_all_paths(self):
        # Verify the complete and individual branches against the NumPy tracer.
        for pos in [(96,54),(28,40),(213,-7)]:
            options=dict(count=4099,bands=1,blades=7,fstop=8,rotation=13.,film_nm=100.)
            pieces=[]
            for pair in PAIRS:
                with patch('lens.PAIRS',(pair,)):
                    ref=ghost_layer((108,192),pos,**options)
                out=bundle.layer((108,192),pos,pairs=(pair,),**options)
                self.assertLessEqual(np.linalg.norm(ref-out),np.linalg.norm(ref)*2e-5+1e-17)
                pieces.append(out)
            np.testing.assert_allclose(sum(pieces),bundle.layer((108,192),pos,**options),
                                       atol=1e-15,rtol=2e-5)

    def test_geometry_and_coating(self):
        for film,blades,fstop in [(0.,6,4.),(100.,7,11.),(145.,9,16.)]:
            cfg=dict(count=12288,bands=5,blades=blades,fstop=fstop,rotation=-21.,film_nm=film)
            for pos in [(96,54),(6,12)]:
                expected=ghost_layer((108,192),pos,**cfg)
                out=bundle.layer((108,192),pos,**cfg)
                self.assertLess(np.linalg.norm(out-expected)/np.linalg.norm(expected),2e-5)
                np.testing.assert_array_equal(out,bundle.layer((108,192),pos,simd=False,**cfg))

    def test_deterministic_strata(self):
        for s in (3,4):
            args=dict(shape=(108,192),source=(54,46),count=12288,strata=s)
            x=bundle.layer(**args)
            self.assertTrue(np.all(np.isfinite(x)))
            self.assertGreater(x.sum(),0.)
            np.testing.assert_array_equal(x,bundle.layer(**args))

    def test_average_over_all_offsets_recovers_full_pupil(self):
        args=dict(shape=(108,192),source=(54,46),count=12288)
        full=bundle.layer(**args)
        pupil=bundle.samples(args['count'])
        for strata in (3,4):
            total=np.zeros_like(full,dtype=float)
            for offset in range(strata):
                shifted=tuple(np.roll(axis,-offset) for axis in pupil)
                with patch('bundle_trace.samples',return_value=shifted):
                    total+=bundle.layer(**args,strata=strata)
            error=np.linalg.norm(total/strata-full)
            self.assertLess(error,5e-7*np.linalg.norm(full))

    def test_sparse_workspace_reset(self):
        # At one pixel every contributing ray competes for a single list slot.
        import ctypes as ct
        lib=bundle.library()
        native=lib.trace_sparse
        addresses=[]
        def check(image,lit,total,rgb,w,h,*args):
            workspace=np.ctypeslib.as_array((ct.c_double*(w*h)).from_address(image))
            self.assertFalse(workspace.any())
            status=native(image,lit,total,rgb,w,h,*args)
            self.assertFalse(workspace.any())
            addresses.append((image,lit))
            return status
        with patch.object(lib,'trace_sparse',side_effect=check):
            result=bundle.layer((1,1),(.5,.5),count=4096)
        self.assertEqual(len(addresses),9)
        self.assertEqual(len(set(addresses)),1)
        self.assertGreater(result.min(),0)

    def test_invalid_inputs(self):
        for source in [(1e300,0),(1j,0),(np.nan,0)]:
            with self.assertRaises(ValueError):
                bundle.layer((20,30),source)
        for options in [dict(count=1,strata=4),dict(fstop=0),dict(blades=2),
                        dict(bands=0),dict(intervals=0),dict(rotation=np.nan)]:
            with self.assertRaises(ValueError):
                bundle.layer((20,30),(1,1),**options)


class VisualizationTests(unittest.TestCase):
    def test_common_error_scale(self):
        from bundle_reel import error_map
        a=np.array([[[2,3,1],[32,0,0],[0,0,0],[0,0,255]]],np.uint8)
        b=np.array([[[2,3,1],[31,0,0],[1,15,3],[2,3,0]]],np.uint8)
        np.testing.assert_array_equal(error_map(a,b),[[0,16,240,255]])
