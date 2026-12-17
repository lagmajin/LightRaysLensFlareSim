import unittest
import numpy as np

from festoon import strand,pose,NEAR,FAR,W,H,MARGIN


class LampTests(unittest.TestCase):
    def test_emissive_rgba(self):
        a=strand()
        self.assertEqual(a.shape,(H+2*MARGIN,W+2*MARGIN,4))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreaterEqual(a.min(),0)
        self.assertGreater(a[:,:,:3].max(),100)
        self.assertEqual(a[:,:,3].max(),1.)
        self.assertTrue(np.any((a[:,:,3]>0)&(a[:,:,3]<1)))
        np.testing.assert_array_equal(a,strand())

    def test_focus_and_position(self):
        d,x=np.array([pose(i/149) for i in range(150)]).T
        self.assertAlmostEqual(d[0],NEAR)
        self.assertAlmostEqual(d[-1],FAR)
        self.assertTrue(np.all(np.diff(d)>=0))
        self.assertTrue(np.all(np.diff(x)<0))
        self.assertLess(np.abs(x-W/2).max()+64,MARGIN)

    def test_low_and_high_budget(self):
        from unittest.mock import Mock
        from festoon import Sampling
        low,high=Mock(),Mock()
        low.linear.return_value=.8
        high.linear.return_value=1.2
        scene=Mock()
        scene.split.return_value=(low,high)
        renderer=Sampling(scene,4096,512,.4)
        self.assertEqual(renderer.linear(NEAR,300,None),2.)
        scene.split.assert_called_once_with(.4)
        self.assertEqual(low.linear.call_args.args[3],512)
        self.assertTrue(high.linear.call_args.kwargs['sparse'])
        with self.assertRaises(ValueError):
            Sampling(scene,512,1024)

    def test_pair_spacing(self):
        from benchmark_festoon import timeline
        frames=timeline(150,True)
        self.assertEqual((frames[0],frames[-1],len(frames)),(0,149,20))
        self.assertTrue(np.all(np.diff(frames)[::2]==1))
        self.assertTrue(np.all(np.diff(frames)[1::2]>1))
        with self.assertRaises(ValueError):
            timeline(60,True)

    def test_sweep_temporal_error_skips_gaps(self):
        from pathlib import Path
        from unittest.mock import patch
        import benchmark_festoon as bench
        from benchmark_pupil import summary

        def constant(*args,**kwargs):
            return np.zeros((2,2,3),np.uint8)

        with patch.object(bench,'setup'),patch.object(bench,'Sampling') as sampler, \
                patch.object(bench,'display',side_effect=constant):
            rows=list(bench.measure(Path('.'),0,sweep=True))
            self.assertEqual(sampler.call_count,5)
        values=[row['T0.4']['delta'] for row in rows]
        self.assertEqual(values,[None,0.]*10)
        rows[-2]['T0.4']['maximum']=5
        self.assertEqual(summary(rows)['T0.4']['peak_frame'],148)

    def test_dense_comparison_budgets(self):
        from pathlib import Path
        from unittest.mock import patch
        import benchmark_festoon as bench
        with patch.object(bench,'setup'),patch.object(bench,'Sampling') as sampler, \
                patch.object(bench,'display',return_value=np.zeros((1,1,3),np.uint8)):
            row=next(bench.measure(Path('.'),0,dense=True))
            self.assertEqual([c.args[1:] for c in sampler.call_args_list],
                             [(65536,),(4096,),(16384,),(16384,1024),(65536,1024)])
            self.assertIn('bright65536',row)
            with self.assertRaises(ValueError):
                next(bench.measure(Path('.'),0,dense=True,sweep=True))
