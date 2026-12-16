import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import optical_path as path
from temporal_lod import allocate,adaptive_nodes,MAX_GAP
from train_lod import power


class TemporalTests(unittest.TestCase):
    def test_budget(self):
        for latitude in [.1,.5,.8]:
            a=adaptive_nodes(latitude,76)
            self.assertEqual(len(a),len(path.knots()))
            self.assertLessEqual(a[1],2)
            self.assertLessEqual(149-a[-2],2)
            np.testing.assert_array_equal(a[[0,-1]],[0,149])
            self.assertTrue(np.all((np.diff(a)>=1)&(np.diff(a)<=MAX_GAP)))
            np.testing.assert_array_equal(a,adaptive_nodes(latitude,76))

    def test_priority(self):
        signal=np.ones(60)
        signal[20:40]=1e6
        nodes=allocate(signal,30)
        self.assertGreater(np.count_nonzero((nodes>=20)&(nodes<40)),15)
        np.testing.assert_array_equal(allocate(signal,60),np.arange(60))

    def test_guard_infeasible(self):
        with self.assertRaises(ValueError):
            allocate(np.ones(16),4,guard=True)

    def test_invalid(self):
        for scores,b in [(np.zeros(40),4),(np.zeros(10),11),([1,2,3,np.nan],4),
                         ([1,2,3,-1],4)]:
            with self.assertRaises(ValueError):
                allocate(scores,b)

    def test_fourth_difference(self):
        np.testing.assert_array_equal(power(np.array([i**3]) for i in range(10)),np.zeros(10))
        np.testing.assert_array_equal(power(np.array([i**4]) for i in range(10)),np.full(10,576))

    def test_reduced_budget_round_trip(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(path,'SHAPE',(2,3,3)):
            model=Path(folder)/'path.npz'
            for budget in (48,60):
                nodes=adaptive_nodes(.5,budget)
                self.assertEqual(nodes.size,budget)
                self.assertLessEqual(np.diff(nodes).max(),MAX_GAP)
                self.assertLessEqual(nodes[1],2)
                self.assertGreaterEqual(nodes[-2],147)
                fields=np.ones((budget,2,3,3),np.float16)
                np.savez(model,nodes=nodes,fields=fields,signature=path.signature(.5))
                loaded=path.OpticalPath(model,.5)
                np.testing.assert_array_equal(loaded.nodes,nodes)
                for t in (1,75.5,148):
                    np.testing.assert_allclose(loaded.evaluate(t)*path.SCALE,1,atol=1e-6)
                np.savez(model,nodes=nodes,fields=fields[:-1],signature=path.signature(.5))
                with self.assertRaises(ValueError):
                    path.OpticalPath(model,.5)

    def test_invalid_budget(self):
        for adaptive,budget in ((False,48),(True,47),(True,77)):
            with self.assertRaises(ValueError):
                path.compile_path(.5,None,adaptive=adaptive,budget=budget)

    def test_model_nodes(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(path,'SHAPE',(2,3,3)):
            model=Path(folder)/'path.npz'
            nodes=adaptive_nodes(.5,76)
            fields=np.zeros((76,2,3,3),np.float16)
            np.savez(model,nodes=nodes,fields=fields,signature=path.signature(.5))
            np.testing.assert_array_equal(path.OpticalPath(model,.5).nodes,nodes)
            for bad in [nodes[::-1],nodes[:-1],nodes.astype(float),np.zeros_like(nodes)]:
                np.savez(model,nodes=bad,fields=fields,signature=path.signature(.5))
                with self.assertRaises(ValueError):
                    path.OpticalPath(model,.5)
