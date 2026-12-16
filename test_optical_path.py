import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import optical_path as path


class OpticalPathTests(unittest.TestCase):
    def test_cubic_reproduction(self):
        nodes=path.knots()
        for t in (0,.25,1,30,71.2,147,148,148.75,149):
            for degree in range(4):
                value=sum(w*float(nodes[i])**degree for i,w in path.weights(nodes,t))
                self.assertAlmostEqual(value,t**degree,places=7)

    def test_no_extrapolation(self):
        for t in (-.1,150,float('nan')):
            with self.assertRaises(ValueError):
                path.weights(path.knots(),t)

    def test_model_validation_and_nonnegative(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(path,'SHAPE',(2,3,3)):
            model=Path(folder)/'test.npz'
            fields=np.zeros((len(path.knots()),*path.SHAPE),np.float16)
            fields[0]=1
            np.savez(model,fields=fields,signature=path.signature(.1))
            loaded=path.OpticalPath(model,.1)
            self.assertGreater(loaded.evaluate(0).min(),0)
            self.assertEqual(loaded.evaluate(3).min(),0)
            with self.assertRaises(ValueError):
                path.OpticalPath(model,.2)
            fields[0]=np.nan
            np.savez(model,fields=fields,signature=path.signature(.1))
            with self.assertRaises(ValueError):
                path.OpticalPath(model,.1)

    def test_deterministic_random_access(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(path,'SHAPE',(2,3,3)):
            fields=np.random.default_rng(22).random((len(path.knots()),2,3,3)).astype('e')
            model=Path(folder)/'test.npz'
            np.savez(model,fields=fields,signature=path.signature(.2))
            loaded=path.OpticalPath(model,.2)
            first=loaded.evaluate(71.25)
            loaded.evaluate(149)
            loaded.evaluate(1)
            np.testing.assert_array_equal(loaded.evaluate(71.25),first)
