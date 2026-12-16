from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import sunlight


class GhostCache(unittest.TestCase):
    @patch('sunlight.key')
    def test_reuse_and_rebuild(self,trace):
        trace.return_value=np.ones((sunlight.H,sunlight.W,3),'f')
        with tempfile.TemporaryDirectory() as temp:
            job=((6,.2,100.),Path(temp))
            sunlight.cached_key(job)
            np.testing.assert_array_equal(sunlight.cached_key(job),trace.return_value)
            trace.assert_called_once()
            next(Path(temp).glob('*.npy')).write_bytes(b'broken')
            sunlight.cached_key(job)
            sunlight.cached_key(((6,.2,0.),Path(temp)))
            self.assertEqual(trace.call_count,3)
