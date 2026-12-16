"""Exercise actual shutter access order, including the short final interval."""
from concurrent.futures import ThreadPoolExecutor
import unittest

from key_window import KeyWindow


class StreamingTests(unittest.TestCase):
    def test_shutters(self):
        with ThreadPoolExecutor(1) as pool:
            for step in (1,2,6,148,149):
                jobs=list(range(0,149,step))+[149]
                for samples,shutter in ((1,0),(4,90),(9,360)):
                    calls=[]
                    def load(job):
                        calls.append(job)
                        return job
                    window=KeyWindow(pool,load,jobs)
                    for frame in range(150):
                        for k in range(samples):
                            t=frame+((k+.5)/samples-.5)*shutter/360
                            j=min(max(0,int(t//step)),len(jobs)-2)
                            self.assertEqual((window[j],window[j+1]),tuple(jobs[j:j+2]))
                    self.assertEqual(calls,jobs)
                    self.assertLessEqual(window.peak,7)

    def test_access_errors(self):
        with ThreadPoolExecutor(1) as pool:
            with self.assertRaises(ValueError):
                KeyWindow(pool,int,[])
            window=KeyWindow(pool,int,list(range(5)),ahead=1)
            with self.assertRaises(IndexError):
                window[-1]
            with self.assertRaises(ValueError):
                window[2]
            self.assertEqual([window[i] for i in range(4)],list(range(4)))
            with self.assertRaises(ValueError):
                window[0]
            self.assertEqual(window[1],1)

    def test_worker_exception(self):
        with ThreadPoolExecutor(1) as pool:
            window=KeyWindow(pool,int,['invalid'])
            with self.assertRaises(ValueError):
                window[0]
