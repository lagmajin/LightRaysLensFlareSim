"""Measure native accumulation on 15 linear ghost images without video I/O."""
import argparse
from hashlib import sha256
import json
from time import perf_counter

import cv2 as cv
import numpy as np

import bundle_trace
from sunlight import N,separate


def measure(hdr):
    lat=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])[2]
    times=[]
    hashes=set()
    for _ in range(3):
        start=perf_counter()
        frames=[bundle_trace.key((i,lat,100.),3) for i in range(0,N,10)]
        times.append(perf_counter()-start)
        hashes.add(sha256(np.stack(frames)).hexdigest())
    if len(hashes)!=1:
        raise RuntimeError('Inconsistent linear ghost output')
    return dict(seconds=times,linear_sha256=hashes.pop())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    print(json.dumps(measure(parser.parse_args().hdr),indent=2))
