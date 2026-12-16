"""Separate spatial encoding loss from interpolation on a common set of queries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from optical_path import direct,knots,weights,SCALE,SHAPE,H,W,N
from sunlight import separate


def save(job):
    root,i,latitude=job
    np.save(root/f'f{i}.npy',direct((i,latitude)))


def spatial(image):
    small=cv.resize(image,SHAPE[1::-1],interpolation=cv.INTER_AREA)
    encoded=(small*SCALE).astype(np.float16)
    return cv.resize(encoded.astype('f')/SCALE,(W,H),interpolation=cv.INTER_CUBIC)


def measure(root):
    nodes=knots()
    errors={'spatial':0.,'temporal':0.}
    power=0.
    for i in range(N):
        if i in nodes:
            continue
        x=np.load(root/f'f{i}.npy')
        y=np.zeros_like(x)
        for j,w in weights(nodes,i):
            cv.addWeighted(y,1,np.load(root/f'f{nodes[j]}.npy'),w,0,dst=y)
        for name,est in [('spatial',spatial(x)),('temporal',y)]:
            errors[name]+=np.sum((np.maximum(est,0)-x)**2,dtype=float)
        power+=np.sum(x*x,dtype=float)
    return {k:float(np.sqrt(v/power)) for k,v in errors.items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    latitude=separate(cv.imread(parser.parse_args().hdr,-1)[:,:,::-1])[2]
    with TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(save,[(Path(tmp),i,latitude) for i in range(N)]))
        print(json.dumps(measure(Path(tmp)),indent=2))
