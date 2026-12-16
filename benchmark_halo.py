"""Measure a moving halo separately from tone mapping and disk I/O."""
import json
import sys
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from sunlight import H,W,N,camera,disc,halo,separate,shade_halo
from loss_budget import bounded_halo


def measure(path):
    _,_,latitude,directions=separate(cv.imread(path,cv.IMREAD_UNCHANGED)[:,:,::-1])
    peak=float(directions[2].sum(axis=0).max())*.004
    full=halo()
    kernels={i:bounded_halo(full,peak,i)[0][:,:,0].copy() for i in (0,16,32)}
    jobs=[]
    for i in range(N):
        yaw,pitch,source,_=camera(i,latitude)
        jobs.append((source,disc(directions,yaw,pitch)[2].sum(axis=0)*.004))
    times={i:[] for i in kernels}
    for trial in range(6):
        for i in (list(kernels) if trial%2 else list(reversed(kernels))):
            layer=np.zeros((H,W,3),'f')
            start=perf_counter()
            for source,rgb in jobs:
                shade_halo(layer,source,kernels[i],rgb,len(full)//2)
            seconds=perf_counter()-start
            if trial:
                times[i].append(seconds)
    return {i:dict(seconds=t,median_s=median(t),speedup=median(times[0])/median(t))
            for i,t in times.items()}


if __name__=='__main__':
    print(json.dumps(measure(sys.argv[1]),indent=2))
