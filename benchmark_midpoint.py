"""Benchmark held-out raw ghost images without encoding or color transforms."""
import argparse
import json
from statistics import median
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from residual import kernel,midpoint


def measure(folder):
    if kernel() is None:
        raise RuntimeError('Build fused_hdr.so on an AVX2 CPU')
    cv.setNumThreads(1)
    layers=[np.load(folder/f'{i}-100.0.npy') for i in range(0,145,6)]
    indices=range(3,23,2)
    methods={'linear':lambda a,b,c,d:cv.addWeighted(b,.5,c,.5,0)}
    for learned in (False,True):
        for vector in (False,True):
            name=('residual' if learned else 'cubic')+('_avx2' if vector else '_numpy')
            methods[name]=lambda *args,l=learned,v=vector:midpoint(*args,learned=l,vector=v)
    jobs=[[layers[i+j] for j in (-3,-1,1,3)] for i in indices]
    denom=sum(np.sum(layers[i].astype(float)**2) for i in indices)
    stats={}
    for name,fn in methods.items():
        err=0.
        diff=0.
        for i,job in zip(indices,jobs):
            result=fn(*job)
            err+=np.sum((result.astype(float)-layers[i])**2)
            if name.endswith('_avx2'):
                ref=methods[name.replace('avx2','numpy')](*job)
                diff=max(diff,float(abs(ref-result).max()))
        stats[name]=dict(rel_l2=float(np.sqrt(err/denom)),seconds=[])
        if name.endswith('_avx2'):
            stats[name]['max_numpy_difference']=diff
    for trial in range(5):
        for name in (list(methods) if trial%2 else list(reversed(methods))):
            start=perf_counter()
            for job in jobs:
                methods[name](*job)
            stats[name]['seconds'].append(perf_counter()-start)
    for row in stats.values():
        row['median_ms_per_key']=median(row['seconds'])*1000/len(jobs)
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
