"""Replay actual exposure weights, timing just the two additive effects."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from pyramid import GhostPyramid
from sunlight import H,W,N,camera,disc,halo,separate,shade_halo,bounded_halo


def measure(hdr,folder):
    _,_,latitude,directions=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])
    keys=list(range(0,N-1,6))+[N-1]
    layers=[np.load(folder/f'{i}-100.0.npy',allow_pickle=False) for i in keys]
    jobs=[]
    for frame in range(N):
        weights={}
        sun=[]
        for k in range(4):
            t=frame+((k+.5)/4-.5)*.25
            yaw,pitch,source,_=camera(t,latitude)
            total=disc(directions,yaw,pitch)[2].sum(axis=0)
            j=min(max(0,int(t//6)),len(keys)-2)
            f=np.clip((t-keys[j])/(keys[j+1]-keys[j]),0,1)
            for i,c in ((j,1-f),(j+1,f)):
                weights[i]=weights.get(i,0)+total*(10*c)
            sun.append((source,total*.004))
        jobs.append((weights,sun))
    flux=directions[2].sum(axis=0)
    peak=float(flux.max()*.004)
    full=halo()
    start=perf_counter()
    plan=GhostPyramid(layers,flux*10,full,peak,32,4)
    prep=perf_counter()-start
    kernels={'full':full,'halo_only':bounded_halo(full,peak,32)[0],'joint':plan.halo[0]}
    times={name:[] for name in kernels}
    acc=np.zeros((H,W,3),'f')
    for trial in range(4):
        for name in (list(kernels) if trial%2 else list(reversed(kernels))):
            kernel=kernels[name][:,:,0].copy()
            start=perf_counter()
            for weights,sun in jobs:
                acc.fill(0)
                if name=='joint' and plan.factor>1:
                    plan.add(acc,weights)
                else:
                    for idx,rgb in weights.items():
                        acc+=cv.multiply(layers[idx],tuple(map(float,rgb)))
                for pos,color in sun:
                    shade_halo(acc,pos,kernel,color,300)
            elapsed=perf_counter()-start
            if trial:
                times[name].append(elapsed)
    return dict(plan_s=prep,seconds=times,median_s={k:median(v) for k,v in times.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('folder',type=Path,help='Hash subdirectory in the matching cache')
    print(json.dumps(measure(**vars(parser.parse_args())),indent=2))
