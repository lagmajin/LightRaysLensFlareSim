"""Alternate full-sequence timings for ghost synthesis only, single CPU thread."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from ghost_modes import compress,compose
from sunlight import N,H,W,disc,camera,separate


def measure(hdr,folder):
    cv.setNumThreads(1)
    _,_,latitude,directions=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])
    keys=list(range(0,N-1,6))+[N-1]
    full=[np.load(folder/f'{i}-100.0.npy',allow_pickle=False) for i in keys]
    jobs=[]
    for frame in range(N):
        weights={}
        for k in range(4):
            t=frame+((k+.5)/4-.5)*.25
            yaw,pitch,_,_=camera(t,latitude)
            total=disc(directions,yaw,pitch)[2].sum(axis=0)
            j=min(max(0,int(t//6)),len(keys)-2)
            f=np.clip((t-keys[j])/(keys[j+1]-keys[j]),0,1)
            for i,c in ((j,1-f),(j+1,f)):
                weights[i]=weights.get(i,0)+total*(10*c)
        jobs.append(weights)
    bank={'full':full}
    for mode in ('haar','dct'):
        bank[mode]=[compress(image,mode) for image in full]
    acc=np.empty((H,W,3),'f')
    times={key:[] for key in bank}
    for trial in range(6):
        for mode in (list(bank) if trial%2 else list(reversed(bank))):
            layers=bank[mode]
            start=perf_counter()
            for weights in jobs:
                acc.fill(0)
                if mode=='full':
                    for idx,rgb in weights.items():
                        acc+=cv.multiply(layers[idx],tuple(map(float,rgb)))
                else:
                    compose(acc,weights,layers,mode)
            elapsed=perf_counter()-start
            if trial:
                times[mode].append(elapsed)
    return {k:dict(seconds=v,median_s=median(v),bytes=sum(a.nbytes for a in bank[k]))
            for k,v in times.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdr')
    p.add_argument('folder',type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
